# GDN Xe3P (CRI) SYCL CuTe Kernels — Design Document

This document describes the architecture, CuTe atom layer, dispatch routing,
and Xe3P (CRI) hardware/compiler design of the SYCL Gated DeltaNet (GDN)
kernels covering Decode, Speculative Verify / MTP, and Prefill
(`SmallBatch`, `MidBatch`, and `FullChip`).

For the Python API, fusions, and general limitations, see [docs/gdn.md](../../../../docs/gdn.md).

## 1. Kernel Suite & File Map

| Component | File | LOC | GRF | SLM / WG | Target Regime |
| --- | --- | ---: | ---: | ---: | --- |
| Upstreamable Xe3P CuTe atoms | `csrc/gdn/xe_3/v2/cute_ext/*.hpp` | 5 files | — | — | Shared by Prefill & StepDpas |
| Shared gate math | `csrc/gdn/xe_3/v2/gdn_gate_math.hpp` | 43 | — | — | Shared by all 5 kernels |
| Shared prefill helpers | `csrc/gdn/xe_3/v2/gdn_prefill_common.hpp` | 1,021 | — | — | Shared by all 3 prefill kernels |
| Prefill SmallBatch (P1+P2) | `csrc/gdn/xe_3/v2/gdn_prefill_smallbatch.hpp` (+ `gdn_prefill_smallbatch_ckpt_xe3.cpp`) | 845 + 72 | 512 | 96 KiB / 0 B | `B*HK < X/2` (`<= X/3` and `B=1` or eager host offsets with 64 B-aligned checkpoints), `L >= 256`, `G=3`, `D=128` |
| Prefill MidBatch (`VS=1,2`) | `csrc/gdn/xe_3/v2/gdn_prefill_midbatch.hpp` | 890 | 512 | 182.0 KiB | `X/2 <= B*HK < 3X/4` (`L>=256`) or `B*HK >= 3X/4` (`64<=L<1024`) |
| Prefill FullChip (16C+16P) | `csrc/gdn/xe_3/v2/gdn_prefill_fullchip.hpp` | 830 | 512 | 183.9 KiB (`G=2`) / 214.5 KiB (`G=3`) | `G=3` (`B*HK>=3X/4, L>=1024`) & even `G=2,4,8,...` (`VS=1,2`, `u>=X/4, L>=128`) |
| Decode (`T=1`) | `csrc/gdn/xe_3/v2/gdn_decode_slm_rmw.hpp` | 413 | 192 | 1.6 KiB | `T=1`, `K=128`, `V%32==0`, `B*HV >= 4X` |
| Verify & MTP (`T=2,3,4,8`) | `csrc/gdn/xe_3/v2/gdn_step_dpas.hpp` | 1,275 | 192 | 9–28 KiB | `K=128`, `V=128`, `T=2,3,4,8` (Verify: `4, 8`) |

All kernels follow DeepKLOX op coding rules (OP-1 through OP-7, TLA-1),
64-bit stride/offset arithmetic, and Xe3P-only runtime device gating.

## 2. CuTe Atom Layer (`csrc/gdn/xe_3/v2/cute_ext/`)

Where SYCL-TLA already provides a compatible Xe3P atom, kernels call it
directly:

- `cute::XE_DPAS_TT<8, float, Bf16>::fma` (prefill DPAS, 16×16 WY inverse, and StepDpas rank-update)
- `cute::XE_LOAD` / `cute::XE_STORE` (Decode SLM-RMW and scattered output stores)
- `cute::XE_PREFETCH_2D<...>` (2D tile prefetches)
- `cute::named_barrier_init<1>()` / `cute::named_barrier_arrive_and_wait(...)` (`<cute/arch/xe_named_barrier.hpp>`)
- `cute::intel::block_2d_payload(...)` (`<cute/util/xe_2d_payload.hpp>`)

The last two headers are newer than the sycl-tla this repository pins, so
`cute_ext/xe_named_barrier.hpp` and `cute_ext/xe_2d_payload.hpp` include them
when the pin has them and otherwise carry a copy (from sycl-tla 747670fee).
Once the pin has both, delete the two files and include the sycl-tla headers.

Besides those two copies (which keep sycl-tla's `namespace cute`), five focused
upstream-ready headers live under `csrc/gdn/xe_3/v2/cute_ext/` in
`namespace deepklox::gdn::cute_ext`, each mirroring its target SYCL-TLA header:

| Header (`cute_ext/`) | Target SYCL-TLA Header | Atoms |
| --- | --- | --- |
| `copy_xe_block.hpp` | `<cute/arch/copy_xe.hpp>` | `pin_ugm_base`, `pin_slm_base`, `XE_BLOCK_1D_LOAD/STORE<256\|512, Policy>`, `XE_SLM_BLOCK_LOAD/STORE<64\|256\|512>` |
| `copy_xe_2d_off.hpp` | `<cute/arch/copy_xe_2d.hpp>` | `XE_LOAD_2D_OFF`, `XE_LOAD_2D_TRANSPOSE_OFF`, `XE_LOAD_2D_VNNI_OFF` |
| `copy_xe_pred.hpp` | `<cute/atom/copy_traits_xe_load_store.hpp>` | `XE_STORE_PRED<S, D, Policy>` (branchless predicated scattered UGM store) |
| `mma_xe_u32.hpp` | `<cute/arch/mma_xe.hpp>` | `XE_DPAS_TT_BF16_U32A` (packed `uint32_t` A-operand DPAS until `AVector_` is templated upstream) |
| `reorder_xe_bf16.hpp` | `<cute/arch/reorder_xe35.hpp>` | BF16↔FP32 GRF-layout pack/unpack transforms (`DPAS-A`, `bf16x2`, 256B/512B rows) |

## 3. Dispatch Routing

![GDN Xe3P Runtime Dispatch Map](./assets/gdn_xe3p_dispatch.svg)

### Prefill (`csrc/gdn/xe_3/gdn_prefill_xe3.cpp`)

For `K = 128`, `V = 128`, 64 B-aligned state and Q/K/V, and a 16 B-aligned
output. FullChip and MidBatch run without checkpoints; SmallBatch also stores
64 B-aligned FlashInfer-layout checkpoints (fp32 or bf16 rows). `X` is the
device's Xe-core count (`xe_core_count_of`), queried at run time; the
persistent grids take one WG per Xe-core:

**`G = 3` (`HV = 3 * HK`, e.g. Qwen3.5-27B/122B, Qwen3.8-Flash-Next):**
1. **FullChip (`G = 3`)** (`GdnPrefillFullChipKernel<StateT, 3, 1>`):
   `B * HK >= 3X/4` and `eff_max_len >= 1024` (no checkpoints). Grid = `min(B * HK, X)` persistent WGs (1 WG/XeCore).
2. **MidBatch (`VSplits = 2`)** (`GdnPrefillMidBatchKernel<StateT, 3, 2>`):
   `X/2 <= B * HK < 3X/4` and `eff_max_len >= 256` (no checkpoints). Grid = `min(B * HK * 2, X)` WGs.
3. **MidBatch (`VSplits = 1`)** (`GdnPrefillMidBatchKernel<StateT, 3, 1>`):
   `B * HK >= 3X/4` and `64 <= eff_max_len < 1024`, and `B * HK <= X` (one round)
   below `eff_max_len = 256` (no checkpoints). Grid = `min(B * HK, X)` WGs.
4. **SmallBatch** (`GdnPrefillSmallBatchP1Kernel` + `GdnPrefillSmallBatchP2Kernel`):
   `B * HK < X/2` (or `3 * B * HK <= X` and `B = 1` or eager `cu_seqlens_cpu`,
   one P2 wave of `6 * B * HK <= 2 * X` WGs with exact window sizing, when
   checkpoints are requested) and `eff_max_len >= 256`, with or without
   64 B-aligned state checkpoints (checkpointed P2 instances live in their own
   TU, `gdn_prefill_smallbatch_ckpt_xe3.cpp`). The chunk window holds at most
   3/2 of the device's L2 (`l2_bytes_of`).

**Even `G` (`HV % (2 * HK) == 0`, i.e. `G = 2, 4, 8, ...` — Qwen3.5-9B/35B, Qwen3-Next-80B, Qwen3.5-397B, Kimi-Linear; no checkpoints), with `u = B * (HV / 2)` 2-V-head work units (`n_vgroups = G / 2` WGs per K-head):**
1. **FullChip (`G = 2, VSplits = 1`)** (`GdnPrefillFullChipKernel<StateT, 2, 1>`):
   `u > X/2` and `eff_max_len >= 128`. Grid = `min(u, X)` persistent WGs.
2. **FullChip Bridge (`G = 2, VSplits = 2`)** (`GdnPrefillFullChipKernel<StateT, 2, 2>`):
   `(3X/8 <= u <= X/2 && eff_max_len >= 128)` or `(X/4 <= u < 3X/8 && 128 <= eff_max_len <= 1024)`.
   Grid = `min(u * 2, X)` persistent WGs (one full wave at `u = X/2`).

**Fallback**: all other head dims, unsupported `HV / HK` ratios, checkpointed
calls outside SmallBatch (or with unaligned checkpoint buffers), unaligned
buffers, short/tiny-batch regimes, or a device that reports no Xe-cores or no
L2 fall through to the existing chunked/recurrent prefill path.

### Decode, MTP, and Verify

- **Decode** (`csrc/gdn/kernels/gdn_decode/xe35_recurrent_gated_delta_rule_kernels.hpp`):
  `T = 1`, `K = 128`, `V % 32 == 0`, 64 B-aligned state slots, from `4X` total
  V heads (`B * HV`), dispatch to `GdnDecodeSlmRmwKernel`.
- **MTP** (`xe35_recurrent_gated_delta_rule_kernels.hpp`):
  `T ∈ {2, 3, 4, 8}` (`T = 5..7` keep the existing kernels), `K = 128`,
  `V = 128`, no intermediate per-token capture
  dispatch to `GdnStepDpasKernel<StateT, /*IsVerify=*/false, Steps, ...>`.
- **Verify** (`csrc/gdn/xe_3/gdn_verify_xe3.cpp`):
  `K = 128`, `V = 128`, `width ∈ {4, 8}` dispatch to
  `GdnStepDpasKernel<StateT, /*IsVerify=*/true, Steps, ...>`.

Decode needs the device to report its Xe-core count and its L2 size, MTP and
Verify its L2 size; a device that reports 0 keeps the existing kernels.

## 4. Prefill Architecture (`D = 128`, `G = 3`, `C = 64`)

### 4.1 Mathematical Decomposition & Shared `GdnSlotLayout`

Each 64-token chunk is processed using the WY reassociation:

1. **Gram & Gates**: compute upper-triangular `10` blocks (16×16 each) of
   `K K^T` and `K Q^T`, per-token L2 norms (`rK`, `rQ`), and cumulative log
   decays `g_cum` via sub-group exclusive scan (`finalize_head_gates_slm`).
2. **Masking & 64×64 Triangular Inversion**:
   - Each 16×16 diagonal block is masked and inverted via
     `invert_16x16_unit_upper_dpas` (exact FP32 4×4 and 8×8 blocks followed by
     a 2-DPAS Schur complement) inside `mask_and_invert_wy_diag_block_slm`.
   - Off-diagonal 16×16 blocks (`kb < nb`) are masked branchlessly via
     `mask_wy_offdiag_block_slm`, then inverted in parallel across 4 SGs/head
     using `compute_wy_offdiag_quadrant` (forming `B_T = (I + L)^{-1} diag(beta)`).
3. **Compact Slot Layout (`GdnSlotLayout`, 11,072 B = 173 × 64 B per `(hv, chunk)`)**:
   - `kSlotBT` (`0..5120`): 10 × 512 B VNNI BF16 tiles of `B_T`
   - `kSlotMT` (`5120..10240`): 10 × 512 B VNNI BF16 tiles of `M^T`
   - `kSlotF1/F2/F3` (`10240..11008`): 3 × 256 B FP32 vectors
     (`exp(g_cum)*rK`, `exp(g_cum)*rQ`, `exp(g_last - g_cum)*rK`)
   - `kSlotMisc` (`11008..11072`): `exp(g_last)`
4. **Consumer 5-GEMM Recurrence** (per V-head, state `H` held in FP32 GRFs):
   - GEMM 1 & 2: `G1 = H_bf @ K^T`, `G2 = H_bf @ Q^T`
   - `V_adj = V - G1 * f1` (fused into GEMM 1 in FullChip to save 64 GRFs)
   - GEMM 3: `U = V_adj @ B_T`
   - GEMM 4: `O = G2 * f2 + U @ M^T` (stored to global memory in BF16)
   - GEMM 5: `H = exp(g_last) * H + (U * f3) @ K_VNNI`

### 4.2 SmallBatch (`B * HK < X/2`, or `<= X/3` with `B = 1` / eager host offsets for checkpoints; `L >= 256`)

Two-kernel L2-resident windowed pipeline (both **512 GRF**):

- **P1 (`GdnPrefillSmallBatchP1Kernel`, 32 SGs, 96 KiB SLM)**: Processes a
  window of chunks in parallel across `(seq, hk, win_c)` and writes the
  compact 11,072 B `GdnSlotLayout` slots into an L2-resident torch-allocated
  workspace. Window size is capped so the workspace fits cleanly in L2.
- **P2 (`GdnPrefillSmallBatchP2Kernel`, 8 SGs × 2 V-splits, 0 B SLM)**: Each WG
  owns one `(seq, hv, v_split)` half (`64` V-rows across 8 SGs, 8 V-rows/SG),
  keeps `H[8]` in FP32 registers across each window, and streams `K^T`, `Q^T`,
  `V`, `K_VNNI`, and the L2-resident slots per chunk. Uses shared
  `load_state_tile_8x128` / `store_state_tile_8x128` helpers. Checkpointed
  calls with 64 B-aligned `state_checkpoints` run the `Ckpt = true` P2
  instances (compiled in `gdn_prefill_smallbatch_ckpt_xe3.cpp`, supporting
  both fp32 and bf16 checkpoint rows across single and multiple windows) to
  store `H[8]` directly from registers at each full-chunk checkpoint boundary.

### 4.3 MidBatch (`VSplits = 1` or `2`)

Single-launch persistent 32-SG WG (**512 GRF**, **182.0 KiB SLM <= 192 KiB**):

- **Hybrid 24C + 8P Phase A / 32-SG Phase B**:
  - `VSplits = 2` (`kM = 1`, 8 V-rows/SG): 24 Consumers own `3 heads × 8 SGs × 8 rows = 3 × 64` V-rows; 2 WGs split `V = 128` to fill all `X` XeCores when `B * HK = X/2`.
  - `VSplits = 1` (`kM = 2`, 16 V-rows/SG): 24 Consumers own all `3 × 128` V-rows; used for short sequences (`64 <= L < 1024`) with `B * HK >= 3X/4` to avoid FullChip's prolog/epilog overhead.
  - Two 48 KiB ping-pong SLM buffers (`kBufKT`, `kBufQT`, `kBufKV`) overlap
    8 Producers' Phase A for chunk `c + 1` with 24 Consumers' 5-GEMM recurrence
    for chunk `c`; all 32 SGs cooperate on Phase B (18 off-diag + 12 diag + 2
    `f1/f2/f3` SGs).

### 4.4 FullChip (`G = 3` and Even `G = 2 / 4 / 8` with `VSplits = 1, 2`)

![GDN Xe3P FullChip 16C+16P Ping-Pong Pipeline](./assets/gdn_xe3p_fullchip_pipeline.svg)

Single-launch persistent warp-specialized **16C + 16P** WG (**512 GRF**,
**214.5 KiB SLM <= 256 KiB** for `G = 3`, **183.9 KiB SLM <= 192 KiB** for
`G = 2`):

- **Ping-Pong SLM**: Two buffers (`kSlmBuf0`, `kSlmBuf1`), each containing
  `G × 11,072 B` slots + `K^T` + `Q^T` + `K_VNNI`. One work-group barrier per
  chunk swaps producer and consumer buffers; the 16 Producers synchronize
  internally using hardware `cute::named_barrier_arrive_and_wait` (`nbarrier`) so the 16 Consumers
  never stall on producer phases.
- **64 B-Aligned 16C V-Partition**:
  - `G = 3, VSplits = 1`: Each Consumer holds `kM = 3` tiles (`24` V-rows:
    `mb = 0, 1` = 16 consecutive V-rows of head `hA`, `mb = 2` = 8 consecutive
    V-rows of head `hB`).
  - `G = 2, VSplits = 1`: Each Consumer holds `kM = 2` tiles (`16` consecutive
    V-rows of a single head `hA = c_sg >> 3`, `128` GRFs for `H_f`).
  - `G = 2, VSplits = 2` (bridge): Two WGs split `V = 128` into `64`-row halves
    (`kM = 1`, `8` V-rows/SG, `64` GRFs for `H_f`), filling all `X` XeCores at
    `u = X/2` while preserving full 16C+16P ping-pong overlap.
  - Even `G > 2` (`G = 4, 8, ...`): Reuses the `G = 2` kernel with
    `n_vgroups = G / 2` independent WGs per K-head (`hv_base = (hk * n_vgroups + vg) * 2`).
- **Register-Allocator-Clean Straight-Line Consumer Loop**:
  - `V_adj` is fused into Step A (`GEMM 1`), eliminating a 64-GRF live range.
  - Step C emits branchless predicated scattered stores (`XE_STORE_PRED`)
    directly after `GEMM 4`, eliminating deferred `o_pack_A/B` buffers (48 GRFs).
  - Keeping Steps A–D branchless (no `if (hA == hB)` divergence) lets IGC
    select `GRAPH_COLORING_FF_BC_RA` with **0 spills** and minimal bank
    conflicts (`20 dpas_BC`).
- **Cross-Barrier Collective Prefetch**: Producers prefetch `K`, `Q`, and
  `g`/`beta` for chunk `c + 2` across `bar 0` (handling both 2D `>= 64 B` and
  linear `< 64 B` `g`/`beta` pitches).

## 5. Decode & Verify / MTP Architecture (`K = 128`)

![GDN Xe3P Decode SLM-RMW and Verify/MTP StepDpas Architecture](./assets/gdn_xe3p_decode_step.svg)

### 5.1 Decode (`GdnDecodeSlmRmwKernel`, `T = 1`)

- **192 GRF** (8 threads/EU), **1.6 KiB SLM**, `kBV = 32` V-rows per WG
  (`8 SGs × 4 rows` or `16 SGs × 2 rows`, chosen by occupancy).
- **4-SG Cooperative Prolog + Pre-Barrier State Read**: SGs 0–3 load and
  normalize `Q`, `K`, gates, and `V` into SLM while every SG issues its state
  DRAM loads *before* the single prolog barrier, hiding memory latency behind
  prolog work.
- **Adaptive Cache Policy**: Selects L2 write-back (`kST_CA_UC` / `kUC_WB_WB`)
  when the working set fits in half the device's L2 (`l2_bytes_of`) and
  streaming/bypass policies (`kST_UC_UC` / `kST_UC_UC`) above.
- **Head floor**: takes a call only from `4X` total V heads (`B * HV`, `X` =
  Xe-cores, `kDecodeSlmMinHeadsPerXeCore`); below it, too few WGs per Xe-core
  hide its SLM barriers and `RecurrentGdnKernel` runs.

### 5.2 Unified Verify & MTP (`GdnStepDpasKernel`, `T = 2, 3, 4, 8`)

- **192 GRF**, 16 SGs/WG (`8` V-rows/SG covering `V = 128`), 3 local-space
  barriers total (zero UGM fence overhead).
- **Phase 1 & 2 (Parallel)**:
  - SGs `0..Steps-1` load `Q`, `K`, `V`, gates, compute prefix-sum decays and
    intra-step Gram matrices `A_kk`, `A_qk` (and, for a BF16 state, Verify
    replay cross-Gram `R_kk`, `R_qk` when `num_replay > 0`).
  - SGs `8..15` pack DPAS B-tiles `[K_0..K_{T-1}, Q_0..Q_{T-1}]` into SLM
    (BF16 VNNI for BF16 state).
  - All 16 SGs issue 1D 512 B block state loads before Barrier 2.
- **Verify replay, FP32 state**: after Barrier 2 the `verify_state` log
  entries are applied to the loaded state one by one (decay, then one FMA
  rank-1 update per entry), the same operations in the same order as the
  checkpoint path, so a replayed state is bit-identical to a checkpointed one.
- **Step 6a — Projection**: `C[8 × 16] = S_init @ [K, Q]` via `2 × DPAS`
  (BF16 state) or exact IEEE FP32 FMA (FP32 state, preserving full FP32
  precision per OP-7).
- **Step 6b — Exact FP32 Recurrence**: Lower-triangular `T`-step solve in
  FP32 registers (for a BF16 state, with Verify linear replay folding from
  `verify_state` log slots), staging BF16 outputs (and Verify `w_1..w_{T-1}`) into SLM.
- **Step 6c — Zero-Shuffle 512 B Block State Commit**:
  - BF16 state: MTP uses a DPAS rank-update (`apply_bf16_dpas_update`); Verify
    updates by fp32 rank-1 FMAs for the replayed and current keys, so their
    fp32 norms are kept and the state rounds once. Then 4 × 512 B 1D block
    stores.
  - FP32 state updates in-place with 8 × 512 B 1D block stores.
  - Writeback cache policy switches at half the device's L2 (`kUC_WB_WB` vs
    `kUC_UC_UC`).

## 6. Xe3P IGC / Compiler Notes

Key compiler behaviors verified during development and preserved in the code:

1. **CuTe `XE_DPAS_TT` operand types**: `DpasAtom::fma(d, a, b [, c])` takes
   `DpasA = DpasAtom::AVector` (`vector_t<Bf16, 8>`) for `a` and accepts
   packed `Vec8U32` / `Vec16U32` directly for `b`. Never `reinterpret_cast` or
   `memcpy` a `Vec8U32` into `DpasAtom::BVector` (`vector_t<uint16_t, 16>`):
   IGC SOA-deinterleaves `uint16_t` vectors and corrupts VNNI-packed `bf16x2`
   dwords.
2. **Pinned base GRFs (`pin_slm_base`, `pin_ugm_base`)**: Pinning a read-only
   base pointer into one GRF before `copy_x2` / `copy_x4_seq` immediate-offset
   block loads prevents IGC from materializing per-load address registers and
   eliminates WAR `sync.allrd` stalls.
3. **GRF sizing**: On Xe3P, `256` GRF and `512` GRF share the same 4
   threads/EU occupancy bucket, while `192` GRF enables 8 threads/EU. Prefill
   kernels use `DEEPKLOX_GRF_PROP(512)`; memory-bound Decode and Verify/MTP
   use `DEEPKLOX_GRF_PROP(192)`.
4. **Straight-line control flow in high-GRF loops**: Keeping FullChip's
   consumer loop branchless (using `XE_STORE_PRED` instead of `if` branches)
   avoids spill-inducing register allocation fallbacks and keeps
   `GRAPH_COLORING_FF_BC_RA` active with 0 spills.

## 7. Verification Summary

Verified on Intel CRI (Xe3P) after the CuTe atom refactor and cleanup:

- **Compliance scanners**: `scan_op_rules.py --diff` and
  `scan_stride_overflow.py --diff` both report **0 hits, 0 errors, 0 warnings**.
- **FP64 accuracy**: **30/30 PASS** across `prefill` (12/12, BF16 & FP32
  state), `decode` (6/6), `verify` (4/4 multi-round replay chains), and `mtp`
  (8/8), plus 6/6 non-64-aligned FullChip tail lengths (`1025`, `1055`,
  `1087`, `1089`, `2047`, `2049`).
- **Prefill H2H vs. nGEN (14-case suite on CRI)**: **107.3% Clean / 106.1%
  Dirty** geomean of nGEN across all 14 cases (`SmallBatch` 108.9–112.3%,
  `MidBatch vs2` 108.9–168.5%, `MidBatch vs1` 94.2% Clean / 95.5% Dirty,
  `FullChip` 97.7–104.8% Clean).
- **Decode & MTP H2H vs. nGEN**: `Decode` 97.1% Clean / 99.6% Dirty; `MTP`
  97.0% Clean / 100.7% Dirty.
