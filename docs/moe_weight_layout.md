# MoE Weight & Scale Layout Contract (`moe_layout`)

This document explains the tiled physical weight layouts used by DeepKLOX Intel GPU D-Series (formerly Crescent Island) (Xe3P) MoE kernels (`moe_gemm` and `megamoe_decode`) and the tag-based layout contract defined in `deepklox/moe_layout.py` and `csrc/moe_layout.h`.

---

## 1. Why Offline 2D Tiled Layouts on Xe3P

Standard PyTorch tensors carry logical shape, dtype, and linear strides (`ENK` or `EKN`), which cannot describe 2D micro-tiling, 32-bit word packing, or 4-bit intra-word nibble interleaving.

On Intel Xe3P, an XMX systolic (`dpas`) B operand tile occupies **512 bytes (8 GRFs)** arranged as **8 word-rows × 16 columns** (`8R16C`), where each 32-bit word packs `p = 32 / elem_bits` consecutive `K` elements of a single `N` column. Pre-tiling weights offline into `EKN_8R16C` (or `EKN_8R16C_K2`) lets kernels stream each 512B tile straight into GRF with plain coalesced 2D block loads (no transpose/VNNI transform) and zero register shuffles:

| Dimension (512B = 8-GRF Tile) | Plain `ENK` (PyTorch Default) | Plain `EKN` (Simple Transpose) | Tiled `EKN_8R16C` |
|---|---|---|---|
| Memory Footprint (BF16 / FP8 / FP4) | 16 jumps × 32B | 16×32B / 32×16B / 64×8B | 1 contiguous 512B block (all dtypes) |
| LSC Load Instruction | 2D d32 Transpose | 2D d16u32 / d8u32 VNNI (no FP4) | Plain 2D Block Load (`pitch == width == 64B`, no transpose/VNNI) |
| HW Dtype Support | All (BF16, FP8, FP4) | BF16, FP8 only (no FP4) | All native dtypes uniformly |
| DDR / L2 Byte Efficiency (no L1 reuse) | 50% (16 × 64B fetched) | 50% (BF16) / 25% (FP8) | 100% (8 × 64B fetched) |
| L2 Sector Tags & Trackers / Tile | 16 sectors | 16–32 sectors | 2 sectors (1 TLB page) |
| L1 Read Efficiency (LSC Banks) | 50% | 50% (BF16) / 25% (FP8) | 100% (8 × 64B bank reads) |
| L1 Bank Conflict Risk | High | High | Zero (8 consecutive lines → 8 banks) |
| Small-M / MoE Decode Robustness | Fragile (L1 set thrash) | Fragile (needs cross-SG sync) | Optimal for 1 subgroup |

---

## 2. Tag-Based Layout Registry

Every weight and weight-scale tensor is paired with an integer `LayoutTag` from a single append-only registry kept in lock-step between `deepklox/moe_layout.py` and `csrc/moe_layout.h`.

### Naming Grammar

```text
<dims> [ "_" <r> "R" <c> "C" [ "_K" <g> ] ] [ "_" <src> "_TO_" <dst> ] [ "_PAD" <p> ]
```

- `<dims>`: logical axes from outermost to innermost (`ENK`, `EKN` for weights; `ENG`, `EGN`, `E` for scales).
- `_<r>R<c>C`: 2D blocked layout of `r` 32-bit word-rows along `K` by `c` columns along `N`.
- `_K<g>`: stores `g` consecutive K-tiles of the same N-tile back-to-back in memory.
- `_<src>_TO_<dst>`: retains the outer 2D tile geometry while interleaving 4-bit `<src>` nibbles inside each 32-bit word for direct in-register unpack to `<dst>`.
- `_PAD<p>`: zero-pads the innermost dimension to a multiple of `p`.

### Registered Tags

Let `p = 32 / elem_bits` be the number of consecutive `K` elements packed into one 32-bit word (lowest `K` in least-significant bits): `p = 2` for BF16/FP16, `p = 4` for FP8, `p = 8` for 4-bit (FP4 e2m1 / INT4 s4). A single `8R16C` tile spans `kKAtom = 8 * p` elements along `K` (`16` BF16, `32` FP8, `64` 4-bit) and `16` columns along `N`.

#### Weight Layouts

| Tag | ID | Category | Physical Memory Layout (32-bit words for tiled) | `layout_shape` Output |
|---|---|---|---|---|
| `NONE` | `0` | Sentinel | No tensor | — |
| `ENK` | `1` | Standard | Dense `[E, N, K]` (`[E, N, K/2]` for packed 4-bit, lower `K` in low nibble) | `(E, N, K_stored)` |
| `EKN` | `2` | Standard | Dense `[E, K, N]` | `(E, N, K)` |
| `EKN_8R16C` | `3` | 2D Tiled | `[E][K / (8*p)][N / 16][8][16]` | `(E, N, round_up(K_stored, 32 / itemsize))` |
| `EKN_8R16C_K2` | `4` | 2D Tiled | `[E][K / (16*p)][N / 16][2][8][16]` | `(E, N, round_up(K_stored, 64 / itemsize))` |
| `EKN_8R16C_FP4_TO_E4M3` | `5` | 2D Tiled + Interleave | Outer `EKN_8R16C` with FP4→E4M3 intra-word bit placement | `(E, N, round_up(K_stored, 32))` |
| `EKN_8R16C_S4_TO_S8` | `6` | 2D Tiled + Interleave | Outer `EKN_8R16C` with S4→S8 intra-word nibble placement | `(E, N, round_up(K_stored, 32))` |

#### Scale Layouts

For logical block/group scales of shape `[E, N_s, G]` (where `N_s = ceil(N / block_n)`, `G = ceil(K / block_k)`) or per-expert scalar scales `[E]`:

| Tag | ID | Physical Memory Layout | `layout_shape` Output |
|---|---|---|---|
| `ENG` | `100` | Dense `[E, N_s, G]`, `G` contiguous | `(E, N_s, G)` |
| `EGN` | `101` | Dense `[E, G, N_s]`, `N_s` contiguous | `(E, N_s, G)` |
| `E` | `102` | Dense `[E]`, one scalar per expert | `(E,)` |
| `EGN_PAD64` | `103` | `[E, G, round_up(N_s, 64)]` zero-padded; `[E]` broadcasts to `[E, 2, 64]` | `(E, round_up(N_s, 64), G)` or `(E, 64, 2)` |

> **Tensor shape convention:** All weight and 3D scale layouts preserve the logical checkpoint / vLLM axis order (`[E, N, K_padded]` for weights, `[E, N_s_pad, G]` for 3D scales, with leading dimension `E` preserving expert slicing `data[e0:e1]` and `is_contiguous() == True`). Physical element order is defined normatively by the layout tag, not PyTorch strides.

---

## 3. Tiled Layout Details

### 3.1 `EKN_8R16C` Mapping

![EKN_8R16C physical layout mapping](assets/ekn_8r16c_mapping.gif)

For each expert of logical size `(N, K)` (with `N % 16 == 0` and `K` zero-padded to a multiple of `kKAtom = 8 * p`):

1. Split `N` into 16-column blocks: `n = nb * 16 + nl` (`0 <= nl < 16`).
2. Split `K` into K-atoms (`ka`), 8 word-rows (`kd`), and `p` elements per 32-bit word (`kp`):
   `k = (ka * 8 + kd) * p + kp`.
3. Element `(e, n, k)` is stored at `[e][ka][nb][kd][nl][kp]`.

Every `[kd][nl]` slice of `8 × 16` 32-bit words is a contiguous **512-byte** block matching one XMX `dpas` B tile.

### 3.2 `EKN_8R16C_K2` (2-K-Atom Grouping)

`EKN_8R16C_K2` groups `G = 2` consecutive K-atoms of the same 16-column N-block adjacently in memory:

- `K` is zero-padded to `2 * kKAtom` (`32` elements for BF16/FP16, `64` elements for FP8).
- With `ka = kg * 2 + ag` (`ag in {0, 1}`), element `(e, n, k)` is stored at `[e][kg][nb][ag][kd][nl][kp]`.
- Each `(kg, nb)` group occupies **1024 bytes** (`2 × 512B`), allowing kernels to fetch two K-atoms for an N-block in a single contiguous load.

### 3.3 Intra-Word 4-Bit Interleaving (`_FP4_TO_E4M3` and `_S4_TO_S8`)

Both layouts keep the exact outer `EKN_8R16C` tile geometry (`kKAtom = 64`, 8 4-bit values per 32-bit word), then permute the 8 nibbles (`K 0..7` in nibbles `0..7`) within each 32-bit word so in-register dequantization unpacks directly to 8-bit VNNI dwords without cross-byte shuffles:

- **`EKN_8R16C_FP4_TO_E4M3`** (W4A8: e2m1 weights → e4m3 activations):
  For `i in 0..3`, nibble `i` (`s | e1 e0 | m`) maps to byte `i` bits `{7: s, 4: e1, 3: e0, 2: m}`, and nibble `4 + i` maps to byte `i` bits `{5: s, 6: e1, 1: e0, 0: m}`.
- **`EKN_8R16C_S4_TO_S8`** (INT4 × INT8: s4 weights → int8 activations):
  For `i in 0..3`, nibble `i` maps to the low nibble (bits `3:0`) of byte `i`, and nibble `4 + i` maps to the high nibble (bits `7:4`) of byte `i`.

---

## 4. DeepKLOX Xe3P Operator Support Matrix

| Operator (`op`) | Variant | `src_dt` | `wei_dt` | `scale_dt` | `(block_n, block_k)` | Supported `(weight, scale)` Pairs |
|---|---|---|---|---|---|---|
| `moe_gemm` | BF16 | `bfloat16` | `bfloat16` | `None` | `(0, 0)` | `(EKN_8R16C_K2, NONE)` |
| `moe_gemm` | FP8 (tensor / MX, E8M0) | `float8_e4m3fn` | `float8_e4m3fn` | `float8_e8m0fnu` | `(0, 0)` / `(1, 32)` | `(EKN_8R16C, EGN_PAD64)` |
| `moe_gemm` | FP8 (per-tensor, FP32) | `float8_e4m3fn` | `float8_e4m3fn` | `float32` | `(0, 0)` | `(EKN_8R16C, E)` |
| `moe_gemm` | FP8 (128×128 block) | `float8_e4m3fn` | `float8_e4m3fn` | `float32` | `(128, 128)` | `(EKN_8R16C, EGN_PAD64)` |
| `moe_gemm` | MXFP4 | `uint8` / `float4_e2m1fn_x2` | `uint8` / `float4_e2m1fn_x2` | `float8_e8m0fnu` | `(1, 32)` | `(EKN_8R16C, EGN_PAD64)` |
| `moe_gemm` | W4A8 | `float8_e4m3fn` | `uint8` / `float4_e2m1fn_x2` | `float8_e8m0fnu` | `(1, 32)` | `(EKN_8R16C_FP4_TO_E4M3, EGN_PAD64)` |
| `moe_gemm` | INT4 × INT8 (`K <= 131071`) | `int8` | `uint8` / `int8` | `float32` / `float16` | `(1, 0)` / `(1, K)` | `(EKN_8R16C_S4_TO_S8, EGN_PAD64)` |
| `megamoe_decode` | BF16 / FP16 | `bfloat16` / `float16` | same as `src_dt` | `None` | `(0, 0)` | `(EKN_8R16C_K2, NONE)` |
| `megamoe_decode` | MXFP4 | `bfloat16` / `uint8` / `float4_e2m1fn_x2` | `uint8` / `float4_e2m1fn_x2` | `float8_e8m0fnu` | `(1, 32)` | `(EKN_8R16C, ENG)`, `(EKN_8R16C, EGN)` |
| `megamoe_decode` | MXFP8 | `bfloat16` | `float8_e4m3fn` | `float8_e8m0fnu` | `(1, 32)` | `(EKN_8R16C_K2, EGN)`, `(EKN_8R16C_K2, ENG)` |

> **Notes (Phase P1 scope):**
> - `op="moe_gemm"` currently covers unfused `moe_gemm` (`activation=None`). Fused gate/up (`activation="silu"`) requires 16-row gate/up interleaving (`prepack_moe_weights_xe3(..., gate_up=True)`) and will be added separately.
> - Until tag-aware operator entry points land in Phase P2, passing canonical `[E, N, K_padded]` / `[E, N_s, G]` tensors into legacy `megamoe_decode` requires metadata-only views (`.view(E, K_padded, N)` for BF16/FP16/MXFP8 weights, and `.view(E, G, N_s).transpose(1, 2)` for `EGN` scales).

---

## 5. API Usage Example

Layout negotiation and transformation run once at model load time (after TP/EP sharding) using only static problem metadata:

```python
import torch
import deepklox

src = deepklox.LayoutPair(
    deepklox.standard_layout("ENK"),
    deepklox.standard_layout("NONE"),
)

# 1. Query all reader kernels sharing this weight
readers = ["megamoe_decode", "moe_gemm"]
supported_lists = [
    deepklox.query_supported_layouts(
        op=op,
        arch="xe3p",
        E=num_experts,
        K=hidden_size,
        N=2 * intermediate_size,
        block_n=0,
        block_k=0,
        src_dt=torch.bfloat16,
        wei_dt=torch.bfloat16,
        scale_dt=None,
    )
    for op in readers
]

# 2. Intersect and pick highest-ranked common layout (primary reader priority)
dst = deepklox.choose_layout(supported_lists)
if dst is None:
    raise ValueError(f"No common layout across {readers}: {supported_lists}")

# 3. Transform out-of-place and retain (data, layout) on the layer
tagged_w, tagged_s = deepklox.convert_weight_scale_layout(
    w13_weight, None, src, dst
)
```
