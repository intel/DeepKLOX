# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shared tag-based weight and scale layout contract for XPU MoE kernels.

Defines the canonical append-only layout tag registry, common types
(``LayoutPair``, ``TaggedTensor``, ``TileGeometry``), helper functions
(``standard_layout``, ``describe_layout``, ``layout_shape``, ``choose_layout``),
and the per-library negotiation / transformation APIs
(``query_supported_layouts``, ``convert_weight_scale_layout``).

Must stay in lock-step with ``csrc/moe_layout.h``.
"""

from __future__ import annotations

import enum
from typing import NamedTuple, Optional, Sequence

import torch

LAYOUT_REGISTRY_VERSION = "0.1.0"

_WORD_BYTES = 4
_SCALE_PAD64 = 64
_TENSOR_SCALE_K = 2
# kInt4Int8MaxK in grouped_gemm_xe3_interface.hpp: 128 * 128 * K < 2^31.
_INT4_INT8_MAX_K = ((1 << 31) - 1) // (128 * 128)


class LayoutTag(enum.IntEnum):
    """Append-only canonical layout tag registry (matches ``deepklox::moe_layout::LayoutTag``).

    Weight layouts occupy 1..99, scale layouts occupy 100..199, and 0 (``NONE``)
    denotes the absence of a tensor. Registered IDs and their physical layouts
    are immutable.
    """

    NONE = 0

    # --- Standard (dense) weight layouts ---
    ENK = 1
    EKN = 2

    # --- 2D-tiled weight layouts ---
    EKN_8R16C = 3
    EKN_8R16C_K2 = 4
    EKN_8R16C_FP4_TO_E4M3 = 5
    EKN_8R16C_S4_TO_S8 = 6

    # --- Scale layouts ---
    ENG = 100
    EGN = 101
    E = 102
    EGN_PAD64 = 103


class TileGeometry(NamedTuple):
    """Tile geometry metadata for a layout tag (matches ``deepklox::moe_layout::TileGeometry``)."""

    word_bytes: int
    tile_rows: int
    tile_cols: int
    k_group: int
    pad_inner: int


class LayoutPair(NamedTuple):
    """A negotiated (weight_layout, scale_layout) tag pair."""

    weight: int
    scale: int


class TaggedTensor(NamedTuple):
    """A contiguous tensor paired with its canonical layout tag."""

    data: torch.Tensor
    layout: int


_STANDARD_LAYOUTS: dict[str, LayoutTag] = {
    "NONE": LayoutTag.NONE,
    "ENK": LayoutTag.ENK,
    "EKN": LayoutTag.EKN,
    "ENG": LayoutTag.ENG,
    "EGN": LayoutTag.EGN,
    "E": LayoutTag.E,
}

_WEIGHT_LAYOUTS: frozenset[LayoutTag] = frozenset(
    {
        LayoutTag.ENK,
        LayoutTag.EKN,
        LayoutTag.EKN_8R16C,
        LayoutTag.EKN_8R16C_K2,
        LayoutTag.EKN_8R16C_FP4_TO_E4M3,
        LayoutTag.EKN_8R16C_S4_TO_S8,
    }
)

_TILED_WEIGHT_LAYOUTS: frozenset[LayoutTag] = frozenset(
    {
        LayoutTag.EKN_8R16C,
        LayoutTag.EKN_8R16C_K2,
        LayoutTag.EKN_8R16C_FP4_TO_E4M3,
        LayoutTag.EKN_8R16C_S4_TO_S8,
    }
)

_FOUR_BIT_INTERLEAVED_LAYOUTS: frozenset[LayoutTag] = frozenset(
    {
        LayoutTag.EKN_8R16C_FP4_TO_E4M3,
        LayoutTag.EKN_8R16C_S4_TO_S8,
    }
)

_SCALE_LAYOUTS: frozenset[LayoutTag] = frozenset(
    {
        LayoutTag.ENG,
        LayoutTag.EGN,
        LayoutTag.E,
        LayoutTag.EGN_PAD64,
    }
)

_FP4_X2_DTYPE: Optional[torch.dtype] = getattr(torch, "float4_e2m1fn_x2", None)

_PACKED_FP4_DTYPES: frozenset[torch.dtype] = frozenset(
    {torch.uint8} | ({_FP4_X2_DTYPE} if _FP4_X2_DTYPE is not None else set())
)

_PACKED_4BIT_DTYPES: frozenset[torch.dtype] = _PACKED_FP4_DTYPES | {torch.int8}

_SUPPORTED_WEIGHT_DTYPES: frozenset[torch.dtype] = _PACKED_4BIT_DTYPES | {
    torch.float8_e4m3fn,
    torch.float8_e5m2,
    torch.bfloat16,
    torch.float16,
}


def _as_layout_tag(layout: int) -> LayoutTag:
    try:
        return LayoutTag(int(layout))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"unknown layout tag: {layout!r}") from exc


def _round_up(v: int, align: int) -> int:
    return ((v + align - 1) // align) * align


def layout_geometry(layout: int) -> TileGeometry:
    """Return the compile-time tile geometry metadata for a registered layout tag."""
    tag = _as_layout_tag(layout)
    if tag in (
        LayoutTag.EKN_8R16C,
        LayoutTag.EKN_8R16C_FP4_TO_E4M3,
        LayoutTag.EKN_8R16C_S4_TO_S8,
    ):
        return TileGeometry(_WORD_BYTES, 8, 16, 1, 1)
    if tag == LayoutTag.EKN_8R16C_K2:
        return TileGeometry(_WORD_BYTES, 8, 16, 2, 1)
    if tag == LayoutTag.EGN_PAD64:
        return TileGeometry(0, 0, 0, 0, _SCALE_PAD64)
    return TileGeometry(0, 0, 0, 0, 1)


def standard_layout(name: str) -> int:
    """Return the layout tag for a standard (dense) layout name.

    Valid names: ``"NONE"``, ``"ENK"``, ``"EKN"``, ``"ENG"``, ``"EGN"``, ``"E"``.
    Tiled layout tags are obtained exclusively from ``query_supported_layouts``.
    """
    if not isinstance(name, str) or name not in _STANDARD_LAYOUTS:
        raise ValueError(
            f"unknown standard layout {name!r}; expected one of "
            f"{sorted(_STANDARD_LAYOUTS.keys())}"
        )
    return int(_STANDARD_LAYOUTS[name])


def describe_layout(layout: int) -> str:
    """Return the canonical registry name for a layout tag."""
    return _as_layout_tag(layout).name


def layout_shape(
    layout: int,
    logical_shape: tuple[int, ...],
    dtype: Optional[torch.dtype] = None,
) -> tuple[int, ...]:
    """Compute the tensor shape produced for ``layout`` from ``logical_shape``.

    Logical shapes follow the checkpoint / vLLM convention:
      - Weights: ``(E, N, K_stored)`` where ``K_stored == K`` for 8/16-bit dtypes
        and ``K_stored == K // 2`` for packed 4-bit dtypes
        (``uint8`` / ``float4_e2m1fn_x2`` / ``int8``).
      - Block/group scales: ``(E, N_s, G)``.
      - Per-expert scalar scales: ``(E,)``.

    All layouts preserve the logical axis order (``(E, N, K_padded)`` for
    weights, ``(E, N_s_pad, G)`` for 3D scales, ``(E, 64, 2)`` for per-expert
    scales in ``EGN_PAD64``) so the framework never needs shape-axis branching;
    the ``LayoutTag`` defines the underlying physical memory order.

    ``dtype`` is optional for standard and scale layouts, and required for
    2D-tiled weight layouts so K padding can be derived from the stored element
    width.
    """
    tag = _as_layout_tag(layout)
    if tag == LayoutTag.NONE:
        raise ValueError("layout_shape: NONE layout has no tensor shape")
    if any(dim <= 0 for dim in logical_shape):
        raise ValueError(
            f"layout_shape({tag.name}): all logical dimensions must be positive, "
            f"got {logical_shape}"
        )

    # --- Standard weight layouts ---
    if tag in (LayoutTag.ENK, LayoutTag.EKN):
        if len(logical_shape) != 3:
            raise ValueError(
                f"layout_shape({tag.name}): expected 3D (E, N, K), got {logical_shape}"
            )
        return tuple(logical_shape)

    # --- 2D-tiled weight layouts ---
    if tag in _TILED_WEIGHT_LAYOUTS:
        if len(logical_shape) != 3:
            raise ValueError(
                f"layout_shape({tag.name}): expected 3D (E, N, K_stored), "
                f"got {logical_shape}"
            )
        if dtype is None:
            raise ValueError(
                f"layout_shape({tag.name}): dtype is required for tiled/packed layouts"
            )
        if dtype not in _SUPPORTED_WEIGHT_DTYPES:
            raise ValueError(
                f"layout_shape({tag.name}): unsupported weight dtype {dtype}"
            )
        if tag in _FOUR_BIT_INTERLEAVED_LAYOUTS and dtype not in _PACKED_4BIT_DTYPES:
            raise ValueError(
                f"layout_shape({tag.name}): 4-bit interleaved layout requires "
                f"uint8, float4_e2m1fn_x2, or int8 storage dtype, got {dtype}"
            )
        e, n, k_stored = logical_shape
        geom = layout_geometry(tag)
        if n % geom.tile_cols != 0:
            raise ValueError(
                f"layout_shape({tag.name}): N must be a multiple of "
                f"{geom.tile_cols}, got N={n}"
            )
        k_align_bytes = geom.word_bytes * geom.tile_rows * geom.k_group
        k_align_stored = k_align_bytes // dtype.itemsize
        return (e, n, _round_up(k_stored, k_align_stored))

    # --- Scale layouts ---
    if tag in (LayoutTag.ENG, LayoutTag.EGN):
        if len(logical_shape) != 3:
            raise ValueError(
                f"layout_shape({tag.name}): expected 3D (E, N_s, G), got {logical_shape}"
            )
        return tuple(logical_shape)
    if tag == LayoutTag.E:
        if len(logical_shape) != 1:
            raise ValueError(
                f"layout_shape(E): expected 1D (E,), got {logical_shape}"
            )
        return tuple(logical_shape)
    if tag == LayoutTag.EGN_PAD64:
        if len(logical_shape) == 1:
            (e,) = logical_shape
            return (e, _SCALE_PAD64, _TENSOR_SCALE_K)
        if len(logical_shape) == 3:
            e, ns, g = logical_shape
            return (e, _round_up(ns, _SCALE_PAD64), g)
        raise ValueError(
            f"layout_shape(EGN_PAD64): expected 1D (E,) or 3D (E, N_s, G), "
            f"got {logical_shape}"
        )

    raise ValueError(f"unhandled layout tag: {tag}")


def choose_layout(
    ranked_lists: Sequence[Sequence[LayoutPair]],
) -> Optional[LayoutPair]:
    """Select the highest-ranked ``LayoutPair`` supported by all readers.

    Uses the primary kernel's preference order (``ranked_lists[0]``) for
    priority. Returns ``None`` if ``ranked_lists`` is empty or no common pair
    exists.
    """
    if not ranked_lists:
        return None
    others = [set(lst) for lst in ranked_lists[1:]]
    return next(
        (pair for pair in ranked_lists[0] if all(pair in s for s in others)),
        None,
    )


def query_supported_layouts(
    op: str,
    arch: str,
    E: int,
    K: int,
    N: int,
    block_n: int,
    block_k: int,
    src_dt: torch.dtype,
    wei_dt: torch.dtype,
    scale_dt: Optional[torch.dtype],
) -> list[LayoutPair]:
    """Return ``(weight, scale)`` layout pairs supported by ``op`` for this static problem.

    Results are ordered from highest performance to lowest; returns an empty
    list if unsupported. Depends strictly on these static arguments (never on
    dynamic token count ``M`` or inference phase).

    ``block_n`` and ``block_k`` specify logical quantization scale granularity:
      - ``(128, 128)`` for block-wise FP8
      - ``(1, 32)`` for MXFP4 / MXFP8
      - ``(1, 16)`` for NVFP4
      - ``(1, 0)`` or ``(1, K)`` for per-channel (N) / per-expert scales (e.g. INT4 x INT8)
      - ``(0, 0)`` for per-expert / per-tensor scales or unquantized weights

    Note: ``op="moe_gemm"`` covers unfused ``moe_gemm`` (``activation=None``).
    Fused gate/up (``activation="silu"``) requires gate/up row interleaving and
    is not yet advertised by this query.
    """
    if arch != "xe3p":
        return []
    if E <= 0 or K <= 0 or N <= 0:
        return []

    if op == "moe_gemm":
        return _query_moe_gemm(E, K, N, block_n, block_k, src_dt, wei_dt, scale_dt)
    if op == "megamoe_decode":
        return _query_megamoe_decode(
            E, K, N, block_n, block_k, src_dt, wei_dt, scale_dt
        )
    return []


def _query_moe_gemm(
    E: int,
    K: int,
    N: int,
    block_n: int,
    block_k: int,
    src_dt: torch.dtype,
    wei_dt: torch.dtype,
    scale_dt: Optional[torch.dtype],
) -> list[LayoutPair]:
    # moe_gemm requires K % 16 == 0 and N * sizeof(bf16) % 64 == 0 (N % 32 == 0).
    if K % 16 != 0 or N % 32 != 0:
        return []

    # BF16 (unquantized)
    if (
        src_dt == torch.bfloat16
        and wei_dt == torch.bfloat16
        and scale_dt is None
        and (block_n, block_k) == (0, 0)
    ):
        return [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE))]

    # FP8 x FP8 (per-tensor E8M0/FP32, MX 1x32, or 128x128 block)
    if src_dt == torch.float8_e4m3fn and wei_dt == torch.float8_e4m3fn:
        # fp8 weights are prepacked in 2 K atoms per group; 128x128 block scales
        # are read unpadded.
        if scale_dt == torch.float8_e8m0fnu and (block_n, block_k) in (
            (0, 0),
            (1, 32),
        ):
            return [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.EGN_PAD64))]
        if scale_dt == torch.float32 and (block_n, block_k) == (0, 0):
            return [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.E))]
        if scale_dt == torch.float32 and (block_n, block_k) == (128, 128):
            return [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.ENG))]
        return []

    # MXFP4 (e2m1 x e2m1)
    if (
        src_dt in _PACKED_FP4_DTYPES
        and wei_dt in _PACKED_FP4_DTYPES
        and scale_dt == torch.float8_e8m0fnu
        and (block_n, block_k) == (1, 32)
    ):
        return [LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64))]

    # W4A8 (e4m3 x e2m1)
    if (
        src_dt == torch.float8_e4m3fn
        and wei_dt in _PACKED_FP4_DTYPES
        and scale_dt == torch.float8_e8m0fnu
        and (block_n, block_k) == (1, 32)
    ):
        return [
            LayoutPair(
                int(LayoutTag.EKN_8R16C_FP4_TO_E4M3), int(LayoutTag.EGN_PAD64)
            )
        ]

    # INT4 x INT8 (s4 weights under int8 activations; per-channel N scale)
    if (
        src_dt == torch.int8
        and wei_dt in (torch.uint8, torch.int8)
        and scale_dt in (torch.float32, torch.float16)
        and block_n == 1
        and block_k in (0, K)
        and K <= _INT4_INT8_MAX_K
    ):
        return [
            LayoutPair(
                int(LayoutTag.EKN_8R16C_S4_TO_S8), int(LayoutTag.EGN_PAD64)
            )
        ]

    return []


def _query_megamoe_decode(
    E: int,
    K: int,
    N: int,
    block_n: int,
    block_k: int,
    src_dt: torch.dtype,
    wei_dt: torch.dtype,
    scale_dt: Optional[torch.dtype],
) -> list[LayoutPair]:
    if E > 1024:
        return []

    # BF16 / FP16 routed experts: H % 64 == 0, I % 32 == 0 -> K % 32 == 0, N % 64 == 0
    if (
        src_dt in (torch.bfloat16, torch.float16)
        and wei_dt == src_dt
        and scale_dt is None
        and (block_n, block_k) == (0, 0)
        and K % 32 == 0
        and N % 64 == 0
    ):
        return [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE))]

    if K % 64 != 0 or N % 64 != 0:
        return []

    # MXFP4 routed experts (bf16 or quantized e2m1 activations)
    if (
        (src_dt == torch.bfloat16 or src_dt in _PACKED_FP4_DTYPES)
        and wei_dt in _PACKED_FP4_DTYPES
        and scale_dt == torch.float8_e8m0fnu
        and (block_n, block_k) == (1, 32)
    ):
        return [
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.ENG)),
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN)),
        ]

    # MXFP8 routed experts (bf16 activations quantized in-kernel)
    if (
        src_dt == torch.bfloat16
        and wei_dt == torch.float8_e4m3fn
        and scale_dt == torch.float8_e8m0fnu
        and (block_n, block_k) == (1, 32)
    ):
        return [
            LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.EGN)),
            LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.ENG)),
        ]

    return []


def _pack_fp8_ekn_8r16c(enk: torch.Tensor, atoms: int) -> torch.Tensor:
    """Pack [E, N, K] 8-bit weights into EKN_8R16C (atoms=1) or EKN_8R16C_K2
    (atoms=2): [E][K/(32*atoms)][N/16][atoms][8][16] dwords."""
    e, n, k = enk.shape
    if n % 16 != 0:
        raise ValueError(
            f"convert_weight_scale_layout(EKN_8R16C{'_K2' if atoms == 2 else ''}): "
            f"N must be a multiple of 16, got N={n}"
        )
    group = 32 * atoms
    k_padded = _round_up(k, group)
    raw = enk.view(torch.uint8)
    if k_padded != k:
        raw = torch.nn.functional.pad(raw, (0, k_padded - k))
    packed = (
        raw.view(e, n // 16, 16, k_padded // group, atoms, 8, 4)
        .permute(0, 3, 1, 4, 5, 2, 6)
        .contiguous()
    )
    return packed.view(enk.dtype).view(e, n, k_padded)


def _ensure_out_of_place(out: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """Guarantee independent storage even when singleton dims make transpose contiguous."""
    return out.clone() if out.data_ptr() == src.data_ptr() else out


def _convert_weight(
    weight: torch.Tensor, src_w: LayoutTag, dst_w: LayoutTag
) -> torch.Tensor:
    from .moe_weights import prepack_moe_weights_xe3

    if weight.dim() != 3:
        raise ValueError(
            f"convert_weight_scale_layout: weight must be 3D, got {weight.dim()}D"
        )
    if weight.dtype not in _SUPPORTED_WEIGHT_DTYPES:
        raise ValueError(
            f"convert_weight_scale_layout: unsupported weight dtype {weight.dtype}"
        )

    is_4bit = weight.dtype in _PACKED_4BIT_DTYPES
    e, n, k_stored = weight.shape
    if src_w == LayoutTag.EKN:
        if is_4bit:
            raise ValueError(
                f"convert_weight_scale_layout: packed 4-bit weights ({weight.dtype}) "
                f"must use ENK source layout, got EKN"
            )
        if dst_w == LayoutTag.EKN:
            return weight.clone()
        # Logical shape is (E, N, K); physical memory is contiguous [E, K, N].
        enk = weight.view(e, k_stored, n).transpose(1, 2).contiguous()
    else:
        enk = weight

    if dst_w == LayoutTag.ENK:
        return _ensure_out_of_place(enk, weight)

    if dst_w == LayoutTag.EKN:
        if is_4bit:
            raise ValueError(
                f"convert_weight_scale_layout: packed 4-bit weights ({weight.dtype}) "
                f"cannot be converted to EKN"
            )
        return _ensure_out_of_place(
            enk.transpose(1, 2).contiguous().view(e, n, k_stored), weight
        )

    if dst_w == LayoutTag.EKN_8R16C:
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return _pack_fp8_ekn_8r16c(enk, 1)
        if is_4bit:
            return prepack_moe_weights_xe3(enk.view(torch.uint8)).view(weight.dtype)
        raise ValueError(
            f"convert_weight_scale_layout: unsupported EKN_8R16C conversion for "
            f"weight dtype {weight.dtype}"
        )

    if dst_w == LayoutTag.EKN_8R16C_K2:
        if weight.dtype in (torch.bfloat16, torch.float16):
            return prepack_moe_weights_xe3(enk)
        if weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            return _pack_fp8_ekn_8r16c(enk, 2)
        raise ValueError(
            f"convert_weight_scale_layout: unsupported EKN_8R16C_K2 conversion for "
            f"weight dtype {weight.dtype}"
        )

    if dst_w == LayoutTag.EKN_8R16C_FP4_TO_E4M3:
        if weight.dtype not in _PACKED_FP4_DTYPES:
            raise ValueError(
                f"convert_weight_scale_layout: EKN_8R16C_FP4_TO_E4M3 requires "
                f"uint8 or float4_e2m1fn_x2 weight dtype, got {weight.dtype}"
            )
        return prepack_moe_weights_xe3(
            enk.view(torch.uint8), activation_dtype=torch.float8_e4m3fn
        ).view(weight.dtype)

    if dst_w == LayoutTag.EKN_8R16C_S4_TO_S8:
        if weight.dtype not in (torch.uint8, torch.int8):
            raise ValueError(
                f"convert_weight_scale_layout: EKN_8R16C_S4_TO_S8 requires uint8 or "
                f"int8 weight dtype, got {weight.dtype}"
            )
        return prepack_moe_weights_xe3(
            enk.view(torch.uint8), activation_dtype=torch.int8
        ).view(weight.dtype)

    raise ValueError(
        f"convert_weight_scale_layout: unsupported dst_layout.weight {dst_w.name}"
    )


def _convert_scale(
    scale: torch.Tensor, src_s: LayoutTag, dst_s: LayoutTag
) -> torch.Tensor:
    is_e8m0 = scale.dtype == torch.float8_e8m0fnu
    raw = scale.view(torch.uint8) if is_e8m0 else scale

    if src_s == LayoutTag.E:
        if raw.dim() != 1:
            raise ValueError(
                f"convert_weight_scale_layout: E scale must be 1D [E], "
                f"got shape {tuple(scale.shape)}"
            )
        if dst_s == LayoutTag.E:
            out = raw.clone()
        elif dst_s == LayoutTag.EGN_PAD64:
            e = raw.shape[0]
            # Physical layout is [E, G=2, N_s_pad=64], viewed with logical shape [E, 64, 2].
            out = (
                raw.view(e, 1, 1)
                .expand(e, _TENSOR_SCALE_K, _SCALE_PAD64)
                .contiguous()
                .view(e, _SCALE_PAD64, _TENSOR_SCALE_K)
            )
        else:
            raise ValueError(
                f"convert_weight_scale_layout: cannot convert 1D E scale to {dst_s.name}"
            )
        return out.view(scale.dtype) if is_e8m0 else out

    if raw.dim() != 3:
        raise ValueError(
            f"convert_weight_scale_layout: {src_s.name} scale must be 3D, "
            f"got shape {tuple(scale.shape)}"
        )
    if dst_s == LayoutTag.E:
        raise ValueError(
            f"convert_weight_scale_layout: cannot convert 3D {src_s.name} scale to E"
        )

    # Logical shape is always (E, N_s, G); EGN stores physical [E, G, N_s].
    e, ns, g = raw.shape
    if dst_s == LayoutTag.ENG:
        out = (
            raw.clone()
            if src_s == LayoutTag.ENG
            else _ensure_out_of_place(
                raw.view(e, g, ns).transpose(1, 2).contiguous(), raw
            )
        )
    elif dst_s == LayoutTag.EGN:
        out = (
            raw.clone()
            if src_s == LayoutTag.EGN
            else _ensure_out_of_place(
                raw.transpose(1, 2).contiguous().view(e, ns, g), raw
            )
        )
    elif dst_s == LayoutTag.EGN_PAD64:
        egn = (
            raw.view(e, g, ns)
            if src_s == LayoutTag.EGN
            else raw.transpose(1, 2).contiguous()
        )
        padded_ns = _round_up(ns, _SCALE_PAD64)
        if padded_ns == ns:
            out_phys = _ensure_out_of_place(egn, raw)
        else:
            out_phys = torch.nn.functional.pad(egn, (0, padded_ns - ns))
        out = out_phys.view(e, padded_ns, g)
    else:
        raise ValueError(
            f"convert_weight_scale_layout: unsupported dst_layout.scale {dst_s.name}"
        )
    return out.view(scale.dtype) if is_e8m0 else out


def convert_weight_scale_layout(
    weight: torch.Tensor,
    scale: Optional[torch.Tensor],
    src_layout: LayoutPair,
    dst_layout: LayoutPair,
) -> tuple[TaggedTensor, Optional[TaggedTensor]]:
    """Out-of-place layout transformation from ``src_layout`` to ``dst_layout``.

    ``weight`` and ``scale`` must be contiguous, TP/EP-sharded tensors in a
    standard ``src_layout``. Output shapes match ``layout_shape(dst_layout, ...)``.
    Raises ``ValueError`` on invalid layout tags or unsupported conversions.
    """
    src_w = _as_layout_tag(src_layout.weight)
    src_s = _as_layout_tag(src_layout.scale)
    dst_w = _as_layout_tag(dst_layout.weight)
    dst_s = _as_layout_tag(dst_layout.scale)

    if src_w not in (LayoutTag.ENK, LayoutTag.EKN):
        raise ValueError(
            f"convert_weight_scale_layout: src_layout.weight must be a standard "
            f"weight layout (ENK or EKN), got {src_w.name}"
        )
    if dst_w not in _WEIGHT_LAYOUTS:
        raise ValueError(
            f"convert_weight_scale_layout: invalid dst_layout.weight {dst_w.name}"
        )
    if not weight.is_contiguous():
        raise ValueError("convert_weight_scale_layout: weight must be contiguous")

    if scale is None:
        if src_s != LayoutTag.NONE or dst_s != LayoutTag.NONE:
            raise ValueError(
                f"convert_weight_scale_layout: scale is None, expected NONE scale "
                f"tags, got src={src_s.name}, dst={dst_s.name}"
            )
    else:
        if src_s not in (LayoutTag.ENG, LayoutTag.EGN, LayoutTag.E):
            raise ValueError(
                f"convert_weight_scale_layout: src_layout.scale must be a standard "
                f"scale layout (ENG, EGN, or E), got {src_s.name}"
            )
        if dst_s not in _SCALE_LAYOUTS:
            raise ValueError(
                f"convert_weight_scale_layout: invalid dst_layout.scale {dst_s.name}"
            )
        if not scale.is_contiguous():
            raise ValueError("convert_weight_scale_layout: scale must be contiguous")
        if scale.shape[0] != weight.shape[0]:
            raise ValueError(
                f"convert_weight_scale_layout: weight and scale expert counts differ "
                f"({weight.shape[0]} vs {scale.shape[0]})"
            )

    out_w = _convert_weight(weight, src_w, dst_w)
    out_s = _convert_scale(scale, src_s, dst_s) if scale is not None else None
    return (
        TaggedTensor(out_w, int(dst_w)),
        TaggedTensor(out_s, int(dst_s)) if out_s is not None else None,
    )