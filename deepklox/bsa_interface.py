# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BSA (Block-Sparse Attention) interface for CRI/Xe3P:

* ``Q64`` - FP8 E4M3, 64-token route blocks.
* ``BF16`` - BF16-native, 128-token route blocks,
  no quantization (cutlass-bsa-bf16 a03 lineage; shares the bsa64 kernel
  family with Q64 - one kernel path, dtype-specialized instantiations).

(The original FP8-Q128 backend - 128-token route blocks on its own vendored
mainloop - was retired 2026-10-03; Q64 supersedes it at higher TOPS and the
BF16 family covers the 128-token contract. Callers passing ``block_size=128``
with fp8 get a clear migration error.)

All are fed by a clone of the SageAttention V3 Hybrid sparse router. FP8 uses
dynamic Sage Q-row/centered-K16/V-channel scaling. Q and K are pooled per block,
and the surviving route blocks become the (counts, indices) metadata the
kernels walk. Coexists with
``sageattn_v3_hybrid`` (MXFP4/MXFP8, 512-token query blocks) as an alternative
sparse backend for A/B work. ``DEEPKLOX_BSA=1`` (the default for Xe3P
builds) enables both families.
"""

import math
import weakref
from collections import OrderedDict
from threading import Lock
from typing import NamedTuple, Optional

import torch

from .sageattn_interface import (
    _attention_shape,
    _is_cri,
    _normalize_layout,
)

_HAS_BSA64 = hasattr(torch.ops.deepklox, "bsa64_attn")        # FP8 Q64 family
_HAS_BSA_BF16 = hasattr(torch.ops.deepklox, "bsa_bf16_attn")  # BF16 family

BLOCK_SIZE = 64  # Legacy FP8 default route-block unit
_FP8_ROUTE_BLOCK_SIZES = (64,)
_BF16_ROUTE_BLOCK_SIZES = (128,)
_BSA_METADATA_VALIDATION_TOKEN = object()
_BSA_INT_MAX = 2**31 - 1
_BSA_LONG_MAX_HEAD_CHUNK = 8
_BSA_LONG_PACKED_WORKING_SET_BYTES = 1024 * 1024**2
_BSA_BF16_PACKED_WORKING_SET_BYTES = 384 * 1024**2
_BSA_SHORT_BYTES_PER_HEAD = 64 * 1024**2


class _BsaSagePrepared(NamedTuple):
    """Internal operands for the Sage FP8 contract."""

    q_quant: torch.Tensor
    k_quant: torch.Tensor
    v_quant: torch.Tensor
    q_scale: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    counts: torch.Tensor
    indices: torch.Tensor
    heads: int
    seq_len_q: int
    seq_len_kv: int
    layout: str
    block_size: int
    compute_block_size: Optional[int] = None


def _prepare_sage_qrow_k16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    counts: torch.Tensor,
    indices: torch.Tensor,
    tensor_layout: str = "HND",
    block_size: int = BLOCK_SIZE,
    tile_dest: Optional[torch.Tensor] = None,
) -> _BsaSagePrepared:
    """Prepare the internal Sage Q-row/centered-K16/V-channel representation.

    ``tile_dest`` (int32 old -> new 64-token tile map) writes the quantized
    K/V tiles and K scales in permuted order.
    """
    if not _HAS_BSA64 or not hasattr(torch.ops.deepklox, "bsa64_prepare_sage_qrow_k16"):
        raise RuntimeError("direct Sage BSA preparation was not built")
    layout = _normalize_layout(tensor_layout)
    if block_size not in _FP8_ROUTE_BLOCK_SIZES:
        raise ValueError(
            "FP8 block_size must be 64, got "
            f"{block_size}"
        )
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("Q/K/V must be rank-4 HND/NHD tensors")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError(
            "BSA is forward/inference-only and does not support autograd"
        )
    _, heads, sq, _ = _attention_shape(q, layout)
    _, _, skv, _ = _attention_shape(k, layout)
    compute_block_size = 64 if block_size == 256 else block_size
    extra = {} if tile_dest is None else {"tile_dest": tile_dest}
    q_quant, k_quant, v_quant, q_scale, k_scale, v_scale = (
        torch.ops.deepklox.bsa64_prepare_sage_qrow_k16(
            q, k, v, layout == "NHD", compute_block_size, **extra
        )
    )
    return _BsaSagePrepared(
        q_quant, k_quant, v_quant, q_scale, k_scale, v_scale,
        counts, indices, heads, sq, skv, layout, block_size,
        compute_block_size,
    )


def _bsa_storage_span(tensor: torch.Tensor) -> int:
    return sum((size - 1) * stride
               for size, stride in zip(tensor.shape, tensor.stride())) + 1


def _validate_bsa_head_dim_stride(tensor: torch.Tensor, name: str) -> None:
    """The quantizer reads 8 contiguous head_dim elements per vector access."""
    if any(step <= 0 for step in tensor.stride()):
        raise ValueError(
            f"{name} must have strictly positive strides, got {tensor.stride()}; "
            "broadcast (0) or negative strides alias rows the kernels write "
            "independently. Materialize the tensor with .contiguous() first."
        )
    if tensor.stride()[-1] != 1:
        raise ValueError(
            f"{name} must have a contiguous head_dim (stride {tensor.stride()} "
            "with last element 1). Call .contiguous() first."
        )


def _validate_head_chunk_size(head_chunk_size: Optional[int]) -> None:
    if head_chunk_size is not None and (
        isinstance(head_chunk_size, bool)
        or not isinstance(head_chunk_size, int)
        or head_chunk_size <= 0
    ):
        raise ValueError("head_chunk_size must be a positive integer or None")


def _bsa_long_head_chunk_size(sq: int, skv: int, block_size: int) -> int:
    """Balance long-shape launch amortization against packed Q/K/V footprint."""
    padded_q = math.ceil(sq / block_size) * block_size
    padded_kv = math.ceil(skv / block_size) * block_size
    bytes_per_head = (padded_q + 2 * padded_kv) * 128
    cache_heads = max(
        1, _BSA_LONG_PACKED_WORKING_SET_BYTES // bytes_per_head
    )
    int_heads = min(
        _BSA_INT_MAX // (padded_q * 128),
        _BSA_INT_MAX // (padded_kv * 128),
    )
    return max(
        1, min(_BSA_LONG_MAX_HEAD_CHUNK, cache_heads, int_heads)
    )


def _bsa_requires_head_chunking(
    heads: int, sq: int, skv: int, block_size: int
) -> bool:
    padded_q = math.ceil(sq / block_size) * block_size
    padded_kv = math.ceil(skv / block_size) * block_size
    bytes_per_head = (padded_q + 2 * padded_kv) * 128
    return (
        max(padded_q, padded_kv) * heads * 128 > _BSA_INT_MAX
        or (
            bytes_per_head >= _BSA_SHORT_BYTES_PER_HEAD
            and _bsa_long_head_chunk_size(sq, skv, block_size) < heads
        )
    )


def _bsa_bf16_head_chunk_size(sq: int, skv: int, block_size: int) -> int:
    """Keep each native BF16 Q/K/V group cache-local and int-addressable."""
    padded_q = math.ceil(sq / block_size) * block_size
    padded_kv = math.ceil(skv / block_size) * block_size
    bytes_per_head = (padded_q + 2 * padded_kv) * 128 * 2
    cache_heads = max(
        1, _BSA_BF16_PACKED_WORKING_SET_BYTES // bytes_per_head
    )
    int_heads = min(
        _BSA_INT_MAX // (padded_q * 128),
        _BSA_INT_MAX // (padded_kv * 128),
    )
    return max(1, min(cache_heads, int_heads))


def _require_bsa() -> None:
    """Cheap entry check: a CRI device and at least one built BSA family.
    The specific family is checked at dispatch (mirrors the sageattn family
    availability checks)."""
    if not (_HAS_BSA64 or _HAS_BSA_BF16):
        raise RuntimeError(
            "This extension was built without any BSA backend. Rebuild on "
            "CRI with DEEPKLOX_BSA=1."
        )
    if not _is_cri():
        raise RuntimeError("bsa_attention is supported on CRI (Xe3P) only")


def _require_bsa_family(present: bool, name: str) -> None:
    if not present:
        raise RuntimeError(
            f"This extension was built without the {name} BSA backend. "
            "Rebuild on CRI with DEEPKLOX_BSA=1."
        )


def bsa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    sparsity: float = 0.0,
    block_size: Optional[int] = None,
    precision: str = "fp8",
    head_chunk_size: Optional[int] = None,
    optimize_runs: bool = False,
    route_optimized: bool = True,
    validate_metadata: bool = False,
) -> torch.Tensor:
    """Run CRI block-sparse attention with the FP8 or BF16 backend.

    BF16 ``[B,H,S,D]`` (HND) or ``[B,S,H,D]`` (NHD) inputs with ``B=1``,
    ``Hq == Hkv``, ``D=128``, non-causal, and any positive S produce packed
    BF16 output in the caller's layout. Both paths require a contiguous head
    dimension. FP8 also requires contiguous Q/K/V.

    FP8 routes 64-token blocks and uses native-layout Sage
    quantization with per-row Q and centered K/16 scales. BF16 routes
    128-token blocks through its native combined bridge.
    Both paths accept
    the full logical head set and launch cache-sized,
    signed-32-bit-addressable head windows. Set ``head_chunk_size`` to override
    either backend's automatic grouping.

    ``sparsity`` is the fraction of K route blocks to drop, in ``[0, 1)``.
    Selection is computed per query block using the precision's block size.
    ``0`` (the default) selects every block.

    ``optimize_runs`` encodes the router output as CPU two-run metadata for
    the FP8 native consumer. ``route_optimized`` selects the radix router
    over the ATen top-k fallback (FP8 only).

    ``validate_metadata`` checks the router output before the kernel walk. It is
    off by default, matching ``_attention_sage_prepared``: the check reads a
    device status word back to the host (``status.to(at::kCPU).item()``), which
    drains the queue and makes the call unusable under XPUGraph capture. Pass
    ``True`` when debugging metadata, not on a hot path. Metadata produced by
    ``bsa_attention`` itself is already shaped by the router, so the default
    trusts it as every other BSA entry point does.
    """
    _require_bsa()
    if q.device.type != "xpu" or k.device.type != "xpu" or v.device.type != "xpu":
        raise ValueError("bsa_attention requires XPU Q/K/V tensors")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("bsa_attention requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("bsa_attention requires rank-4 Q/K/V tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("bsa_attention requires Q/K/V on the same XPU device")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError(
            "BSA is forward/inference-only and does not support autograd"
        )

    layout = _normalize_layout(tensor_layout)
    B, Hq, Sq, D = _attention_shape(q, layout)
    Bk, Hkv, Skv, Dk = _attention_shape(k, layout)
    Bv, Hkv_v, Skv_v, Dv = _attention_shape(v, layout)
    if B != 1 or Bk != 1 or Bv != 1:
        raise ValueError("bsa_attention supports B=1 only")
    if Hq <= 0 or Hq != Hkv or Hq != Hkv_v:
        raise ValueError("bsa_attention supports MHA only (Hq == Hkv > 0)")
    if D != 128 or Dk != 128 or Dv != 128:
        raise ValueError("bsa_attention supports head_dim=128 only")
    if Skv != Skv_v:
        raise ValueError("bsa_attention requires k and v to have identical "
                         "[B,H,Skv,D] shapes (Q may use a different Sq)")
    if Sq <= 0 or Skv <= 0:
        raise ValueError("bsa_attention requires positive sequence lengths")

    for name, tensor in (("Q", q), ("K", k), ("V", v)):
        _validate_bsa_head_dim_stride(tensor, name)
    _validate_head_chunk_size(head_chunk_size)
    if precision not in ("fp8", "bf16"):
        raise ValueError("precision must be 'fp8' or 'bf16'")
    if block_size is None:
        block_size = 128 if precision == "bf16" else 64
    if precision == "bf16":
        if block_size not in _BF16_ROUTE_BLOCK_SIZES:
            raise ValueError(
                "BF16 block_size must be 128, got "
                f"{block_size}"
            )
        _require_bsa_family(_HAS_BSA_BF16, "BF16")
        entry = torch.ops.deepklox.bsa_bf16_attn
    elif block_size in _FP8_ROUTE_BLOCK_SIZES:
        _require_bsa_family(_HAS_BSA64, "FP8 Q64")
    elif block_size == 128:
        raise ValueError(
            "the FP8 Q128 backend was removed; fp8 uses block_size=64, "
            "the BF16 backend covers the 128-token contract via "
            "precision='bf16'")
    else:
        raise ValueError(
            "FP8 block_size must be 64, got "
            f"{block_size}"
        )

    if sparsity is None:
        ratio = 0.0
    else:
        if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)):
            raise ValueError(
                f"sparsity must be a real number in [0, 1) or None, got "
                f"{type(sparsity).__name__}"
            )
        ratio = float(sparsity)
        if not math.isfinite(ratio) or ratio < 0.0 or ratio >= 1.0:
            raise ValueError(
                f"sparsity must be a finite number in [0, 1), got {sparsity}"
            )
    for name, flag in (
        ("optimize_runs", optimize_runs),
        ("route_optimized", route_optimized),
        ("validate_metadata", validate_metadata),
    ):
        if not isinstance(flag, bool):
            raise ValueError(f"{name} must be a bool, got {type(flag).__name__}")
    if precision == "bf16":
        out = torch.empty(tuple(q.shape), dtype=torch.bfloat16, device=q.device)
        entry(
            q, k, v, out, layout == "NHD", ratio,
            head_chunk_size or 0, validate_metadata,
            block_size,
        )
        return out

    counts, indices = torch.ops.deepklox.bsa64_routing(
        q, k, layout == "NHD", ratio, route_optimized, block_size
    )
    prepared = _prepare_sage_qrow_k16(
        q, k, v, counts, indices, layout, block_size
    )
    return _attention_sage_prepared(
        prepared, optimize_runs=optimize_runs, head_chunk_size=head_chunk_size,
        validate_metadata=validate_metadata,
    )


def _sage_output(prepared: _BsaSagePrepared) -> torch.Tensor:
    shape = ((1, prepared.heads, prepared.seq_len_q, 128)
             if prepared.layout == "HND"
             else (1, prepared.seq_len_q, prepared.heads, 128))
    return torch.empty(
        shape, dtype=torch.bfloat16, device=prepared.q_quant.device
    )


def _attention_sage_prepared(
    prepared: _BsaSagePrepared,
    out: Optional[torch.Tensor] = None,
    *,
    optimize_runs: bool = False,
    head_chunk_size: Optional[int] = None,
    validate_metadata: bool = False,
    runs: Optional[torch.Tensor] = None,
    tile_valid: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run the prepared Sage FP8 Q-row/centered-K16/V-channel scale contract.

    ``optimize_runs`` detects one/two-run or constant-stride sparse rows and uses
    compact traversal only when every row in a native call is encodable.
    It also uses wide head windows for small packed Sage heads. Detection is
    repeated when ``runs`` is omitted; callers with cached run metadata pass it
    explicitly and invalidate it with the same tensor-version signature.
    ``head_chunk_size`` forces Python-level head chunks when provided.
    ``tile_valid`` is an optional int32 ``[1 or H, ceil(Skv/64)]`` count of
    valid keys per 64-key tile; keys past it are masked.
    """
    if not isinstance(optimize_runs, bool):
        raise ValueError("optimize_runs must be a bool")
    _validate_head_chunk_size(head_chunk_size)
    route_block_size = prepared.block_size
    compute_block_size = prepared.compute_block_size or (
        64 if route_block_size == 256 else route_block_size
    )
    # Route 256 expands to native 64 blocks inside the C++ call, so it can
    # still use the wide Sage head window even though encoded runs are only
    # valid for route blocks up to 128.
    route_optimize_runs = optimize_runs
    if out is None:
        out = _sage_output(prepared)
    padded_q = (
        math.ceil(prepared.seq_len_q / compute_block_size)
        * compute_block_size
    )
    padded_kv = (
        math.ceil(prepared.seq_len_kv / compute_block_size)
        * compute_block_size
    )
    automatic_chunk_size = _bsa_long_head_chunk_size(
        prepared.seq_len_q, prepared.seq_len_kv, compute_block_size
    )
    needs_automatic_chunk = _bsa_requires_head_chunking(
        prepared.heads, prepared.seq_len_q, prepared.seq_len_kv,
        compute_block_size,
    )
    if head_chunk_size is not None or needs_automatic_chunk:
        chunk_size = head_chunk_size or automatic_chunk_size
        q = prepared.q_quant.view(prepared.heads, padded_q, 128)
        k = prepared.k_quant.view(prepared.heads, padded_kv, 128)
        v = prepared.v_quant.view(prepared.heads, padded_kv, 128)
        q_blocks = math.ceil(prepared.seq_len_q / route_block_size)
        for start in range(0, prepared.heads, chunk_size):
            end = min(start + chunk_size, prepared.heads)
            row_start, row_end = start * q_blocks, end * q_blocks
            chunk_out = (
                out[:, start:end]
                if prepared.layout == "HND"
                else torch.empty(
                    (1, prepared.seq_len_q, end - start, 128),
                    dtype=torch.bfloat16,
                    device=out.device,
                )
            )
            torch.ops.deepklox.bsa64_attn_prepared_sage(
                q[start:end].flatten(),
                k[start:end].flatten(),
                v[start:end].flatten(),
                prepared.q_scale[start:end],
                prepared.k_scale[start:end],
                prepared.v_scale[start:end],
                prepared.counts[row_start:row_end],
                prepared.indices[row_start:row_end],
                chunk_out,
                prepared.layout == "NHD",
                prepared.seq_len_kv,
                route_optimize_runs,
                validate_metadata,
                route_block_size,
                compute_block_size,
                None
                if runs is None or not route_optimize_runs
                else runs[row_start:row_end],
                None
                if tile_valid is None
                else (
                    tile_valid
                    if tile_valid.shape[0] == 1
                    else tile_valid[start:end]
                ),
            )
            if prepared.layout == "NHD":
                out[:, :, start:end].copy_(chunk_out)
        return out
    torch.ops.deepklox.bsa64_attn_prepared_sage(
        prepared.q_quant, prepared.k_quant, prepared.v_quant,
        prepared.q_scale, prepared.k_scale, prepared.v_scale,
        prepared.counts, prepared.indices, out, prepared.layout == "NHD",
        prepared.seq_len_kv,
        route_optimize_runs,
        validate_metadata,
        route_block_size,
        compute_block_size,
        runs if route_optimize_runs else None,
        tile_valid,
    )
    return out


class _BSATupleDict(dict):
    """Ordered result compatible with cuDNN frontend BSA tuple/dict access."""

    def __init__(self, **values):
        super().__init__(values)
        self._keys = tuple(values)

    def __iter__(self):
        return (self[key] for key in self._keys)

    def __getitem__(self, key):
        if isinstance(key, int):
            key = self._keys[key]
        return super().__getitem__(key)


def _cudnn_bsa_layout(layout: str) -> str:
    normalized = layout.lower()
    if normalized == "bhsd":
        return "HND"
    if normalized == "bshd":
        return "NHD"
    raise ValueError("layout must be 'bhsd' or 'bshd'")


def _prepare_cudnn_bsa_metadata(
    q: torch.Tensor,
    k: torch.Tensor,
    q2k_block_index: torch.Tensor,
    block_sparse_num: Optional[int],
    q2k_block_nums: Optional[torch.Tensor],
    sparse_block_size: int,
    layout: str,
    allow_empty_block_nums: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    _, heads, sq, _ = _attention_shape(q, layout)
    _, kv_heads, skv, _ = _attention_shape(k, layout)
    if heads != kv_heads:
        raise ValueError("DeepKLOX BSA currently supports MHA only (Hq == Hkv)")
    q_blocks = math.ceil(sq / sparse_block_size)
    kv_blocks = math.ceil(skv / sparse_block_size)
    expected_prefix = (1, heads, q_blocks)
    if (
        q2k_block_index.device != q.device
        or q2k_block_index.dtype != torch.int32
        or q2k_block_index.ndim != 4
        or tuple(q2k_block_index.shape[:3]) != expected_prefix
        or q2k_block_index.shape[3] <= 0
    ):
        raise ValueError(
            "q2k_block_index must be int32 [1,H,ceil(Sq/block),Kmax] "
            "on the Q/K/V XPU"
        )
    capacity = q2k_block_index.shape[3]
    if block_sparse_num is not None:
        if q2k_block_nums is not None:
            raise ValueError(
                "provide exactly one of block_sparse_num or q2k_block_nums"
            )
        if (
            isinstance(block_sparse_num, bool)
            or not isinstance(block_sparse_num, int)
            or not 1 <= block_sparse_num <= capacity
        ):
            raise ValueError("block_sparse_num must be an integer in [1,Kmax]")
        counts_signature = (block_sparse_num, expected_prefix, q.device)
        counts = getattr(
            q2k_block_index, "_deepklox_bsa_uniform_counts", None
        )
        if (
            getattr(
                q2k_block_index,
                "_deepklox_bsa_uniform_counts_signature",
                None,
            )
            != counts_signature
        ):
            counts = torch.full(
                expected_prefix,
                block_sparse_num,
                dtype=torch.int32,
                device=q.device,
            )
            q2k_block_index._deepklox_bsa_uniform_counts = counts
            q2k_block_index._deepklox_bsa_uniform_counts_signature = (
                counts_signature
            )
    else:
        if q2k_block_nums is None:
            raise ValueError(
                "provide exactly one of block_sparse_num or q2k_block_nums"
            )
        if (
            q2k_block_nums.device != q.device
            or q2k_block_nums.dtype != torch.int32
            or tuple(q2k_block_nums.shape) != expected_prefix
        ):
            raise ValueError(
                "q2k_block_nums must be int32 [1,H,ceil(Sq/block)] "
                "on the Q/K/V XPU"
            )
        minimum = 0 if allow_empty_block_nums else 1
        count_min = int(q2k_block_nums.amin().item())
        count_max = int(q2k_block_nums.amax().item())
        if count_min < minimum or count_max > capacity:
            raise ValueError(
                f"q2k_block_nums values must be in [{minimum},Kmax]"
            )
        if count_min == 0:
            raise NotImplementedError(
                "allow_empty_block_nums is not supported by the Xe3P kernel"
            )
        counts = q2k_block_nums
    if capacity > kv_blocks:
        raise ValueError("q2k_block_index Kmax cannot exceed the KV block count")
    return (
        q2k_block_index.contiguous().view(heads * q_blocks, capacity),
        counts.contiguous().view(heads * q_blocks),
    )


_BSA_KV_TILE = 64
_BSA_TILE_VALID_CACHE_LIMIT = 16
_BSA_TILE_VALID_CACHE_LOCK = Lock()


class _BsaTileValidCacheEntry(NamedTuple):
    source: weakref.ReferenceType[torch.Tensor]
    signature: tuple[int, int, torch.Size, tuple[int, ...], int, int]
    tile_valid: Optional[torch.Tensor]


_BSA_TILE_VALID_CACHE: OrderedDict[
    tuple[int, torch.xpu.Stream], _BsaTileValidCacheEntry
] = OrderedDict()


def _cudnn_block_sizes_tile_valid(
    block_sizes: Optional[torch.Tensor],
    q: torch.Tensor,
    skv: int,
    heads: int,
    sparse_block_size: int,
) -> Optional[torch.Tensor]:
    """Validate cuDNN ``block_sizes`` and lower them to 64-key tile counts.

    Each physical KV block keeps its first ``block_sizes[b]`` keys; the rest
    are padding (for example edge tiles of a 3D token tiling). Returns
    ``None`` for full blocks plus the natural sequence tail, so the default
    kernel path is unchanged; otherwise an int32 ``[1 or H, ceil(Skv/64)]``
    tensor of valid keys per 64-key compute tile.
    """
    if block_sizes is None:
        return None
    kv_blocks = math.ceil(skv / sparse_block_size)
    valid_shapes = {
        (kv_blocks,),
        (1, kv_blocks),
        (1, heads, kv_blocks),
    }
    if (
        block_sizes.device != q.device
        or block_sizes.dtype != torch.int32
        or tuple(block_sizes.shape) not in valid_shapes
    ):
        raise ValueError(
            "block_sizes must be int32 (Nkv,), (1,Nkv), or (1,H,Nkv) "
            "on the Q/K/V XPU"
        )
    if block_sizes.is_inference():
        return _lower_bsa_block_sizes(block_sizes, skv, sparse_block_size, kv_blocks)
    with torch.xpu.device(q.device):
        if torch.xpu.is_current_stream_capturing():
            return _lower_bsa_block_sizes(block_sizes, skv, sparse_block_size, kv_blocks)
        stream = torch.xpu.current_stream()

    # The lowered tensor is produced asynchronously on this stream.
    key = (id(block_sizes), stream)
    signature = (
        block_sizes._version,
        block_sizes.data_ptr(),
        block_sizes.shape,
        block_sizes.stride(),
        skv,
        sparse_block_size,
    )
    with _BSA_TILE_VALID_CACHE_LOCK:
        entry = _BSA_TILE_VALID_CACHE.get(key)
        if (
            entry is not None
            and entry.source() is block_sizes
            and entry.signature == signature
        ):
            _BSA_TILE_VALID_CACHE.move_to_end(key)
            return entry.tile_valid

    tile_valid = _lower_bsa_block_sizes(block_sizes, skv, sparse_block_size, kv_blocks)
    with _BSA_TILE_VALID_CACHE_LOCK:
        _BSA_TILE_VALID_CACHE[key] = _BsaTileValidCacheEntry(
            weakref.ref(block_sizes), signature, tile_valid
        )
        _BSA_TILE_VALID_CACHE.move_to_end(key)
        if len(_BSA_TILE_VALID_CACHE) > _BSA_TILE_VALID_CACHE_LIMIT:
            _BSA_TILE_VALID_CACHE.popitem(last=False)
    return tile_valid


def _lower_bsa_block_sizes(
    block_sizes: torch.Tensor,
    skv: int,
    sparse_block_size: int,
    kv_blocks: int,
) -> Optional[torch.Tensor]:
    sizes = block_sizes.reshape(-1, kv_blocks)
    tail = skv - (kv_blocks - 1) * sparse_block_size
    expected = torch.full(
        (kv_blocks,), sparse_block_size, dtype=torch.int32, device=block_sizes.device
    )
    expected[-1] = tail
    if torch.equal(sizes, expected.expand_as(sizes)):
        return None
    bounds = torch.stack((sizes.min(), sizes.max())).tolist()
    if bounds[0] < 0 or bounds[1] > sparse_block_size:
        raise ValueError(
            f"block_sizes values must be in [0, {sparse_block_size}]"
        )
    tiles = math.ceil(skv / _BSA_KV_TILE)
    first_key = torch.arange(
        tiles, dtype=torch.int32, device=block_sizes.device
    ) * _BSA_KV_TILE
    block = torch.div(first_key, sparse_block_size, rounding_mode="floor")
    valid = sizes[:, block.long()] - first_key % sparse_block_size
    valid = torch.minimum(
        valid, (skv - first_key).clamp(max=_BSA_KV_TILE)
    ).clamp(min=0)
    return valid.to(torch.int32).contiguous()


def _bsa_short_tiles_last_enabled(sq: int, skv: int, max_blocks: int) -> bool:
    """Short tiles go last for KV-partitioned walks unless the env overrides."""
    return torch.ops.deepklox.bsa64_short_tiles_last(sq, skv, max_blocks)


_BSA_SHORT_TILES_ROW_CHUNK = 1 << 26


def _short_tiles_last_metadata(
    tile_valid: torch.Tensor,
    indices: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Order KV tiles as [full..., short..., natural last] and remap indices.

    Returns ``(order, inverse, tile_valid, indices)``: ``order[new] = old``
    tile, its int32 inverse, the permuted valid counts, and per-row ascending indices in the new numbering
    (full tiles keep their order, then short tiles keep theirs).
    """
    tiles = tile_valid.shape[1]
    valid = tile_valid[0]
    body_full = valid[: tiles - 1] == _BSA_KV_TILE
    order = torch.cat((
        torch.nonzero(body_full).flatten(),
        torch.nonzero(~body_full).flatten(),
        torch.tensor([tiles - 1], device=valid.device),
    ))
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(tiles, device=order.device)
    inverse = inverse.to(torch.int32)
    full_tiles = int(body_full.sum().item())
    if hasattr(torch.ops.deepklox, "bsa64_short_tiles_remap"):
        remapped = torch.ops.deepklox.bsa64_short_tiles_remap(
            counts, indices, inverse, full_tiles
        )
        return order, inverse, tile_valid[:, order].contiguous(), remapped
    rows, capacity = indices.shape
    remapped = torch.empty_like(indices)
    step = max(1, _BSA_SHORT_TILES_ROW_CHUNK // capacity)
    column = torch.arange(capacity, device=indices.device, dtype=torch.int32)
    for start in range(0, rows, step):
        end = min(start + step, rows)
        new = inverse[indices[start:end].long()]
        live = column < counts[start:end, None]
        short = live & (new >= full_tiles)
        full = live & ~short
        full_rank = torch.cumsum(full, 1, dtype=torch.int32) - 1
        short_rank = torch.cumsum(short, 1, dtype=torch.int32) - 1
        position = torch.where(
            full, full_rank,
            torch.where(short, full_rank[:, -1:] + 1 + short_rank, column),
        )
        remapped[start:end].scatter_(1, position.long(), new)
    return order, inverse, tile_valid[:, order].contiguous(), remapped


def _bsa_fused_tile_dest() -> bool:
    """Whether the built quantizer writes K/V tiles through ``tile_dest``."""
    global _BSA_FUSED_TILE_DEST
    if _BSA_FUSED_TILE_DEST is None:
        op = getattr(torch.ops.deepklox, "bsa64_prepare_sage_qrow_k16", None)
        doc = (getattr(op, "__doc__", "") or "") + str(
            getattr(getattr(op, "default", None), "_schema", "")
        )
        _BSA_FUSED_TILE_DEST = "tile_dest" in doc
    return _BSA_FUSED_TILE_DEST


_BSA_FUSED_TILE_DEST: Optional[bool] = None


def _permute_sage_kv_tiles(
    prepared: _BsaSagePrepared, order: torch.Tensor
) -> _BsaSagePrepared:
    """Gather quantized K/V and K scales into the ``order`` tile layout."""
    heads, tiles = prepared.heads, order.numel()
    tile_bytes = _BSA_KV_TILE * 128

    def gather(tensor):
        tiled = tensor.view(heads, tiles, tile_bytes)
        return tiled.index_select(1, order).view(tensor.shape)

    k_scale = prepared.k_scale.clone()
    per_tile = _BSA_KV_TILE // 16
    body = (tiles - 1) * per_tile
    k_scale[:, :body] = (
        prepared.k_scale[:, :body]
        .view(heads, tiles - 1, per_tile)
        .index_select(1, order[: tiles - 1])
        .reshape(heads, body)
    )
    return prepared._replace(
        k_quant=gather(prepared.k_quant),
        v_quant=gather(prepared.v_quant),
        k_scale=k_scale,
    )


def _validate_cudnn_qkv(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    layout: str,
) -> tuple[int, int, int]:
    if not (
        q.device.type == "xpu"
        and q.device == k.device == v.device
        and q.dtype == k.dtype == v.dtype == torch.bfloat16
        and q.ndim == k.ndim == v.ndim == 4
    ):
        raise ValueError("BSA requires rank-4 BF16 Q/K/V on the same XPU")
    if any(tensor.requires_grad for tensor in (q, k, v)):
        raise ValueError(
            "BSA is forward/inference-only and does not support autograd"
        )
    b, heads, sq, dim = _attention_shape(q, layout)
    bk, kv_heads, skv, dim_k = _attention_shape(k, layout)
    bv, v_heads, skv_v, dim_v = _attention_shape(v, layout)
    if (
        (b, bk, bv) != (1, 1, 1)
        or heads <= 0
        or heads != kv_heads
        or heads != v_heads
        or skv != skv_v
        or (dim, dim_k, dim_v) != (128, 128, 128)
    ):
        raise ValueError(
            "DeepKLOX BSA requires B=1 MHA, matching K/V lengths, and D=128"
        )
    for name, tensor in (("Q", q), ("K", k), ("V", v)):
        _validate_bsa_head_dim_stride(tensor, name)
    return heads, sq, skv


class BSA:
    """cuDNN frontend-compatible forward-only BSA API for Xe3P."""

    @staticmethod
    def block_sparse_attention_forward(
        q_tensor: torch.Tensor,
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor,
        q2k_block_index: torch.Tensor,
        block_sparse_num: Optional[int] = None,
        block_sizes: Optional[torch.Tensor] = None,
        q2k_block_nums: Optional[torch.Tensor] = None,
        *,
        sparse_block_size: Optional[int] = None,
        allow_empty_block_nums: bool = False,
        softmax_scale: Optional[float] = None,
        pack_gqa: Optional[bool] = None,
        layout: str = "bhsd",
        kv_splits: int | str = 1,
        use_clc: Optional[bool] = None,
    ) -> _BSATupleDict:
        if pack_gqa not in (None, False):
            raise NotImplementedError("pack_gqa=True is not supported")
        if kv_splits != 1 or use_clc is not None:
            raise NotImplementedError("kv_splits and use_clc are not supported")
        if softmax_scale is not None:
            raise NotImplementedError("softmax_scale is not supported")
        _require_bsa()
        _require_bsa_family(_HAS_BSA_BF16, "BF16")
        native_layout = _cudnn_bsa_layout(layout)
        heads, _, skv = _validate_cudnn_qkv(
            q_tensor, k_tensor, v_tensor, native_layout
        )
        block = 128 if sparse_block_size is None else sparse_block_size
        if block not in _BF16_ROUTE_BLOCK_SIZES:
            raise ValueError(
                "the Xe3P BF16 BSA path requires sparse_block_size=128"
            )
        if block_sparse_num is None and q2k_block_nums is None:
            block_sparse_num = q2k_block_index.shape[-1]
        indices, counts = _prepare_cudnn_bsa_metadata(
            q_tensor,
            k_tensor,
            q2k_block_index,
            block_sparse_num,
            q2k_block_nums,
            block, native_layout, allow_empty_block_nums,
        )
        tile_valid = _cudnn_block_sizes_tile_valid(
            block_sizes, q_tensor, skv, heads, block
        )
        o_tensor = torch.empty_like(q_tensor)
        torch.ops.deepklox.bsa_bf16_metadata_fwd(
            q_tensor,
            k_tensor,
            v_tensor,
            indices,
            counts,
            o_tensor,
            native_layout == "NHD",
            0,
            block,
            tile_valid,
        )
        return _BSATupleDict(o_tensor=o_tensor, lse_tensor=None)

    @staticmethod
    def block_sparse_attention_fp8_forward(
        q_tensor: torch.Tensor,
        k_tensor: torch.Tensor,
        v_tensor: torch.Tensor,
        q2k_block_index: torch.Tensor,
        block_sparse_num: Optional[int] = None,
        block_sizes: Optional[torch.Tensor] = None,
        q2k_block_nums: Optional[torch.Tensor] = None,
        *,
        sparse_block_size: Optional[int] = None,
        softmax_scale: Optional[float] = None,
        layout: str = "bhsd",
    ) -> _BSATupleDict:
        if softmax_scale is not None:
            raise NotImplementedError("softmax_scale is not supported")
        _require_bsa()
        _require_bsa_family(_HAS_BSA64, "FP8 Q64")
        if not (
            q_tensor.is_contiguous()
            and k_tensor.is_contiguous()
            and v_tensor.is_contiguous()
        ):
            raise ValueError("FP8 BSA requires contiguous Q/K/V")
        native_layout = _cudnn_bsa_layout(layout)
        heads, sq, skv = _validate_cudnn_qkv(
            q_tensor, k_tensor, v_tensor, native_layout
        )
        block = BLOCK_SIZE if sparse_block_size is None else sparse_block_size
        if block not in _FP8_ROUTE_BLOCK_SIZES:
            raise ValueError(
                "the Xe3P FP8 BSA path requires sparse_block_size=64"
            )
        if block_sparse_num is None and q2k_block_nums is None:
            block_sparse_num = q2k_block_index.shape[-1]
        indices, counts = _prepare_cudnn_bsa_metadata(
            q_tensor,
            k_tensor,
            q2k_block_index,
            block_sparse_num,
            q2k_block_nums,
            block,
            native_layout,
            False,
        )
        tile_valid = _cudnn_block_sizes_tile_valid(
            block_sizes, q_tensor, skv, heads, block
        )
        counts_signature = (
            None
            if q2k_block_nums is None
            else (
                q2k_block_nums.data_ptr(),
                q2k_block_nums._version,
                tuple(q2k_block_nums.shape),
            )
        )
        validation_signature = (
            _BSA_METADATA_VALIDATION_TOKEN,
            q2k_block_index.data_ptr(),
            q2k_block_index._version,
            tuple(q2k_block_index.shape),
            block_sparse_num,
            counts_signature,
            skv,
            block,
        )
        validate_metadata = (
            getattr(
                q2k_block_index,
                "_deepklox_bsa_fp8_validation_signature",
                None,
            )
            != validation_signature
        )
        tile_order = None
        if (
            tile_valid is not None
            and block == _BSA_KV_TILE
            and tile_valid.shape[0] == 1
            and tile_valid.shape[1] > 1
            and _bsa_short_tiles_last_enabled(sq, skv, indices.shape[-1])
        ):
            # Short tiles go after the full ones so full-only KV partitions
            # run the default kernel; the remap is cached with the metadata.
            cached = getattr(q2k_block_index, "_deepklox_bsa_fp8_short", None)
            if (
                cached is None
                or cached[0] != validation_signature
                or not torch.equal(cached[1], tile_valid)
            ):
                if validate_metadata:
                    bounds = torch.stack(
                        (indices.amin(), indices.amax())
                    ).tolist()
                    if bounds[0] < 0 or bounds[1] >= tile_valid.shape[1]:
                        raise ValueError(
                            "q2k_block_index values must be in [0, Nkv)"
                        )
                order, inverse, permuted_valid, permuted_indices = (
                    _short_tiles_last_metadata(tile_valid, indices, counts)
                )
                cached = (
                    validation_signature,
                    tile_valid,
                    (order, inverse),
                    permuted_valid,
                    permuted_indices,
                    torch.ops.deepklox.bsa64_encode_runs(counts, permuted_indices),
                )
                q2k_block_index._deepklox_bsa_fp8_short = cached
            _, _, tile_order, tile_valid, indices, runs = cached
        else:
            runs = None
            if (
                getattr(
                    q2k_block_index,
                    "_deepklox_bsa_fp8_runs_signature",
                    None,
                )
                == validation_signature
            ):
                runs = getattr(q2k_block_index, "_deepklox_bsa_fp8_runs", None)
            if runs is None and block <= 128:
                runs = torch.ops.deepklox.bsa64_encode_runs(counts, indices)
        fused_tile_dest = (
            tile_order[1]
            if tile_order is not None and _bsa_fused_tile_dest()
            else None
        )
        prepared = _prepare_sage_qrow_k16(
            q_tensor,
            k_tensor,
            v_tensor,
            counts,
            indices,
            native_layout,
            block,
            fused_tile_dest,
        )
        if tile_order is not None and fused_tile_dest is None:
            prepared = _permute_sage_kv_tiles(prepared, tile_order[0])
        o_tensor = _attention_sage_prepared(
            prepared,
            optimize_runs=True,
            validate_metadata=validate_metadata,
            runs=runs,
            tile_valid=tile_valid,
        )
        if tile_order is None:
            q2k_block_index._deepklox_bsa_fp8_runs = runs
            q2k_block_index._deepklox_bsa_fp8_runs_signature = (
                validation_signature
            )
        if validate_metadata:
            q2k_block_index._deepklox_bsa_fp8_validation_signature = (
                validation_signature
            )
        return _BSATupleDict(o_tensor=o_tensor)
