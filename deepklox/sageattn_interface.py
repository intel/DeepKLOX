# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""
SageAttention: quantized attention for Intel XPU.

A drop-in replacement for ``torch.nn.functional.scaled_dot_product_attention``
with fused quantization for QK^T, delivering higher throughput on Intel GPUs.

Backends (MXFP8 by default, overridable via ``precision``):

- **SageAttention V2 MXFP8** (E4M3 + UE8M0 block scale, native BDPAS) — the
  default on CRI (Xe3P).
- **SageAttention V2 FP8** (per-token-block E4M3 for Q/K, per-channel E4M3 for
  V as in the reference `per_channel_fp8`; native FP8 DPAS on CRI). Optional Q/K/V
  smoothing.
- **SAGEV1** (INT8 QK + MXFP8 PV) — Xe3P/CRI only. Built by default (opt out
  with ``DEEPKLOX_SAGEATTN_V1=0``); selected by ``precision="int8"``/``"v1"`` or the
  ``fmt="int8_mxfp8"`` quant/attend split. ``precision="auto"`` stays on V2
  MXFP8.

Standalone CRI variants (opt-in builds, never selected by ``sageattn``):
**SageAttention V3 Hybrid** (MXFP4 Q/K + MXFP8 P/V, ``sageattn_v3_hybrid``)
and **SageAttention V3 pure-MXFP4** (E2M1 QK + E2M1 PV, ``sageattn_v3``).

Two main entry points:
    - ``sageattn``: batched prefill (4-D tensors, HND or NHD layout).
    - ``sageattn_varlen``: variable-length prefill (flat 3-D tensors + cu_seqlens).

References:
    - V1: https://arxiv.org/abs/2410.02367 (SageAttention, ICLR 2025)
    - V2: https://arxiv.org/abs/2411.10958 (SageAttention2, ICML 2025)
    - MX: https://arxiv.org/abs/2505.11594 (SageAttention3, microscaling FP4)
"""

from typing import NamedTuple, Optional, Tuple
import os
import warnings

import torch


# Tensor layout constants passed to the C++ backend.
LAYOUT_HND = 0  # [B, H, S, D]
LAYOUT_NHD = 1  # [B, S, H, D]

# Precision modes for the C++ V2 backend.
_PRECISION_AUTO = 0   # MXFP8
_PRECISION_FP8 = 1
_PRECISION_MXFP8 = 2

# SageAttention V3 Hybrid pads the sequence up to this granularity before it
# quantizes, and sizes every internal buffer from the *padded* length. Must
# match ``kSequenceAlignment`` in
# ``csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_device.hpp``; the C++ entry
# point enforces the same bound authoritatively, so a drift here changes
# which layer raises, not whether it is caught.
_HYBRID_SEQUENCE_ALIGNMENT = 64

# Longest *padded* sequence the hybrid kernels can address, per head dim.
# Element offsets are 64-bit now, so this is not an element-count limit: what
# remains is the FMHA's head stride (padded S * D), still carried in a 32-bit
# layout stride, giving padded_S <= (2**31 - 1) // D. The CRI block-2D
# descriptor height (2**24 elements) sits just above the D=128 value, so one
# rule covers both. Heads are bounded only by device memory. Keys double as
# the supported head-dim whitelist; must stay in sync with the dispatch in
# csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_fwd.cpp (authoritative there).
_HYBRID_MAX_PADDED_SEQUENCE_BY_D = {128: (2**31 - 1) // 128,
                                    256: (2**31 - 1) // 256}

_PURE_SEQUENCE_ALIGNMENT = 64
_PURE_HEAD_DIM = 128
_PURE_MAX_PADDED_SEQUENCE = (2**31 - 1) // _PURE_HEAD_DIM

_HAS_V1 = hasattr(torch.ops.deepklox, "sageattn")
_HAS_V2 = hasattr(torch.ops.deepklox, "sageattn_v2")
_HAS_V3_HYBRID = hasattr(torch.ops.deepklox, "sageattn_v3_hybrid")
_HAS_V3_PURE = hasattr(torch.ops.deepklox, "sageattn_v3")

_BF16_SCORES_ENV = "DEEPKLOX_SAGE_V3_BF16_SCORES"

_V3_BF16_SCORES_ENV_DEPRECATION = (
    "The DEEPKLOX_SAGE_V3_BF16_SCORES environment variable is deprecated. This "
    "call did not pass bf16_scores=, so it read the variable to keep the old "
    "behaviour; pass bf16_scores=True/False explicitly instead. Every V3 "
    "entry point (sageattn_v3, sageattn_v3_quantize, "
    "sageattn_v3_prequant_accumulate) must be given the same value, because it "
    "also fixes the prepacked V key order."
)

# One notice per process: the variable is read on every call, so warning per
# call would bury the message for exactly the loop that needs to migrate.
_V3_BF16_SCORES_ENV_WARNED = False


def _resolve_bf16_scores(bf16_scores: Optional[bool], stacklevel: int = 3) -> bool:
    """Resolve ``bf16_scores`` for a V3 entry point, honouring the legacy env.

    ``bf16_scores`` is ``Optional`` only so an unset argument can be told apart
    from an explicit ``False``: before this PR the choice was made by
    ``DEEPKLOX_SAGE_V3_BF16_SCORES`` alone, so a caller that relied on the
    variable would silently switch to FP32 scores once the parameter became the
    only input. Reading it on ``None`` keeps those deployments on the kernel
    they were already running, and the deprecation warning names both the new
    argument and the requirement that every entry agree on it.

    An explicit ``True``/``False`` always wins and prints nothing: that caller
    has already migrated.
    """
    global _V3_BF16_SCORES_ENV_WARNED
    if bf16_scores is not None:
        return bool(bf16_scores)
    value = os.environ.get(_BF16_SCORES_ENV)
    if value is None:
        return False
    if not _V3_BF16_SCORES_ENV_WARNED:
        _V3_BF16_SCORES_ENV_WARNED = True
        warnings.warn(_V3_BF16_SCORES_ENV_DEPRECATION, DeprecationWarning,
                      stacklevel=stacklevel)
    return value == "1"


def _is_cri(device: Optional[torch.device] = None) -> bool:
    """Whether ``device`` (default: the current one) is a CRI/Xe3P part.

    ``torch.ops.deepklox.is_xe3p`` is the binding of ``is_xe3p_arch()`` from ``csrc/utils.h`` -
    the one place that resolves the architecture (a runtime device query).
    C++ callers use that helper directly.
    """
    if not hasattr(torch.ops.deepklox, "is_xe3p"):  # build without the binding
        return False
    index = device.index if device is not None else None
    return bool(torch.ops.deepklox.is_xe3p() if index is None else torch.ops.deepklox.is_xe3p(index))


def _normalize_layout(tensor_layout: str) -> str:
    layout = tensor_layout.upper()
    if layout not in ("HND", "NHD"):
        raise ValueError(
            f"tensor_layout must be 'HND' or 'NHD', got {tensor_layout!r}"
        )
    return layout


def _attention_shape(tensor: torch.Tensor, layout: str) -> Tuple[int, int, int, int]:
    if layout == "HND":
        return tensor.shape  # (B, H, S, D)
    else:
        B, S, H, D = tensor.shape
        return (B, H, S, D)


def _validate_strides(tensor: torch.Tensor, name: str, layout: str) -> None:
    """Verify that a batched 4-D tensor has canonical packed strides."""
    if layout == "HND":
        B, H, S, D = tensor.shape
        expected = (H * S * D, S * D, D, 1)
    else:
        B, S, H, D = tensor.shape
        expected = (S * H * D, H * D, D, 1)
    actual = tensor.stride()
    if actual != expected:
        raise ValueError(
            f"{name} strides {actual} do not match canonical {layout} layout {expected}. "
            "Call .contiguous() first."
        )


def _validate_hybrid_strides(tensor: torch.Tensor, name: str) -> None:
    """Verify a hybrid input: aligned, contiguous head_dim.

    The MX quantizer reads four contiguous head_dim elements per 64-bit access,
    so the head_dim stride must be 1 and every row start must land on an
    8-byte boundary: the storage base pointer aligned, and every pitch whose
    dimension is non-trivial a multiple of four BF16 elements. Canonical HND
    ``[B,H,S,D]``, canonical NHD ``[B,S,H,D]`` and a sliced QKV-projection
    view all satisfy this without a caller-side ``.contiguous()``; a view with
    an odd-element base offset or a 4-byte pitch is rejected rather than
    performing unaligned device loads.
    """
    if tensor.stride()[-1] != 1:
        raise ValueError(
            f"{name} must have a contiguous head_dim (stride {tensor.stride()} "
            "with last element 1). Call .contiguous() first."
        )
    if tensor.data_ptr() % 8 != 0:
        raise ValueError(
            f"{name} storage base {tensor.data_ptr():#x} is not 8-byte "
            "aligned; the MX quantizer reads 64-bit row chunks. Slice at a "
            "4-element multiple offset or call .contiguous() first."
        )
    for dim in range(tensor.ndim - 1):
        if tensor.shape[dim] > 1 and (tensor.stride(dim) * 2) % 8 != 0:
            raise ValueError(
                f"{name} pitch along dim {dim} ({tensor.stride(dim)} "
                "elements) is not a multiple of four BF16 elements; every "
                "row start must be 8-byte aligned. Call .contiguous() first."
            )
    # No element-span check: the prep/quantize/crop kernels index element
    # offsets with 64 bits, so a storage span past 2**31 is legal. The width
    # limit that remains is on the padded sequence length -- see
    # _HYBRID_MAX_PADDED_SEQUENCE_BY_D, checked by the caller.


def sageattn_v3_hybrid(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    return_lse: bool = False,
    valid_kv_len: Optional[int] = None,
    hmt: bool = False,
    sparsity: Optional[float] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the CRI SageAttention V3 Hybrid (MXFP4 Q/K + MXFP8 E4M3 P/V).

    ``sparsity`` selects the Sparge block-sparse path: the fraction of
    128-token K route blocks each 512-row query block DROPS, in ``[0, 1)``
    (top-k kept = ``1 - sparsity``). ``None`` or ``0`` runs the dense
    kernel. See :func:`deepklox.sparge_attn` for the full router options.

    This is a standalone variant: it is never selected by :func:`sageattn`. It
    pairs an E2M1 QK^T with an E4M3 block-scaled PV and produces probabilities
    with the all-INT (Schraudolph) exponent path. It accepts BF16 tensors in
    either HND ``[B,H,S,D]``
    or NHD ``[B,S,H,D]`` layout with ``B=1``, ``Hq=Hkv``, ``D`` in {128, 256} and
    positive independent Q and K/V lengths (K and V must match; each length
    is padded internally to a multiple of 64),
    and returns a BF16 tensor in the caller's layout. The kernel is non-causal.

    ``hmt=True`` applies an opt-in Hadamard rotation of Q and K before MXFP4
    quantization (D=128 only; disabled for unsupported head dimensions) and
    does not affect V.

    With ``return_lse=True`` the call also returns the softmax log-sum-exp as
    an FP32 ``[B, H, S]`` tensor (row-major): ``lse[b, h, i] = log2(sum_j
    exp(scale * q_i . k_j))`` with the kernel's scale ``1/sqrt(D)``, i.e.
    ``torch.logsumexp`` of the scaled logits converted to the log2 domain
    (exact to the MXFP4 logit quantization plus a <=0.09 log2-unit
    Schraudolph rounding term) -- which is what ring attention uses to merge
    partial outputs.

    NHD needs no staging: the MX quantizer reads the NHD pitches directly and
    the crop epilogue stores NHD directly, so no transpose pass runs and the
    result matches the HND call exactly. Q/K/V need a contiguous head_dim and
    8-byte-aligned row starts (see :func:`_validate_hybrid_strides`); the
    output is always packed.

    ``valid_kv_len`` is a key-padding mask for a packed sequence whose tail
    is padding: only K/V positions ``< valid_kv_len`` take part in the softmax
    (same as an SDPA boolean mask ``arange(Skv) < valid_kv_len`` on the key
    axis). Every Q row, including rows past ``valid_kv_len``, is still computed
    and returned, and the LSE reflects the mask. Masked K/V rows are never
    read by the quantizer (they are encoded as zeros), so their contents
    cannot affect the MX block scales of valid rows. ``None`` (or ``Skv``) is
    the unmasked path, bit-identical to a call without the argument.

    For ring attention, where the same quantized K/V are attended more than
    once, use :func:`sageattn_v3_hybrid_quantize` with
    :func:`sageattn_v3_hybrid_prequant_accumulate` instead.
    """
    _check_v3_hybrid_available(q.device)
    layout = _normalize_layout(tensor_layout)
    _validate_v3_hybrid_qkv(q, k, v, layout)
    from .sparge_interface import sparge_attn, normalize_sparsity

    drop = normalize_sparsity(sparsity)
    B, Hq, Sq, D = _attention_shape(q, layout)
    _, _, Skv, _ = _attention_shape(k, layout)
    hmt_on = bool(hmt) and (D == 128)
    if drop is not None:
        # 128-token route blocks only; the sparse walk has no key-padding mask,
        # so it is only valid when no K/V padding is requested.
        if valid_kv_len is not None and int(valid_kv_len) != Skv:
            raise ValueError("sageattn_v3_hybrid: sparsity does not support valid_kv_len")
        # smooth_k only shifts every score of a row by one constant, so it
        # cannot change a pure top-k; skip its extra pass over K.
        return sparge_attn(q, k, v, topk=1.0 - drop, smooth_k=False,
                           tensor_layout=layout, backend="sage_v3_hybrid",
                           return_lse=return_lse, hmt=hmt)
    if valid_kv_len is None:
        kv_len = -1
    else:
        kv_len = int(valid_kv_len)
        if not 1 <= kv_len <= Skv:
            raise ValueError(
                f"sageattn_v3_hybrid: valid_kv_len must be in [1, {Skv}], "
                f"got {valid_kv_len}"
            )
        if kv_len == Skv:
            kv_len = -1
    out = torch.empty(tuple(q.shape), dtype=torch.bfloat16, device=q.device)
    if return_lse:
        lse = torch.empty((B, Hq, Sq), dtype=torch.float32, device=q.device)
        torch.ops.deepklox.sageattn_v3_hybrid(q, k, v, out, layout == "NHD", lse, kv_len, hmt_on)
        return out, lse
    torch.ops.deepklox.sageattn_v3_hybrid(q, k, v, out, layout == "NHD",
                          torch.empty(0, dtype=torch.float32, device=q.device),
                          kv_len, hmt_on)
    return out


def _check_v3_hybrid_available(device: torch.device) -> None:
    if not _HAS_V3_HYBRID:
        raise RuntimeError(
            "This extension was built without SageAttention V3 Hybrid. "
            "Rebuild on CRI with DEEPKLOX_ENABLED_KERNELS=sageattn "
            "and DEEPKLOX_SAGEATTN_V3_HYBRID=1."
        )
    if not _is_cri(device):
        raise RuntimeError("sageattn_v3_hybrid is supported on CRI (Xe3P) only")


_PREQUANT_OPERAND_NAMES = (
    "q_quant", "q_scale", "k_quant", "k_scale", "v_quant", "v_scale",
)


def _validate_prequant_operands(
    op: str,
    operands: Tuple[torch.Tensor, ...],
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    out: Optional[torch.Tensor],
    layout: str,
) -> None:
    """Validate the split API's operand contract at the Python boundary.

    The C++ entry re-checks every property here before it launches, and it is
    the single source of truth for the packed byte lengths against
    ``kv_seq_len``. Doing the cheap structural checks in Python means a caller
    is told which argument is wrong, before any dispatcher work runs.
    """
    if not isinstance(acc, torch.Tensor) or acc.device.type != "xpu":
        raise ValueError(f"{op}: acc must be an XPU tensor")
    if not isinstance(acc_lse, torch.Tensor):
        raise ValueError(f"{op}: acc_lse must be a torch.Tensor")
    if acc_lse.device != acc.device:
        raise ValueError(
            f"{op}: acc_lse is on {acc_lse.device}, acc is on {acc.device}; "
            "both must be on the same device"
        )
    if acc.dtype != torch.float32 or acc_lse.dtype != torch.float32:
        raise ValueError(f"{op} needs float32 acc and acc_lse")
    if acc.ndim != 4 or acc.size(0) != 1:
        raise ValueError(
            f"{op}: acc must be [1,H,S,D] (HND) or [1,S,H,D] (NHD), "
            f"got {tuple(acc.shape)}"
        )
    if not acc.is_contiguous():
        raise ValueError(f"{op}: acc must be contiguous")
    heads, sequence = _attention_shape(acc, layout)[1:3]
    if acc_lse.ndim != 3 or tuple(acc_lse.shape) != (1, heads, sequence):
        raise ValueError(
            f"{op}: acc_lse must be [1,{heads},{sequence}] matching acc, "
            f"got {tuple(acc_lse.shape)}"
        )
    if not acc_lse.is_contiguous():
        raise ValueError(f"{op}: acc_lse must be contiguous")

    for name, tensor in zip(_PREQUANT_OPERAND_NAMES, operands):
        if not isinstance(tensor, torch.Tensor):
            raise ValueError(f"{op}: {name} must be a torch.Tensor")
        if tensor.device != acc.device:
            raise ValueError(
                f"{op}: {name} is on {tensor.device}, acc is on {acc.device}; "
                "every operand must be on the same device"
            )
        if tensor.dtype != torch.uint8:
            raise ValueError(
                f"{op}: {name} must be uint8 (the MX payload/scale bytes "
                f"returned by the quantize step), got {tensor.dtype}"
            )
        if tensor.ndim != 1:
            raise ValueError(
                f"{op}: {name} must be a flat 1-D byte buffer, "
                f"got rank {tensor.ndim}"
            )
        if tensor.numel() == 0:
            raise ValueError(f"{op}: {name} is empty")
        if not tensor.is_contiguous():
            raise ValueError(f"{op}: {name} must be contiguous")

    if out is not None:
        if not isinstance(out, torch.Tensor):
            raise ValueError(f"{op}: out must be a torch.Tensor or None")
        if out.device != acc.device:
            raise ValueError(f"{op}: out is on {out.device}, acc is on {acc.device}")
        if out.dtype != torch.bfloat16:
            raise ValueError(f"{op}: out must be bfloat16, got {out.dtype}")
        if tuple(out.shape) != tuple(acc.shape):
            raise ValueError(
                f"{op}: out shape {tuple(out.shape)} must match acc "
                f"{tuple(acc.shape)}"
            )
        if not out.is_contiguous():
            raise ValueError(f"{op}: out must be contiguous")


def _validate_v3_hybrid_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: str
) -> None:
    """The BF16 Q/K/V contract shared by the fused and the quantize-only entry."""
    if q.device.type != "xpu" or k.device.type != "xpu" or v.device.type != "xpu":
        raise ValueError("sageattn_v3_hybrid requires XPU Q/K/V tensors")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("sageattn_v3_hybrid requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sageattn_v3_hybrid requires rank-4 Q/K/V tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("sageattn_v3_hybrid requires Q/K/V on the same XPU device")

    B, Hq, Sq, D = _attention_shape(q, layout)
    Bk, Hkv, Skv, Dk = _attention_shape(k, layout)
    Bv, Hkv_v, Skv_v, Dv = _attention_shape(v, layout)
    if B != 1 or Bk != 1 or Bv != 1:
        raise ValueError("sageattn_v3_hybrid supports B=1 only")
    if Hq <= 0 or Hq != Hkv or Hq != Hkv_v:
        raise ValueError("sageattn_v3_hybrid supports MHA only (Hq == Hkv > 0)")
    if D not in _HYBRID_MAX_PADDED_SEQUENCE_BY_D or Dk != D or Dv != D:
        raise ValueError(
            "sageattn_v3_hybrid supports head_dim in "
            f"{sorted(_HYBRID_MAX_PADDED_SEQUENCE_BY_D)} only"
        )
    if Skv != Skv_v or Dk != Dv:
        raise ValueError("sageattn_v3_hybrid requires K and V to have identical [B,H,S,D] shapes")
    if Sq <= 0 or Skv <= 0:
        raise ValueError("sageattn_v3_hybrid requires positive sequence lengths")

    # Bound the *padded* sequence, not the caller's logical length: the
    # kernels round S up to a 64-row tile before quantizing, so the internal
    # buffers are sized from the rounded value. The cap is head-dim dependent
    # because the FMHA head stride is padded_S * D.
    max_padded = _HYBRID_MAX_PADDED_SEQUENCE_BY_D[D]
    for name, sequence in (("Sq", Sq), ("Skv", Skv)):
        padded = -(-sequence // _HYBRID_SEQUENCE_ALIGNMENT) * _HYBRID_SEQUENCE_ALIGNMENT
        if padded > max_padded:
            raise ValueError(
                f"{name}={sequence} pads to S={padded}, past the longest sequence the "
                f"FMHA head stride can address at D={D} ({max_padded}); "
                f"heads={Hq} does not affect this bound."
            )

    _validate_hybrid_strides(q, "Q")
    _validate_hybrid_strides(k, "K")
    _validate_hybrid_strides(v, "V")


def sageattn_v3_hybrid_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    hmt: bool = False,
) -> tuple[torch.Tensor, ...]:
    """MX-quantize BF16 Q/K/V for :func:`sageattn_v3_hybrid_prequant_accumulate`.

    Same input contract as :func:`sageattn_v3_hybrid`. Returns six flat
    ``uint8`` tensors ``(q_quant, q_scale, k_quant, k_scale, v_quant,
    v_scale)``: MXFP4 E2M1 Q/K payloads, an MXFP8 E4M3 V payload, and their
    UE8M0 block scales, with Sq and Skv independently padded to multiples of 64. They are
    self-contained device bytes, so the K/V four may be sent to another rank
    and attended there against that rank's Q without any requantization.
    ``hmt=True`` rotates Q and K before quantization (D=128 only; disabled for
    unsupported head dimensions). All Q/K shards in a ring must use the same setting.
    """
    _check_v3_hybrid_available(q.device)
    layout = _normalize_layout(tensor_layout)
    _validate_v3_hybrid_qkv(q, k, v, layout)
    _, _, _, D = _attention_shape(q, layout)
    hmt_on = bool(hmt) and (D == 128)
    return tuple(torch.ops.deepklox.sageattn_v3_hybrid_quantize(q, k, v, layout == "NHD", hmt_on))


def sageattn_v3_hybrid_prequant_accumulate(
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    v_quant: torch.Tensor,
    v_scale: torch.Tensor,
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    first: bool,
    tensor_layout: str = "HND",
    out: Optional[torch.Tensor] = None,
    kv_seq_len: Optional[int] = None,
) -> Optional[torch.Tensor]:
    """One ring block of :func:`sageattn_v3_hybrid`, merged in place.

    Q/K/V are operands from :func:`sageattn_v3_hybrid_quantize`, with matching
    head counts; Q and K/V may come from different calls. Pass
    ``kv_seq_len=Skv`` when K/V length differs from Q (defaults to Sq).

    The kernel epilogue folds this block into the running result with the
    online-softmax rescale instead of emitting a BF16 block for the caller to
    merge. ``acc`` is the FP32 running output in the Q layout (``[1,H,S,D]``
    HND / ``[1,S,H,D]`` NHD) and ``acc_lse`` the FP32 ``[1,H,S]`` running
    LSE, **log2 domain** like the LSE of :func:`sageattn_v3_hybrid`. Pass
    ``first=True`` on the first block to overwrite both instead of reading
    them. On the last block pass a BF16 ``out`` shaped like ``acc``: the
    merged result lands there directly and ``acc`` is left stale. ``acc_lse``
    is updated on every block. Returns ``out``.

    All six operands must be flat ``uint8`` buffers, contiguous and on
    ``acc``'s device, as returned by
    :func:`sageattn_v3_hybrid_quantize`; ``acc_lse`` must be
    ``[1,H,Sq]`` float32 and ``out`` BF16 with ``acc``'s shape. The packed
    byte lengths are checked against ``kv_seq_len`` by the kernel entry.
    """
    _check_v3_hybrid_available(acc.device)
    layout = _normalize_layout(tensor_layout)
    _validate_prequant_operands(
        "sageattn_v3_hybrid_prequant_accumulate",
        (q_quant, q_scale, k_quant, k_scale, v_quant, v_scale),
        acc, acc_lse, out, layout,
    )
    if kv_seq_len is not None and (
        isinstance(kv_seq_len, bool) or not isinstance(kv_seq_len, int) or kv_seq_len <= 0
    ):
        raise ValueError("sageattn_v3_hybrid_prequant_accumulate requires a positive integer kv_seq_len")
    torch.ops.deepklox.sageattn_v3_hybrid_prequant_accumulate(
        q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, acc, acc_lse, bool(first),
        layout == "NHD", out if out is not None else torch.empty(0, dtype=torch.bfloat16, device=acc.device),
        -1 if kv_seq_len is None else kv_seq_len)
    return out


# BF16 scores are an explicit `bf16_scores` argument: it selects the BF16-score
# kernel for sageattn_v3, sageattn_v3_quantize and
# sageattn_v3_prequant_accumulate alike (so a quantize call and the accumulate
# calls consuming its operands always agree on the prepacked-V key order).
# Anything else keeps FP32 scores. `None` (the default) means "not passed": it
# falls back to the deprecated DEEPKLOX_SAGE_V3_BF16_SCORES variable so code
# written against the pre-parameter interface keeps the kernel it was running,
# and warns. Pass True/False to opt into the parameter and silence it.


def sageattn_v3(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    return_lse: bool = False,
    hmt: bool = False,
    sparsity: Optional[float] = None,
    bf16_scores: Optional[bool] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run the CRI SageAttention V3 pure-MXFP4 (E2M1 QK + E2M1 PV) kernel.

    ``sparsity`` selects the Sparge block-sparse path: the fraction of
    128-token K route blocks each 256-row query block DROPS, in ``[0, 1)``
    (top-k kept = ``1 - sparsity``). ``None`` or ``0`` runs the dense
    kernel. See :func:`deepklox.sparge_attn` for the full router options.

    This is a standalone variant: it is never selected by :func:`sageattn`.
    QK^T, the online-P probability producer, PV, and
    the softmax denominator all run on the E2M1 XMX path (the denominator is
    the BDPAS sum of the *dequantized* packed probabilities, so softmax
    normalization matches exactly the quantized P the PV atoms multiply; this
    is intentionally not bitwise-equal to :func:`sageattn_v3_hybrid` or to an
    FP32-softmax baseline). It accepts BF16 tensors in either HND
    ``[B,H,S,D]`` or NHD ``[B,S,H,D]`` layout with ``B=1``, ``Hq=Hkv``,
    ``D=128`` and positive Q and K/V sequence lengths. K and V must have the
    same sequence length, which may differ from Q; non-64-aligned lengths are
    padded internally and the final K/V panel is remainder-masked. The BF16
    output follows Q's shape. The kernel is non-causal.

    ``hmt=True`` rotates Q/K via fused Hadamard transform before MXFP4
    quantization (D=128 only; disabled by default).

    The QK accumulation precision is selected by ``bf16_scores``:
    ``True`` accumulates BF16 scores and runs the SIMD32 BF16 probability
    producer on them (faster, ~3 fewer mantissa bits on the scores before the
    row max, exact at any score magnitude); ``False`` keeps the FP32 scores.
    Both kernels are compiled. ``bf16_scores=True`` is supported on the dense
    path only: the block-sparse mainloop has no BF16-score instantiation while
    the V pack order still reacts to the flag, so combining it with
    ``sparsity`` raises instead of returning permuted output.

    ``None`` (the default) means the argument was not passed: the deprecated
    ``DEEPKLOX_SAGE_V3_BF16_SCORES`` environment variable is read instead
    (``"1"`` -> ``True``, anything else -> ``False``, unset -> ``False``) and a
    ``DeprecationWarning`` is emitted. Pass ``True``/``False`` explicitly to
    choose the kernel and silence the warning; an explicit value always wins
    over the variable. Note that the variable is resolved to ``True`` *before*
    the sparsity rejection, so a ``DEEPKLOX_SAGE_V3_BF16_SCORES=1`` deployment
    that adds ``sparsity`` raises exactly like an explicit ``True``.

    With ``return_lse=True`` the call also returns the softmax log-sum-exp as
    an FP32 ``[B, H, S]`` tensor (row-major): ``lse[b, h, i] = log2(sum_j
    exp(scale * q_i . k_j))`` with the kernel's scale ``1/sqrt(D)``, i.e.
    ``torch.logsumexp`` of the scaled logits converted to the log2 domain.
    It is computed from the SAME dequantized-E2M1 probability denominator
    that normalizes the output (plus the exact running max), so its error is
    the P-quantization term (max-code relative error ~6% -> <= ~0.1 log2
    units) and stays consistent with the O the kernel produced -- which is
    what ring attention uses to merge partial outputs.

    For ring attention, where the same quantized K/V are attended more than
    once, use :func:`sageattn_v3_quantize` with
    :func:`sageattn_v3_prequant_accumulate` instead.
    """
    _check_v3_pure_available(q.device)
    layout = _normalize_layout(tensor_layout)
    _validate_v3_pure_qkv(q, k, v, layout)
    # Resolve BEFORE the sparsity branch: the legacy variable can ask for BF16
    # scores, and the block-sparse path must reject that too rather than let an
    # unset argument slip past the guard into a kernel that cannot honour it.
    bf16_scores = _resolve_bf16_scores(bf16_scores)
    from .sparge_interface import sparge_attn, normalize_sparsity

    drop = normalize_sparsity(sparsity)
    if drop is not None:
        # The pure sparse backend has no Q/K rotation, so honouring hmt here
        # would silently run without the requested Hadamard transform.
        if hmt:
            raise ValueError("sageattn_v3: sparsity does not support hmt=True")
        # The block-sparse path does not implement BF16 scores at all: its
        # sparse mainloop has no BF16-score instantiation, so nothing consumes
        # the flag. It is not simply ignored either -- `pure_prep<QT, BF16>`
        # upstream of the mainloop DOES honour it and changes how V is packed
        # (via Types::TiledCopyV), so V gets written in dense-BF16 PV fragment
        # order and then read back in FP32 order. The result is a pure
        # permutation of the right values, not a precision loss: at H2/S256
        # with a full block mask the output correlates 0.375 with a torch SDPA
        # reference, while the same kernel with FP32 scores reaches 0.9668 and
        # matches the dense entry exactly, and sorting the values recovers a
        # 0.99999 match. Accepting the flag would therefore return
        # silently-scrambled output. Refuse it and name the working
        # combinations instead.
        if bf16_scores:
            raise ValueError(
                "sageattn_v3: sparsity does not support bf16_scores=True -- the "
                "block-sparse path does not implement BF16 scores, and the flag "
                "still reorders the prepacked V fragments, so the output would "
                "be permuted. Use bf16_scores=False with sparsity, or drop "
                "sparsity for the dense BF16-score path."
            )
        # smooth_k cannot change a pure top-k; skip its extra pass over K.
        return sparge_attn(q, k, v, topk=1.0 - drop, smooth_k=False,
                           tensor_layout=layout, backend="sage_v3_pure",
                           return_lse=return_lse)
    B, Hq, Sq, D = _attention_shape(q, layout)
    hmt_on = bool(hmt) and (D == 128)
    bf16s = bool(bf16_scores)
    out = torch.empty(tuple(q.shape), dtype=torch.bfloat16, device=q.device)
    if return_lse:
        lse = torch.empty((B, Hq, Sq), dtype=torch.float32, device=q.device)
        torch.ops.deepklox.sageattn_v3(q, k, v, out, layout == "NHD", lse, hmt_on, bf16s)
        return out, lse
    torch.ops.deepklox.sageattn_v3(q, k, v, out, layout == "NHD",
                   torch.empty(0, dtype=torch.float32, device=q.device),
                   hmt_on, bf16s)
    return out


def _check_v3_pure_available(device: torch.device) -> None:
    if not _HAS_V3_PURE:
        raise RuntimeError(
            "This extension was built without SageAttention V3 pure-MXFP4. "
            "Rebuild on CRI with DEEPKLOX_ENABLED_KERNELS=sageattn "
            "and DEEPKLOX_SAGEATTN_V3=1."
        )
    if not _is_cri(device):
        raise RuntimeError("sageattn_v3 is supported on CRI (Xe3P) only")


def _validate_v3_pure_qkv(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: str) -> None:
    """The BF16 Q/K/V contract shared by the pure V3 entries."""
    if q.device.type != "xpu" or k.device.type != "xpu" or v.device.type != "xpu":
        raise ValueError("sageattn_v3 requires XPU Q/K/V tensors")
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        raise ValueError("sageattn_v3 requires BF16 Q/K/V tensors")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sageattn_v3 requires rank-4 Q/K/V tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("sageattn_v3 requires Q/K/V on the same XPU device")

    B, Hq, Sq, D = _attention_shape(q, layout)
    Bk, Hkv, Skv, Dk = _attention_shape(k, layout)
    Bv, Hkv_v, Skv_v, Dv = _attention_shape(v, layout)
    if B != 1 or Bk != 1 or Bv != 1:
        raise ValueError("sageattn_v3 supports B=1 only")
    if Hq <= 0 or Hq != Hkv or Hq != Hkv_v:
        raise ValueError("sageattn_v3 supports MHA only (Hq == Hkv > 0)")
    if D != 128 or Dk != 128 or Dv != 128:
        raise ValueError("sageattn_v3 supports head_dim=128 only")
    if Skv != Skv_v or Dk != Dv:
        raise ValueError("sageattn_v3 requires K and V to have identical [B,H,S,D]")
    if Sq <= 0 or Skv <= 0:
        raise ValueError("sageattn_v3 requires positive sequence lengths")

    max_padded = _PURE_MAX_PADDED_SEQUENCE
    for name, sequence in (("Sq", Sq), ("Skv", Skv)):
        padded_sequence = -(-sequence // _PURE_SEQUENCE_ALIGNMENT) * _PURE_SEQUENCE_ALIGNMENT
        if padded_sequence > max_padded:
            raise ValueError(
                f"{name}={sequence} pads to {padded_sequence}, past the longest "
                f"sequence the pure FMHA head stride can address at D={_PURE_HEAD_DIM} "
                f"({max_padded}); heads={Hq} does not affect this bound."
            )

    _validate_hybrid_strides(q, "Q")
    _validate_hybrid_strides(k, "K")
    _validate_hybrid_strides(v, "V")


def sageattn_v3_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    hmt: bool = False,
    bf16_scores: Optional[bool] = None,
) -> tuple[torch.Tensor, ...]:
    """MX-quantize BF16 Q/K/V for :func:`sageattn_v3_prequant_accumulate`.

    Same input contract as :func:`sageattn_v3`. Returns six flat ``uint8``
    tensors ``(q_quant, q_scale, k_quant, k_scale, v_quant, v_scale)``: MXFP4
    E2M1 Q/K/V payloads (V prepacked in the PV BDPAS fragment order) and
    their UE8M0 block scales, with Q and K/V independently padded to a multiple
    of 64 internally.
    They are self-contained device bytes (the MXFP4 cache), so the K/V four
    may be sent to another rank and attended there against that rank's Q
    without any requantization. ``bf16_scores`` (see :func:`sageattn_v3`) fixes
    the prepacked V key order, so it must not change between this call and the
    :func:`sageattn_v3_prequant_accumulate` calls that consume the result. It
    follows the same rule as :func:`sageattn_v3`: ``None`` reads the deprecated
    ``DEEPKLOX_SAGE_V3_BF16_SCORES`` (with a ``DeprecationWarning``), and
    because that variable is process-wide it keeps the two calls in agreement
    automatically; pass the same explicit value to both if you opt in.

    The byte layout of K, V and their scales depends on ``bf16_scores`` and on
    the K/V length of this call: with BF16 scores and at least 1024 keys
    (``hmt`` or not) they are stored for the transposed-QK kernel (64-key
    panels in the register order of its MMA operands), with BF16 scores and
    512 to 1023 keys for the long-KV kernels, otherwise in the plain
    prepacked order. The six buffers have the same sizes in every layout, so
    producer and consumer must be the same deepklox build, and
    :func:`sageattn_v3_prequant_accumulate` must be given the same
    ``bf16_scores`` and a ``kv_seq_len`` (or Q length) in the same length class
    as the K/V length used here.
    """
    _check_v3_pure_available(q.device)
    layout = _normalize_layout(tensor_layout)
    _validate_v3_pure_qkv(q, k, v, layout)
    bf16_scores = _resolve_bf16_scores(bf16_scores)
    _, _, _, D = _attention_shape(q, layout)
    hmt_on = bool(hmt) and (D == 128)
    return tuple(
        torch.ops.deepklox.sageattn_v3_quantize(q, k, v, layout == "NHD", hmt_on,
                                bool(bf16_scores))
    )


def sageattn_v3_prequant_accumulate(
    q_quant: torch.Tensor,
    q_scale: torch.Tensor,
    k_quant: torch.Tensor,
    k_scale: torch.Tensor,
    v_quant: torch.Tensor,
    v_scale: torch.Tensor,
    acc: torch.Tensor,
    acc_lse: torch.Tensor,
    first: bool,
    tensor_layout: str = "HND",
    out: Optional[torch.Tensor] = None,
    kv_seq_len: Optional[int] = None,
    bf16_scores: Optional[bool] = None,
) -> Optional[torch.Tensor]:
    """One ring block of :func:`sageattn_v3`, merged in place.

    Q/K/V are operands from :func:`sageattn_v3_quantize`; Q and K/V may come
    from different calls. Pass ``kv_seq_len`` when the logical K/V length
    differs from ``acc``'s Q length. The matching packed buffer lengths are
    checked before launch.

    The merge pass folds this block into the running result with the
    online-softmax rescale instead of emitting a BF16 block for the caller to
    merge. ``acc`` is the FP32 running output in the Q layout (``[1,H,S,D]``
    HND / ``[1,S,H,D]`` NHD) and ``acc_lse`` the FP32 ``[1,H,S]`` running
    LSE, **log2 domain** like the LSE of :func:`sageattn_v3`. Pass
    ``first=True`` on the first block to overwrite both instead of reading
    them. On the last block pass a BF16 ``out`` shaped like ``acc``: the
    merged result lands there directly and ``acc`` is left stale. ``acc_lse``
    is updated on every block. Returns ``out``. ``bf16_scores`` must match
    what was passed to :func:`sageattn_v3_quantize` for the V operand (see
    :func:`sageattn_v3`). Leaving it ``None`` reads the deprecated
    ``DEEPKLOX_SAGE_V3_BF16_SCORES`` variable, the same way every other V3
    entry does, so a quantize/accumulate pair that both leave it unset agree.

    All six operands must be flat ``uint8`` buffers, contiguous and on
    ``acc``'s device, as returned by :func:`sageattn_v3_quantize`;
    ``acc_lse`` must be ``[1,H,Sq]`` float32 and ``out`` BF16 with ``acc``'s
    shape. The packed byte lengths are checked against ``kv_seq_len`` by the
    kernel entry. The buffers' byte layout depends on ``bf16_scores`` and the
    K/V length (see :func:`sageattn_v3_quantize`); the sizes do not tell the
    layouts apart, so ``bf16_scores`` and ``kv_seq_len`` must describe the
    K/V the buffers were quantized from.
    """
    _check_v3_pure_available(acc.device)
    layout = _normalize_layout(tensor_layout)
    bf16_scores = _resolve_bf16_scores(bf16_scores)
    _validate_prequant_operands(
        "sageattn_v3_prequant_accumulate",
        (q_quant, q_scale, k_quant, k_scale, v_quant, v_scale),
        acc, acc_lse, out, layout,
    )
    if kv_seq_len is not None and (
        isinstance(kv_seq_len, bool) or not isinstance(kv_seq_len, int) or kv_seq_len <= 0
    ):
        raise ValueError("sageattn_v3_prequant_accumulate requires a positive integer kv_seq_len")
    torch.ops.deepklox.sageattn_v3_prequant_accumulate(
        q_quant, q_scale, k_quant, k_scale, v_quant, v_scale, acc, acc_lse, bool(first),
        layout == "NHD", out if out is not None else torch.empty(0, dtype=torch.bfloat16, device=acc.device),
        -1 if kv_seq_len is None else kv_seq_len, bool(bf16_scores))
    return out


_ROT_SIGNS: dict = {}
_ROT_MASKS: dict = {}


def _rotation_mask(device, seed: int = 42) -> torch.Tensor:
    """Cached rh128 sign mask: 4 int32 words, bit j set = negate D index 32w+j."""
    key = (str(device), seed)
    if key not in _ROT_MASKS:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        signs = torch.randint(0, 2, (128,), generator=gen, device="cpu")
        words = torch.zeros(4, dtype=torch.int32, device="cpu")
        for idx in range(128):
            if int(signs[idx]) == 0:  # randint(0,2)*2-1 gives -1 here
                words[idx // 32] |= 1 << (idx % 32)
        _ROT_MASKS[key] = words.to(device)
    return _ROT_MASKS[key]


def _rotation_signs(device, seed: int = 42) -> torch.Tensor:
    """Cached +/-1 FP32 rh128 signs for one (device, seed)."""
    key = (str(device), seed)
    if key not in _ROT_SIGNS:
        gen = torch.Generator(device="cpu").manual_seed(seed)
        _ROT_SIGNS[key] = (
            torch.randint(0, 2, (128,), generator=gen, device="cpu") * 2 - 1
        ).float().to(device)
    return _ROT_SIGNS[key]


# ---------------------------------------------------------------------------
# Quant / compute split
# ---------------------------------------------------------------------------
# Every backend below is really two steps: turn BF16/FP16 Q/K/V into quantized
# operands, then run one attention launch over them. The per-variant functions
# (sageattn_v3, sageattn_v3_hybrid, ...) keep doing both so existing callers
# are unaffected, and this pair exposes the seam.
#
# ``fmt`` names the quantization format. A format is
# (QK payload, PV payload, QK scale scheme, PV scale scheme), and exactly one
# format maps to each implemented engine -- which is why the attention step
# takes no backend argument: the operands carry the choice.
#
#   fmt                  QK      PV       QK scale      PV scale   engine
#   -------------------  ------  -------  ------------  ---------  ----------
#   mxfp4_mxfp8          E2M1    E4M3     MX group-32   MX group-32  V3 Hybrid
#   mxfp4                E2M1    E2M1     MX group-32   MX group-32  V3 pure
#   mxfp8                E4M3    E4M3     MX group-32   MX group-32  V2 MXFP8
#   fp8_block64_fp8v     E4M3    E4M3     per-64-token  per-channel  V2 FP8
#   int8_mxfp8           INT8    E4M3     per-64-token  MX group-32  V1
#
# An ``mxfp*`` name already states the scale scheme: ``mx`` means MX, i.e. one
# shared UE8M0 exponent per 32-element group along the channel axis. So the name
# is just the payload width (or ``<qk>_<pv>`` when they differ) and never
# repeats the group size; ``mxfp4_mx32`` would be redundant.
#
# Formats whose perf engine still quantizes inside its own entry point raise a
# NotImplementedError that names the working alternative rather than silently
# doing half a split.

# Per-format contract. `quant` / `core` name the C++ entry points that
# implement each half; `None` means "this build cannot split that format yet".
_FMT_TABLE: dict = {
    "mxfp4_mxfp8": {
        "engine": "V3 Hybrid",
        "qk": "e2m1",
        "pv": "e4m3",
        "qk_scale": "mx32",
        "pv_scale": "mx32",
        "alignment": 64,
        "head_dims": (128, 256),
        "quant": "sageattn_v3_hybrid_quantize",
        "core": "sageattn_v3_hybrid_attend",
        "has": "_HAS_V3_HYBRID",
        "flag": "DEEPKLOX_SAGEATTN_V3_HYBRID=1",
    },
    "mxfp4": {
        "engine": "V3 pure-MXFP4",
        "qk": "e2m1",
        "pv": "e2m1",
        "qk_scale": "mx32",
        "pv_scale": "mx32",
        "alignment": 64,
        "head_dims": (128,),
        "quant": "sageattn_v3_quantize",
        "core": "sageattn_v3_attend",
        "has": "_HAS_V3_PURE",
        "flag": "DEEPKLOX_SAGEATTN_V3=1",
    },
    "mxfp8": {
        "engine": "V2 MXFP8",
        "qk": "e4m3",
        "pv": "e4m3",
        "qk_scale": "mx32",
        "pv_scale": "mx32",
        # V2 keeps the caller's logical extent: the MX scale grid rounds up to
        # a 32-element group, but no pad tail is written and the kernel masks
        # the remainder, so the buffers are sized from S itself.
        "alignment": 1,
        "head_dims": (64, 128, 256),
        "quant": "sageattn_mxfp8_quantize",
        "core": "sageattn_v2_mxfp8_attend",
        "has": "_HAS_V2",
        "flag": "DEEPKLOX_SAGEATTN_V2=1",
    },
    "fp8_block64_fp8v": {
        "engine": "V2 FP8",
        "deprecated": True,
        "qk": "e4m3",
        "pv": "e4m3",
        "qk_scale": "block64",
        "pv_scale": "channel",
        "alignment": 1,
        "head_dims": (64, 128, 256),
        "quant": None,
        "core": None,
        "has": "_HAS_V2",
        "flag": "DEEPKLOX_SAGEATTN_V2=1",
    },
    "int8_mxfp8": {
        "engine": "V1 INT8+MXFP8",
        "qk": "int8",
        "pv": "e4m3",
        "qk_scale": "block64",
        "pv_scale": "mx32",
        "alignment": 64,
        "head_dims": (64, 128, 256),
        "quant": "sageattn_v1_quantize",
        "core": "sageattn_v1_attend",
        "has": "_HAS_V1",
        "flag": "DEEPKLOX_SAGEATTN_V1=1 (default 1)",
    },
}


def sageattn_formats() -> tuple:
    """Names accepted by ``fmt=`` in :func:`sageattn_quantize`."""
    return tuple(_FMT_TABLE)


def sageattn_format_info(fmt: str) -> dict:
    """Describe one quantization format (engine, payloads, scale schemes)."""
    try:
        entry = _FMT_TABLE[str(fmt)]
    except KeyError:
        raise ValueError(
            f"unknown fmt={fmt!r}; supported formats are "
            f"{', '.join(_FMT_TABLE)}"
        ) from None
    return dict(entry)


def _check_fmt_splittable(fmt: str) -> dict:
    """Resolve `fmt` to its contract, or explain why it cannot be split."""
    entry = sageattn_format_info(fmt)
    if entry["quant"] is None:
        raise NotImplementedError(
            f"fmt={fmt!r} ({entry['engine']}) still quantizes inside its own "
            "entry point, so it cannot be split into quantize + attend yet. "
            "Use fmt='mxfp4_mxfp8' or fmt='mxfp4', or call the "
            f"combined entry (sageattn(..., precision=...) / bsa_attention)."
        )
    return entry


class sageattn_quantized(NamedTuple):
    """One quantized Q/K/V operand set, ready for :func:`sageattn_attention`.

    The six payload/scale buffers are the same flat uint8 tensors the C++
    quantizers already return, in the same order, so a set can be cached, sent
    to another rank, or produced by a matching-variant quantize call there.
    ``fmt`` and ``layout`` are the metadata those six tensors cannot carry.
    """

    q_data: torch.Tensor
    q_scale: torch.Tensor
    k_data: torch.Tensor
    k_scale: torch.Tensor
    v_data: torch.Tensor
    v_scale: torch.Tensor
    fmt: str
    layout: str
    batch: int
    heads: int
    seq_q: int
    seq_kv: int
    head_dim: int
    padded_seq_q: int
    padded_seq_kv: int
    heads_kv: int = 0   # 0 = same as `heads` (MHA); V2 may be GQA
    smooth_v: bool = False  # V2 only: the epilogue adds v_mean back
    # V2 MXFP8 smooths V by subtracting its per-channel sequence mean before
    # quantizing, then the epilogue adds it back. The quantizer produces that
    # mean, so it travels with the operands instead of being recomputed.
    v_mean: Optional[torch.Tensor] = None
    dtype: Optional[torch.dtype] = None  # output dtype; V2 mirrors the input
    bf16_scores: bool = False  # MXFP8 split: BF16 QK scores (opt-in)

    def buffers(self) -> tuple:
        """The tensors to hand back to C++, in that format's wire order.

        Every format returns the same six, so a caller can iterate them
        without knowing which engine produced them.
        """
        return (self.q_data, self.q_scale, self.k_data, self.k_scale,
                self.v_data, self.v_scale)

    def __repr__(self) -> str:  # keep the six tensors out of the repr
        return (
            f"sageattn_quantized(fmt={self.fmt!r}, layout={self.layout!r}, "
            f"B={self.batch}, H={self.heads}, Sq={self.seq_q}->{self.padded_seq_q}, "
            f"Skv={self.seq_kv}->{self.padded_seq_kv}, D={self.head_dim})"
        )


def _v2_rotation_tensors(device, head_dim: int, qk_rotation, seed: int):
    """Resolve ``qk_rotation`` to the (signs, mask) tensors the V2 kernels take.

    Mirrors the fused entry: "auto" enables rh128 only for MXFP8 on CRI with
    head_dim 128, "rh128" forces it, and anything falsy disables it. Returning
    empty tensors is the disabled signal, exactly as the fused path does.
    """
    if qk_rotation in (None, False, "none"):
        on = False
    elif qk_rotation == "auto":
        on = _is_cri(device) and head_dim == 128
    elif qk_rotation == "rh128":
        if head_dim != 128:
            raise ValueError(
                f"qk_rotation='rh128' requires head_dim=128, got {head_dim}"
            )
        on = True
    else:
        raise ValueError(
            f"unsupported qk_rotation={qk_rotation!r}; use 'auto', 'rh128', or None"
        )
    if not on:
        return (torch.empty(0, dtype=torch.float32, device=device),
                torch.empty(0, dtype=torch.int32, device=device))
    return _rotation_signs(device, seed), _rotation_mask(device, seed)


def _validate_v2_qkv(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layout: str
) -> None:
    """The Q/K/V contract shared by the fused V2 entry and the MXFP8 split.

    The V2 family is looser than the V3 one: it serves fp16 as well as bf16,
    allows GQA (Hq a multiple of Hkv), any batch, and head_dim 64/128/256. Only
    the stride rule is shared, because its MX quantizers read the caller's
    pitches the same way.
    """
    if q.device.type != "xpu" or k.device.type != "xpu" or v.device.type != "xpu":
        raise ValueError("sageattn_v2 requires XPU Q/K/V tensors")
    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Q must be float16 or bfloat16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("sageattn_v2 requires Q/K/V of the same dtype")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sageattn_v2 requires rank-4 Q/K/V tensors")
    if not (q.device == k.device == v.device):
        raise ValueError("sageattn_v2 requires Q/K/V on the same XPU device")

    B, Hq, Sq, D = _attention_shape(q, layout)
    Bk, Hkv, Skv, Dk = _attention_shape(k, layout)
    Bv, Hkv_v, Skv_v, Dv = _attention_shape(v, layout)
    if B != Bk or B != Bv:
        raise ValueError("sageattn_v2 requires matching batch sizes")
    if Hq <= 0 or Hkv <= 0 or Hq % Hkv != 0:
        raise ValueError(
            f"num_heads_q ({Hq}) must be a positive multiple of num_heads_kv ({Hkv})"
        )
    if Hkv != Hkv_v:
        raise ValueError("sageattn_v2 requires matching K/V head counts")
    if D not in (64, 128, 256) or Dk != D or Dv != D:
        raise ValueError("sageattn_v2 supports head_dim 64, 128, 256 only")
    if D % 32 != 0:
        raise ValueError("MXFP8 requires head_dim to be a multiple of 32")
    if Skv != Skv_v:
        raise ValueError("sageattn_v2 requires matching K/V sequence lengths")
    if Sq <= 0 or Skv <= 0:
        raise ValueError("sageattn_v2 requires positive sequence lengths")

    _validate_hybrid_strides(q, "Q")
    _validate_hybrid_strides(k, "K")
    _validate_hybrid_strides(v, "V")


def sageattn_quantize(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fmt: str = "mxfp4_mxfp8",
    tensor_layout: str = "HND",
    hmt: bool = False,
    smooth_v: Optional[bool] = None,
    qk_rotation: Optional[str] = "auto",
    rotation_seed: int = 42,
    smooth_k: Optional[bool] = None,
    bf16_scores: bool = False,
) -> sageattn_quantized:
    """Quantize BF16 Q/K/V without running attention.

    The first half of the split: this produces the operands that
    :func:`sageattn_attention` consumes. Reusing one set is the point -- an
    MX operand set is ~4x smaller than BF16, so a caller can cache K/V across
    query blocks, ring hops or ranks and pay for the quantization once.

    Args:
        q, k, v: BF16 XPU tensors, same layout. Q and K/V may have different
            sequence lengths; K and V must match.
        fmt: quantization format; see :func:`sageattn_formats`. The MX formats
            are splittable today.
        tensor_layout: ``"HND"`` or ``"NHD"``.
        hmt: rotate Q/K through a fused Hadamard transform before quantizing
            (where the engine supports it). Every shard of a ring must use the
            same setting.
        bf16_scores: MXFP8 only. Opt in to BF16 QK scores (default False,
            FP32 scores). The quantize and attend calls must use the same value.

    Returns:
        A :class:`sageattn_quantized` holding the six quantized buffers plus the
        metadata needed to attend them.
    """
    entry = _check_fmt_splittable(fmt)
    if bf16_scores and fmt != "mxfp8":
        raise ValueError("bf16_scores is only supported by the mxfp8 split format")
    layout = _normalize_layout(tensor_layout)

    has_flag = globals()[entry["has"]]
    if not has_flag:
        raise RuntimeError(
            f"fmt={fmt!r} ({entry['engine']}) was not built. Rebuild with "
            f"DEEPKLOX_ENABLED_KERNELS=sageattn and {entry['flag']}."
        )
    if not _is_cri(q.device):
        raise RuntimeError(
            f"fmt={fmt!r} ({entry['engine']}) is supported on CRI (Xe3P) only"
        )

    # Reuse the per-variant contract checks so the split and the combined entry
    # accept exactly the same inputs. V3's two formats share one BF16 contract;
    # V2 MXFP8 takes the same tensors but also accepts GQA, fp16 and D=64, which
    # _validate_v2_qkv covers.
    if fmt in ("mxfp4_mxfp8", "mxfp4"):
        if fmt == "mxfp4_mxfp8":
            _validate_v3_hybrid_qkv(q, k, v, layout)
        else:
            _validate_v3_pure_qkv(q, k, v, layout)
    else:
        _validate_v2_qkv(q, k, v, layout)

    B, Hq, Sq, D = _attention_shape(q, layout)
    _, Hkv, Skv, _ = _attention_shape(k, layout)
    if bf16_scores and D != 128:
        raise ValueError(f"bf16_scores requires head_dim=128, got {D}")
    alignment = entry["alignment"]
    padded_sq = -(-Sq // alignment) * alignment
    padded_skv = -(-Skv // alignment) * alignment

    quant_fn = getattr(torch.ops.deepklox, entry["quant"])
    if fmt == "int8_mxfp8":
        # V1 reads Q/K/V in place: the quantizers follow the caller's pitches, so
        # NHD needs no staging copy. The operands they produce are packed HND
        # either way, which is what the metadata below records.
        smooth_k_on = True if smooth_k is None else bool(smooth_k)
        q_data, q_scale, k_data, k_scale, v_data, v_scale = quant_fn(
            q, k, v, smooth_k_on, layout == "NHD",
        )
        # Q is padded to one kernel Q tile, not just to the 64-token scale
        # block; K/V are 64-token aligned.
        v1_tile_q = 512 if D == 128 else 256 if D == 256 else 128
        return sageattn_quantized(
            q_data, q_scale, k_data, k_scale, v_data, v_scale,
            fmt=fmt, layout="HND", batch=B, heads=Hq, seq_q=Sq, seq_kv=Skv,
            head_dim=D,
            padded_seq_q=-(-Sq // v1_tile_q) * v1_tile_q,
            padded_seq_kv=-(-Skv // 64) * 64,
            heads_kv=Hkv,
            dtype=q.dtype,
        )

    if fmt == "mxfp8":
        # MXFP8 quantizes ONE operand per call, so Q, K and V are three
        # independent launches over independent buffers. That is the point of
        # the split: the three operands need not be quantized together, or on
        # the same rank, or at the same time.
        #
        # Q/K may be rotated; the fused V2 MXFP8 path fuses rotation into the
        # same launch, so the split honors the same default ("auto" -> rh128 on
        # CRI with head_dim 128). V is never rotated.
        rot_signs, rot_mask = _v2_rotation_tensors(q.device, D, qk_rotation,
                                                   rotation_seed)
        rotate = rot_signs.numel() > 0
        # The fused MXFP8 path smooths V by default (it is the V2 MXFP8
        # numerics default); the split must resolve the same way or the two
        # produce different O.
        smooth_v_on = True if smooth_v is None else bool(smooth_v)

        # rot_mask is NOT optional when rotating: it is what selects the
        # token-major NHD fast kernels. Passing signs without the mask silently
        # drops NHD Q/K to the head-major kernel.
        nhd = layout == "NHD"
        # kind 3 quantizes Q and K in ONE launch (the dispatcher already had a
        # multi-job array). Each job carries its own heads and sequence length,
        # so GQA and unequal Sq/Skv are handled without a second launch.
        q_data, q_scale, k_data, k_scale = quant_fn(
            q, 3, nhd, B, Hq, Sq, D, rotate, rot_signs, rot_mask,
            smooth_v_on, 1, partner=k, partner_heads=Hkv,
            partner_seq_len=Skv,
        )
        # Only V produces the mean, and it must be quantized with that mean
        # already subtracted, so V's call is self-contained.
        # interleave_keys=bf16_scores: the BF16-score PV path consumes the
        # interleaved V order (step 6); the FP32-score path uses the plain
        # order. The shared MXFP8 entry defaults to plain so the Hybrid engine
        # can reuse it byte-for-byte.
        v_data, v_scale, v_mean = quant_fn(
            v, 2, nhd, B, Hkv, Skv, D, False,
            rot_signs, rot_mask, smooth_v_on, 1,
            interleave_keys=bool(bf16_scores),
        )
        return sageattn_quantized(
            q_data, q_scale, k_data, k_scale, v_data, v_scale,
            fmt=fmt, layout=layout, batch=B, heads=Hq, seq_q=Sq, seq_kv=Skv,
            head_dim=D,
            padded_seq_q=padded_sq, padded_seq_kv=padded_skv, heads_kv=Hkv,
            smooth_v=smooth_v_on,
            v_mean=v_mean,
            dtype=q.dtype,
            bf16_scores=bool(bf16_scores),
        )

    if fmt in ("mxfp4_mxfp8", "mxfp4"):
        # Both MXFP4 formats quantize Q/K with the same kernel (pure and Hybrid
        # produce bit-identical Q/K bytes), so one per-tensor pair entry serves
        # them. Q and K stay in ONE launch -- splitting them measured 3.8%
        # slower overall.
        #
        # V differs by engine and is deliberately NOT shared: pure stores V as
        # prepacked E2M1 in the PV BDPAS fragment order, Hybrid as MXFP8 E4M3.
        #
        # Q/K comes from the SHARED quantizer, and it is selected by FORMAT, not
        # by probing which engine this build contains: every MX engine consumes
        # byte-identical MXFP4 Q/K, so `torch.ops.deepklox.sageattn_mx_qk_quantize` is registered
        # whenever any of them is compiled.
        nhd = layout == "NHD"
        # hmt exists only for D=128; the quantizer gates on the head_dim itself,
        # so it is passed through as-is.
        hmt_on = bool(hmt) and D == 128
        q_data, q_scale, k_data, k_scale = torch.ops.deepklox.sageattn_mx_qk_quantize(
            q, k, nhd, B, Hq, Sq, Skv, D, hmt_on,
        )
        if fmt == "mxfp4":
            # Pure V: prepacked E2M1 in the PV BDPAS fragment order, with
            # interleaved keys -- part of the order, not an option.
            v_data, v_scale = torch.ops.deepklox.sageattn_mxfp4_quantize(
                v, 2, nhd, B, Hkv, Skv, D, 0, interleave_keys=True,
            )
            dtype = torch.bfloat16
        else:
            # Hybrid V: plain unsmoothed MXFP8 E4M3 -- the shared V entry, which
            # is byte-identical to what `sageattn_mxfp8_quantize(kind=2)` emits
            # at pad_to=64 with smooth_v off. pad_to=64 is required because this
            # engine's block-2D V loads address 64-aligned rows, so a Skv that
            # is not a multiple of 64 needs the padded, fully written buffer.
            #
            # Using the shared entry (rather than V2's) is what makes the split
            # work in a `--sageattn-only=v3-hybrid` build: V2 need not be
            # compiled for the Hybrid format to be usable.
            v_data, v_scale = torch.ops.deepklox.sageattn_mx_v_quantize(
                v, nhd, B, Hkv, Skv, D, 64,
            )
            dtype = torch.bfloat16
        return sageattn_quantized(
            q_data, q_scale, k_data, k_scale, v_data, v_scale,
            fmt=fmt, layout=layout, batch=B, heads=Hq, seq_q=Sq, seq_kv=Skv,
            head_dim=D,
            padded_seq_q=padded_sq, padded_seq_kv=padded_skv, heads_kv=Hkv,
            dtype=dtype,
        )

    flat = tuple(quant_fn(q, k, v, layout == "NHD", bool(hmt) and D == 128))
    if len(flat) != 6:
        raise RuntimeError(
            f"{entry['quant']} returned {len(flat)} buffers, expected 6"
        )
    return sageattn_quantized(
        *flat,
        fmt=fmt,
        layout=layout,
        batch=B,
        heads=Hq,
        seq_q=Sq,
        seq_kv=Skv,
        head_dim=D,
        padded_seq_q=padded_sq,
        padded_seq_kv=padded_skv,
        heads_kv=Hkv,
        dtype=torch.bfloat16,   # the V3 engines always emit BF16
    )


def sageattn_attention(
    operands: sageattn_quantized,
    tensor_layout: Optional[str] = None,
    return_lse: bool = False,
    out: Optional[torch.Tensor] = None,
    smooth_v: Optional[bool] = None,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Run attention over an already-quantized operand set.

    The second half of the split. This never sees BF16 Q/K/V and never runs a
    quantizer, so it costs one kernel launch regardless of how expensive
    quantization was.

    Args:
        operands: a :class:`sageattn_quantized` from :func:`sageattn_quantize`.
        tensor_layout: layout of the *output*; defaults to the operands' own.
            The quantized payload layout and the output layout are separate
            concerns, so this may differ.
        return_lse: also return the FP32 ``[B, Hq, Sq]`` log2-domain LSE.
        out: optional preallocated BF16 output in `tensor_layout`.

    Returns:
        The BF16 output, or ``(out, lse)`` when ``return_lse`` is True.
    """
    if not isinstance(operands, sageattn_quantized):
        raise TypeError(
            "sageattn_attention expects the sageattn_quantized returned by "
            f"sageattn_quantize, got {type(operands).__name__}"
        )
    entry = _check_fmt_splittable(operands.fmt)

    layout = (
        operands.layout if tensor_layout is None
        else _normalize_layout(tensor_layout)
    )
    device = operands.q_data.device
    B, H, Sq, D = (operands.batch, operands.heads, operands.seq_q,
                   operands.head_dim)

    # The attend entry runs the same FMHA and epilogue the combined
    # ``sageattn_v3``/``sageattn_v3_hybrid`` call runs: for NHD it writes BF16
    # straight out of the 16-bit epilogue, for HND it stages FP32 and crops.
    # Routing this through ``*_prequant_accumulate`` instead would add a
    # MergeOutputKernel pass that a single block does not need, which measured
    # 1.4 ms at Sq=29696 and 3.6 ms at Sq=76800.
    shape = (B, Sq, H, D) if layout == "NHD" else (B, H, Sq, D)
    if out is None:
        out = torch.empty(shape,
                          dtype=operands.dtype or torch.bfloat16,
                          device=device)
    elif tuple(out.shape) != shape:
        raise ValueError(
            f"out shape {tuple(out.shape)} does not match the {layout} output "
            f"layout {shape} for these operands"
        )

    lse = torch.empty((B, H, Sq), dtype=torch.float32, device=device) \
        if return_lse else torch.empty(0, dtype=torch.float32, device=device)

    core_fn = getattr(torch.ops.deepklox, entry["core"])
    if operands.fmt == "int8_mxfp8":
        if return_lse:
            raise ValueError(
                "return_lse is not supported by SageAttention V1; use the V2 "
                "or V3 formats for LSE output"
            )
        # V1 writes the attention output through an explicit store pitch, so an
        # NHD caller gets its NHD buffer filled directly -- no transpose pass.
        hnd_shape = (B, H, Sq, D)
        nhd_shape = (B, Sq, H, D)
        want_shape = hnd_shape if layout == "HND" else nhd_shape
        if out is not None and tuple(out.shape) == want_shape:
            out_buf = out
        else:
            out_buf = torch.empty(want_shape, dtype=operands.dtype, device=device)
        core_fn(
            *operands.buffers(),
            out_buf,
            LAYOUT_HND if layout == "HND" else LAYOUT_NHD,
            False,                      # is_causal: the split is non-causal
            1.0 / (operands.head_dim ** 0.5),
            operands.seq_q,
            operands.seq_kv,
            lse,
        )
        if out is not None and out_buf is not out:
            out.copy_(out_buf)
            out_buf = out
        return out_buf

    if operands.fmt == "mxfp8":
        # V2 needs the KV head count and length explicitly: its operands are
        # opaque bytes, and `out` only carries Q's shape.
        core_fn(
            *operands.buffers(),
            operands.v_mean,
            out,
            LAYOUT_NHD if layout == "NHD" else LAYOUT_HND,
            operands.heads_kv,
            operands.seq_kv,
            False,                      # is_causal: the split is non-causal
            1.0 / (operands.head_dim ** 0.5),
            # Fall back to what the quantize step recorded, so a caller that
            # only passes the operands still gets a matching epilogue.
            operands.smooth_v if smooth_v is None else bool(smooth_v),
            operands.bf16_scores,
            lse,
        )
        return (out, lse) if return_lse else out

    core_fn(
        *operands.buffers(),
        out,
        layout == "NHD",
        lse,
        operands.seq_kv,
    )

    if return_lse:
        return out, lse
    return out


def sageattn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: Optional[bool] = None,
    precision: str = "auto",
    return_lse: bool = False,
    smooth_v: Optional[bool] = None,
    qk_rotation: Optional[str] = "auto",
    rotation_seed: int = 42,
    bf16_scores: bool = False,
) -> torch.Tensor:
    """SageAttention with automatic backend selection.

    On CRI (Xe3P) this defaults to SageAttention V2 **MXFP8** (native block
    scaled). V2 FP8 is selected via ``precision="fp8"``. SageAttention V1
    (INT8 QK + MXFP8 PV) is opt-in via ``precision="int8"``/``"v1"`` and needs
    ``DEEPKLOX_SAGEATTN_V1=1``, which is the build default.

    Args:
        q: Query tensor. HND ``[B, Hq, Sq, D]`` or NHD ``[B, Sq, Hq, D]``.
        k: Key tensor (same layout).
        v: Value tensor (same shape as ``k``).
        tensor_layout: ``"HND"`` or ``"NHD"``. The V2 backends (MXFP8/FP8)
            consume NHD in place - the quantizers read the caller's pitches and
            the epilogue writes NHD directly, so no layout copies are made.
            V1 stages through packed HND.
        is_causal: Apply causal mask.
        sm_scale: Softmax scale. Defaults to ``1 / sqrt(D)``.
        smooth_k: K mean smoothing for V1. V2 no longer supports Q/K
            smoothing; use ``qk_rotation`` instead. ``None`` resolves to False
            for V2 and True for V1.
        smooth_v: Subtract the V sequence mean before quantization and add it
            back to the attention output (V2 backends only). Defaults to True
            for V2 MXFP8 and False for the FP8 path.
        qk_rotation: Q/K rotation mode. ``"auto"`` (default) enables
            ``"rh128"`` (randomized normalized Hadamard-128, V untouched)
            for V2 MXFP8 on CRI with head_dim 128 and silently disables it
            everywhere else. ``"rh128"`` forces it and raises when
            unsupported; ``None``/``"none"``/``False`` disables it. For V2
            MXFP8 the transform is fused into the Q/K quantizer.
        rotation_seed: Sign seed for ``qk_rotation``.
        precision: ``"auto"`` (default: MXFP8 on CRI, FP8 elsewhere),
            ``"fp8"``, ``"mxfp8"`` (CRI only), or ``"int8"``/``"v1"`` to force
            SageAttention V1 (built by default; needs
            ``DEEPKLOX_SAGEATTN_V1`` not set to 0).
        return_lse: If True, also return the softmax log-sum-exp (LSE) as a
            ``[B, Hq, Sq]`` float32 tensor, i.e. returns ``(out, lse)``. V1 does
            not implement LSE and raises; use V2/V3.
        bf16_scores: V2 MXFP8 only. Opt in to BF16 QK scores (default False,
            FP32 scores). Requires ``head_dim=128`` and non-causal attention.
            The BF16 path is faster but can produce NaN when QK logits are
            large; keep it off for outlier-heavy inputs.

    Returns:
        Output tensor with same layout/dtype as input. If ``return_lse`` is
        True, returns a tuple ``(out, lse)`` where ``lse`` is ``[B, Hq, Sq]``
        float32.
    """
    if q.device.type != "xpu":
        raise NotImplementedError("sageattn is only supported on XPU")

    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Q must be float16 or bfloat16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have the same dtype")

    layout = _normalize_layout(tensor_layout)
    B, Hq, Sq, D = _attention_shape(q, layout)
    Bk, Hkv, Skv, Dk = _attention_shape(k, layout)
    Bv, Hkv2, Skv2, Dv = _attention_shape(v, layout)

    if not (B == Bk == Bv):
        raise ValueError("Batch size mismatch")
    if not (Hkv == Hkv2 and Skv == Skv2 and Dk == Dv):
        raise ValueError("K/V shape mismatch")
    if Dk != D:
        raise ValueError(f"Head dim mismatch: Q has {D}, K/V have {Dk}")
    if D not in (64, 128, 256):
        raise ValueError(
            f"Unsupported head_dim={D}; SageAttention supports 64, 128, 256"
        )
    if Hq % Hkv != 0:
        raise ValueError(f"num_heads_q ({Hq}) must be divisible by num_heads_kv ({Hkv})")

    _validate_strides(q, "Q", layout)
    _validate_strides(k, "K", layout)
    _validate_strides(v, "V", layout)

    softmax_scale = sm_scale if sm_scale is not None else 1.0 / (D ** 0.5)

    prec = precision.lower()
    if not _is_cri(q.device):
        raise RuntimeError("sageattn is supported on CRI (Xe3P) only")
    force_v1 = prec in ("int8", "v1", "sagev1")

    # V1 is opt-in: when this build has V2, everything V1 used to serve routes
    # to V2 unless the caller asks for V1 explicitly.
    if not _HAS_V2 and not force_v1 and (prec in ("fp8", "mxfp8") or prec == "auto"):
        raise RuntimeError(
            "This extension was built without the V2 SageAttention backend "
            "(DEEPKLOX_SAGEATTN_V2=0). Rebuild with it enabled, or force "
            "precision='v1'/'int8' to use SageAttention V1."
        )

    # Backend selection: this entry is CRI-only (checked above), so V2 is always
    # the backend when it is built -- "auto"/"mxfp8" -> MXFP8, "fp8" -> FP8.
    use_v2 = _HAS_V2 and not force_v1

    # V2 (MXFP8 and FP8) consumes NHD natively: the quantizers read the caller's
    # pitches and the epilogue writes O in place, so no layout copy is needed.
    # V1 still stages its Q/K quantizers through packed HND.
    # V1 and the V2 backends both consume NHD in place: V1's quantizers follow
    # the caller's pitches and its epilogue stores through an NHD output pitch,
    # so no staging copy is needed in either direction. Only the varlen path,
    # which is HND-only, still stages.
    native_nhd = layout == "NHD"
    layout_code = LAYOUT_NHD if native_nhd else LAYOUT_HND

    O = torch.empty(
        (B, Sq, Hq, D) if native_nhd else (B, Hq, Sq, D),
        dtype=v.dtype,
        device=q.device,
    )
    lse = torch.empty((B, Hq, Sq), dtype=torch.float32, device=q.device) if return_lse else None

    # rh128 + smooth-V are the default numerics for V2 MXFP8 only; V2 FP8 and
    # V1 keep their own defaults.
    is_v2_mxfp8 = use_v2 and prec in ("auto", "mxfp8")
    if use_v2:
        smooth_k_on = False if smooth_k is None else smooth_k
        if smooth_k_on:
            raise ValueError(
                "smooth_k is no longer supported by SageAttention V2; "
                "use qk_rotation='rh128' for outlier suppression"
            )
        smooth_v_on = is_v2_mxfp8 if smooth_v is None else bool(smooth_v)
    else:
        smooth_k_on = True if smooth_k is None else smooth_k
        if smooth_v is not None and smooth_v != smooth_k_on:
            raise ValueError("independent smooth_v requires the SageAttention V2 backend")
        smooth_v_on = smooth_k_on

    rotation_supported = is_v2_mxfp8 and D == 128
    if qk_rotation in (None, False, "none"):
        rotation_on = False
    elif qk_rotation == "auto":
        rotation_on = rotation_supported
    elif qk_rotation == "rh128":
        if not use_v2:
            raise ValueError("qk_rotation requires the V2 (FP8/MXFP8) backend")
        if D != 128:
            raise ValueError(f"qk_rotation='rh128' requires head_dim=128, got {D}")
        if prec == "fp8":
            raise ValueError("qk_rotation='rh128' is currently fused for precision='mxfp8' only")
        rotation_on = True
    else:
        raise ValueError(
            f"unsupported qk_rotation={qk_rotation!r}; use 'auto', 'rh128', or None"
        )
    rotation_signs = (
        _rotation_signs(q.device, rotation_seed)
        if rotation_on
        else torch.empty(0, dtype=torch.float32, device=q.device)
    )
    rotation_mask = (
        _rotation_mask(q.device, rotation_seed)
        if rotation_on
        else torch.empty(0, dtype=torch.int32, device=q.device)
    )

    if bf16_scores:
        if not is_v2_mxfp8:
            raise ValueError("bf16_scores is only supported by SageAttention V2 MXFP8")
        if is_causal:
            raise ValueError("bf16_scores is not supported for causal attention")
        if D != 128:
            raise ValueError(f"bf16_scores requires head_dim=128, got {D}")

    if use_v2:
        if prec in ("auto", "mxfp8"):
            precision_code = _PRECISION_AUTO
        elif prec == "fp8":
            precision_code = _PRECISION_FP8
        else:
            raise ValueError(f"Unknown precision={precision!r}")

        torch.ops.deepklox.sageattn_v2(
            q, k, v, O,
            layout_code,
            is_causal,
            softmax_scale,
            smooth_v_on,
            precision_code,
            lse if lse is not None else torch.empty(0, dtype=torch.float32, device=q.device),
            rotation_signs,
            rotation_mask,
            bool(bf16_scores),
        )
    else:
        if not _HAS_V1:
            raise RuntimeError(
                "This extension was built without the SageAttention V1 backend "
                "(DEEPKLOX_SAGEATTN_V1=0). Rebuild with it set to 1, or use "
                "precision='fp8'/'mxfp8' (V2) or a V3 variant."
            )
        if return_lse:
            raise ValueError(
                "return_lse is not supported by SageAttention V1; use the V2 "
                "or V3 backends for LSE output"
            )
        torch.ops.deepklox.sageattn(
            q, k, v, O,
            layout_code,
            is_causal,
            softmax_scale,
            smooth_k_on,
            torch.empty(0, dtype=torch.float32, device=q.device),
        )

    if return_lse:
        return O, lse
    return O


def sageattn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
) -> torch.Tensor:
    """SageAttention with variable-length sequences (SAGEV1 backend).

    The varlen path runs SageAttention V1 and needs ``DEEPKLOX_SAGEATTN_V1=1``.

    Q/K/V are flat 3-D tensors: ``[total_tokens, num_heads, head_dim]``.
    Per-sequence boundaries are given by ``cu_seqlens_q`` / ``cu_seqlens_k``.
    """
    if q.device.type != "xpu":
        raise NotImplementedError("sageattn_varlen is only supported on XPU")
    if not _is_cri(q.device):
        raise RuntimeError("sageattn_varlen is supported on CRI (Xe3P) only")

    if not _HAS_V1:
        raise RuntimeError(
            "This extension was built without the SageAttention V1 backend "
            "(DEEPKLOX_SAGEATTN_V1=0); sageattn_varlen requires it."
        )

    if q.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Q must be float16 or bfloat16, got {q.dtype}")
    if k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("Q/K/V must have the same dtype")

    if q.ndim != 3 or k.ndim != 3 or v.ndim != 3:
        raise ValueError("Q/K/V must be 3-D for varlen")

    if cu_seqlens_q.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cu_seqlens_q must be int32 or int64, got {cu_seqlens_q.dtype}")
    if cu_seqlens_k.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"cu_seqlens_k must be int32 or int64, got {cu_seqlens_k.dtype}")
    if cu_seqlens_q.device.type != "xpu" or cu_seqlens_k.device.type != "xpu":
        raise ValueError("cu_seqlens_q and cu_seqlens_k must be on XPU")

    cu_seqlens_q = cu_seqlens_q.contiguous().to(torch.int32)
    cu_seqlens_k = cu_seqlens_k.contiguous().to(torch.int32)

    batch = cu_seqlens_q.shape[0] - 1
    if cu_seqlens_k.shape[0] - 1 != batch:
        raise ValueError("cu_seqlens_q and cu_seqlens_k batch mismatch")

    total_q, Hq, D = q.shape
    softmax_scale = sm_scale if sm_scale is not None else 1.0 / (D ** 0.5)

    O = torch.empty_like(q)
    torch.ops.deepklox.sageattn_varlen(
        q, k, v, O, cu_seqlens_q, cu_seqlens_k,
        max_seqlen_q, max_seqlen_k, is_causal, softmax_scale, smooth_k,
    )
    return O
