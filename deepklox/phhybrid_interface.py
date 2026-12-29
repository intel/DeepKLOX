# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Per-head BF16 outlier / per-tensor FP8 hybrid attention for CRI."""

from typing import Literal, Optional

import torch

from .sageattn_interface import _rotation_mask, _rotation_signs

_HAS_PHYBRID = hasattr(torch.ops.deepklox, "sageattn_phhybrid")
_HAS_V2 = hasattr(torch.ops.deepklox, "sageattn_v2")
_HAS_V3_PURE = hasattr(torch.ops.deepklox, "sageattn_v3")
_HAS_V3_HYBRID = hasattr(torch.ops.deepklox, "sageattn_v3_hybrid")

_HMT_SUPPORTED_HEAD_DIMS = {
    "fp8": (64, 128, 256),
    "v3_pure": (128,),
    "v3_hybrid": (128,),
}


def _is_cri() -> bool:
    return hasattr(torch.ops.deepklox, "is_xe3p") and bool(torch.ops.deepklox.is_xe3p())


def sageattn_phhybrid(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: Literal["HND", "NHD"] = "HND",
    outlier_heads: int = 1,
    main_head_method: Literal["fp8", "v3_pure", "v3_hybrid"] = "fp8",
    fp8_scale_mode: Literal["per_head", "per_tensor"] = "per_head",
    hmt: Optional[bool] = None,
    outlier_mode: Literal["k", "q", "qk", "q+k"] = "k",
    *,
    fallback_backend: Literal["bf16", "mxfp8"] = "bf16",
    fallback_qk_rotation: Literal["rh128", "none"] = "rh128",
    fallback_rotation_seed: int = 42,
    fallback_smooth_v: bool = True,
    dynamic_ratio: float = -1.0,
    dynamic_kmin: int = 2,
    dynamic_kmax: int = 8,
    bf16_scores: bool = False,
) -> torch.Tensor:
    """Run the Xe3P per-head hybrid attention path.

    Q, K, and V must be packed BF16 tensors in the same layout, batch, head
    count, and head dimension. Q and K/V may have different sequence lengths;
    K and V must have identical shapes. HND is ``[1, H, Sq/Skv, 128]`` and
    NHD is ``[1, Sq/Skv, H, 128]``. The top ``outlier_heads`` heads use
    ``fallback_backend`` (BF16 by default). ``outlier_mode`` selects K-amax
    (``"k"``), Q-amax (``"q"``), or their maximum (``"qk"`` / ``"q+k"``).
    Remaining heads use
    ``main_head_method``: ``"fp8"`` selects E4M3 attention (defaulting to
    ``fp8_scale_mode='per_head'``, or ``'per_tensor'``), while
    ``"v3_pure"`` selects pure-MXFP4 Q/K/V attention, and ``"v3_hybrid"``
    selects MXFP4 Q/K + MXFP8 P/V attention. The returned BF16 tensor
    uses the input layout.

    ``hmt`` enables a normalized full-head Q/K FWHT fused into quantization
    for ``"fp8"``, ``"v3_pure"``, or ``"v3_hybrid"``. When ``hmt`` is omitted
    (``None``), it defaults to ``True`` for ``main_head_method`` in
    ``("fp8", "v3_pure")`` and ``False`` for ``"v3_hybrid"``. Even when
    enabled, ``hmt`` is automatically disabled if the tensor's ``head_dim``
    is not supported by HMT for the selected method.
    HMT changes neither V nor the fallback path.

    ``fallback_backend="mxfp8"`` maps selected original Q/K/V heads directly
    into compact MXFP8 staging, runs non-causal SageAttention V2 with scale
    ``1/sqrt(128)``, and writes BF16 output directly to the original head order.
    There is no BF16 Q/K/V gather or output scatter.
    It requires self-attention (Sq == Skv), even with zero selected heads,
    and a V2 build with MXFP8 D128 BF16 support. This quantized path
    is not numerically equivalent to BF16. ``fallback_qk_rotation="rh128"``
    uses V2's fused randomized Hadamard rotation (seed 42 by default);
    ``"none"`` disables it. ``fallback_smooth_v=True`` enables V2 V-mean
    smoothing. These fallback-only controls do not affect ordinary heads or
    BF16 fallback. No fallback computation runs when no heads are selected.
    Like ordinary V2, MXFP8 fallback accepts non-aligned S by padding internal
    Q/K scale storage only. Q/K/V and the logical sequence length are unchanged;
    this storage fix does not eliminate MXFP8 quantization error.

    ``dynamic_ratio`` enables dynamic-threshold outlier selection: when
    positive, keep only heads whose K amax exceeds ``dynamic_ratio * max(amax_k)``
    instead of a fixed ``outlier_heads`` count. The selected count is clamped
    to ``[dynamic_kmin, dynamic_kmax]`` so a call never drops every outlier head
    nor exceeds the budget. The decision is made inside the C++ kernel (zero
    extra overhead). ``dynamic_ratio=-1.0`` (default) disables it.
    """
    if tensor_layout not in ("HND", "NHD"):
        raise ValueError(
            f"tensor_layout must be 'HND' or 'NHD', got {tensor_layout!r}"
        )
    if main_head_method not in ("fp8", "v3_pure", "v3_hybrid"):
        raise ValueError(
            "main_head_method must be 'fp8', 'v3_pure', or 'v3_hybrid', "
            f"got {main_head_method!r}"
        )
    if not isinstance(outlier_mode, str) or outlier_mode.lower() not in (
        "k", "q", "qk", "q+k"
    ):
        raise ValueError("outlier_mode must be 'k', 'q', 'qk', or 'q+k'")
    outlier_mode = outlier_mode.lower()
    if fallback_backend not in ("bf16", "mxfp8"):
        raise ValueError("fallback_backend must be 'bf16' or 'mxfp8'")
    if fallback_qk_rotation not in ("rh128", "none"):
        raise ValueError("fallback_qk_rotation must be 'rh128' or 'none'")
    if not isinstance(fallback_rotation_seed, int):
        raise ValueError("fallback_rotation_seed must be an integer")
    if not isinstance(fallback_smooth_v, bool):
        raise ValueError("fallback_smooth_v must be a bool")
    if fallback_backend == "mxfp8" and not _HAS_V2:
        raise RuntimeError(
            "fallback_backend='mxfp8' requires SageAttention V2. Rebuild with "
            "DEEPKLOX_SAGEATTN_V2=1, DEEPKLOX_SAGEATTN_V2_BACKENDS=mxfp8, "
            "DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=128 and DEEPKLOX_SAGEATTN_DTYPES=bf16."
        )
    if hmt is None:
        hmt = main_head_method in ("fp8", "v3_pure")
    else:
        hmt = bool(hmt)
    fp8_scale_mode = fp8_scale_mode.lower()
    if fp8_scale_mode not in ("per_tensor", "per_head"):
        raise ValueError(
            f"fp8_scale_mode must be 'per_tensor' or 'per_head', got {fp8_scale_mode!r}"
        )
    if not _HAS_PHYBRID:
        raise RuntimeError(
            "phhybrid was not built. Rebuild on CRI with "
            "DEEPKLOX_ENABLED_KERNELS=sageattn and "
            "DEEPKLOX_SAGEATTN_PHYBRID=1."
        )
    if main_head_method == "v3_pure" and not _HAS_V3_PURE:
        raise RuntimeError(
            "main_head_method='v3_pure' requires SageAttention V3 pure. "
            "Rebuild with DEEPKLOX_SAGEATTN_V3=1."
        )
    if main_head_method == "v3_hybrid" and not _HAS_V3_HYBRID:
        raise RuntimeError(
            "main_head_method='v3_hybrid' requires SageAttention V3 hybrid. "
            "Rebuild with DEEPKLOX_SAGEATTN_V3_HYBRID=1."
        )
    if q.device.type != "xpu" or k.device != q.device or v.device != q.device:
        raise ValueError("sageattn_phhybrid requires Q/K/V on the same XPU")
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError("sageattn_phhybrid requires BF16 Q/K/V")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("sageattn_phhybrid requires rank-4 Q/K/V tensors")
    if k.shape != v.shape:
        raise ValueError("sageattn_phhybrid requires K/V to have identical shapes")
    if tensor_layout == "HND":
        batch, heads, sequence_q, head_dim = q.shape
        kv_batch, kv_heads, sequence_kv, kv_head_dim = k.shape
        expected_q = (
            heads * sequence_q * head_dim,
            sequence_q * head_dim,
            head_dim,
            1,
        )
        expected_kv = (
            kv_heads * sequence_kv * kv_head_dim,
            sequence_kv * kv_head_dim,
            kv_head_dim,
            1,
        )
    else:
        batch, sequence_q, heads, head_dim = q.shape
        kv_batch, sequence_kv, kv_heads, kv_head_dim = k.shape
        expected_q = (
            sequence_q * heads * head_dim,
            heads * head_dim,
            head_dim,
            1,
        )
        expected_kv = (
            sequence_kv * kv_heads * kv_head_dim,
            kv_heads * head_dim,
            kv_head_dim,
            1,
        )
    if batch != kv_batch or heads != kv_heads or head_dim != kv_head_dim:
        raise ValueError("sageattn_phhybrid requires matching Q/K/V batch, heads, and head_dim")
    if hmt and head_dim not in _HMT_SUPPORTED_HEAD_DIMS.get(main_head_method, ()):
        hmt = False
    if (
        tuple(q.stride()) != expected_q
        or tuple(k.stride()) != expected_kv
        or tuple(v.stride()) != expected_kv
    ):
        raise ValueError(f"sageattn_phhybrid requires packed {tensor_layout} Q/K/V")
    if batch != 1 or head_dim != 128 or sequence_q <= 0 or sequence_kv <= 0:
        raise ValueError("sageattn_phhybrid requires B=1, Sq/Skv>0, and head_dim=128")
    if fallback_backend == "mxfp8" and sequence_q != sequence_kv:
        raise ValueError(
            "fallback_backend='mxfp8' requires self-attention (Sq == Skv); "
            "rectangular attention is supported only with fallback_backend='bf16'"
        )
    if not isinstance(outlier_heads, int) or not 0 <= outlier_heads < heads:
        raise ValueError("outlier_heads must be an integer in [0, H)")
    if hasattr(torch.ops.deepklox, "is_xe3p"):
        device_index = -1 if q.device.index is None else q.device.index
        if not torch.ops.deepklox.is_xe3p(device_index):
            raise RuntimeError("sageattn_phhybrid is supported on CRI (Xe3P) only")

    # Dynamic-threshold K selection is done INSIDE the C++ kernel (it reuses
    # the per-head amax reduction + host sync the fixed-K path already needs,
    # so it adds ZERO extra overhead). We only pass ratio/kmin/kmax through.
    rotation_on = (
        fallback_backend == "mxfp8"
        and fallback_qk_rotation == "rh128"
        and outlier_heads > 0
    )
    signs = _rotation_signs(q.device, fallback_rotation_seed) if rotation_on else None
    mask = _rotation_mask(q.device, fallback_rotation_seed) if rotation_on else None

    return torch.ops.deepklox.sageattn_phhybrid(
        q, k, v,
        tensor_layout == "NHD",
        outlier_heads,
        main_head_method,
        dynamic_ratio,
        dynamic_kmin,
        dynamic_kmax,
        fp8_scale_mode,
        hmt,
        outlier_mode,
        fallback_backend=fallback_backend,
        fallback_qk_rotation=fallback_qk_rotation,
        fallback_smooth_v=fallback_smooth_v,
        fallback_rotation_signs=signs,
        fallback_rotation_mask=mask,
        bf16_scores=bool(bf16_scores),
    )
