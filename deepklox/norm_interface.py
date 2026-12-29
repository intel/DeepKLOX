# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Fused normalization and quantization kernels."""

from typing import List, Optional, Union

import torch


def _kernel(name):
    try:
        return getattr(torch.ops.deepklox, name)
    except AttributeError as exc:
        raise RuntimeError(
            f"{name} was not built; install with DEEPKLOX_ENABLED_KERNELS=norm"
        ) from exc


def add_rms_norm_dynamic_quant_forward(*args, **kwargs):
    return _kernel("add_rms_norm_dynamic_quant_forward")(*args, **kwargs)


def fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(*args, **kwargs):
    """Prepare BF16 Q and insert RoPE-transformed KV into a packed byte cache.

    With ``kv_mxfp8=True``, each token stores 512 FP8 values followed by
    16 UE8M0 scales. Otherwise V4 stores 576 value bytes per token with
    all 8-byte scale groups in a separate region at the end of each page.
    """
    return _kernel("fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert")(*args, **kwargs)


def fused_norm_rope_quant(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    epsilon: float,
    positions: Optional[torch.Tensor] = None,
    ring_precision: str = "mxfp4",
    smooth_v: bool = False,
    qk_rotation: Optional[Union[str, bool]] = "none",
    rotation_seed: int = 42,
    valid_kv_len: Optional[int] = None,
) -> List[torch.Tensor]:
    """Fuse Q/K RMSNorm, affine weighting, interleaved RoPE and quantization.

    Args:
        qkv: Contiguous BF16 XPU input [S, 3, H, 128], ordered Q/K/V.
            RMSNorm reduces over each full H * 128 row. Inputs are unchanged.
        q_weight: Contiguous BF16 Q norm weights with H * 128 elements.
        k_weight: Contiguous BF16 K norm weights with H * 128 elements.
        cos_sin: Contiguous FP32 RoPE cache, typically [L, 128] or [L, 1, 128].
            Each flattened row contains 64 cosines followed by 64 sines.
            All tensor arguments must be on the same XPU device.
        epsilon: Epsilon added to the mean squared value before inverse RMS.
        positions: Optional contiguous int64 XPU tensor with S elements.
            Values must be in [0, cos_sin.numel() / 128). If None, token i
            uses cache row i. Debug builds validate explicit index ranges;
            release builds rely on callers to supply valid indices.
        ring_precision: Output format: "bf16", "mxfp4" (default),
            "fp8_mixed", or "mxfp8". mxfp4 and fp8_mixed use MXFP4 Q/K;
            fp8_mixed uses E4M3 FP8 V instead of MXFP4 V.
            mxfp8 uses block-scaled E4M3 FP8 for all Q/K/V.
        smooth_v: MXFP8 V mean subtraction; defaults to False.
        qk_rotation: MXFP8 RH128: "auto" or "rh128" enables rotation;
            "none" (default), None or False disables it. DeepSymm defaults
            correspond to smooth_v=True and qk_rotation="auto".
        rotation_seed: RH128 random-sign seed; defaults to 42.
        valid_kv_len: MXFP8 valid K/V rows in [0, S]; defaults to S.

    Returns:
        With smooth_v=True, append FP32 [1, H, 128] V mean as the seventh
        output; consumers must restore it. Otherwise return six outputs.
        [q, k, v, q_scale, k_scale, v_scale]. BF16 payloads are [S, H, 128]
        with empty uint8 scales. Quantized outputs are uint8, with
        P = ceil(S / 64) * 64: Q/K bytes [H, P, 128] for mxfp8 (one E4M3
        value per byte), or [H, P, 64] otherwise (two E2M1 FP4 values per
        byte). Q/K scales are [H, 4, P]; V scales are [H, P / 32, 128].
        V bytes are [H, P, 128] E4M3 for fp8_mixed and mxfp8, or
        [H, P / 64, 4096] BDPAS-packed tile bytes for mxfp4 (not token-major
        FP4). Scale bytes use E8M0: e in [0, 254] represents 2**(e - 127);
        255 encodes NaN. Decode a payload value by multiplying by its scale.
        For mxfp8, q/k_scale[h, d // 32, t] scales 32 adjacent features
        within token t; v_scale[h, t // 32, d] scales 32 adjacent tokens
        at feature d. Payload indexing is [h, t, d] for all three operands.
        Flattening a contiguous output recovers the original byte layout.
    """
    if qk_rotation is False:
        qk_rotation = None
    return _kernel("fused_norm_rope_quant")(
        qkv,
        q_weight,
        k_weight,
        cos_sin,
        epsilon,
        positions,
        ring_precision,
        smooth_v,
        qk_rotation,
        rotation_seed,
        valid_kv_len,
    )


def fused_add_layer_norm_quant(
    x: torch.Tensor,
    y: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> List[torch.Tensor]:
    """Fuse gated residual addition, affine LayerNorm and group-32 MXFP8.

    Args:
        x: Contiguous nonempty FP32, FP16 or BF16 XPU input [M, K], where K
            is a positive multiple of 128. Updated in place to x + y * gate.
        y: Required contiguous input [M, K], sharing x dtype/device.
            Not modified.
        gate: Required contiguous input whose squeezed shape is [K] or [M, K],
            e.g. [K], [1, 1, K] or [M, 1, K]. Shares x dtype/device;
            not modified.
        weight: Contiguous LayerNorm affine weight [K], sharing x dtype/device.
        bias: Contiguous LayerNorm affine bias [K], sharing x dtype/device.
        eps: Finite positive epsilon added to the variance; defaults to 1e-6.

    Returns:
        [q, scale, residual]: float8_e4m3fn payload [M, K], float8_e8m0fnu
        scales [M, K / 32], and the updated residual sharing x storage/dtype.
        LayerNorm output is converted to BF16 before quantization, including
        for FP32 and FP16 inputs. All input pointers must be 16-byte aligned.
    """
    return list(_kernel("fused_add_layer_norm_quant")(x, y, gate, weight, bias, eps))


def head_rms_norm_forward(x, gamma, norm_head_start, norm_head_num, eps):
    """Normalize selected heads in place and return the input tensor."""
    if _head_rms_norm is None:
        raise RuntimeError(
            "head_rms_norm_forward was not built; install with DEEPKLOX_ENABLED_KERNELS=norm"
        )
    _head_rms_norm(x, gamma, norm_head_start, norm_head_num, eps)
    return x


_head_rms_norm = getattr(torch.ops.deepklox, "head_rms_norm_forward", None)


def add_rms_norm_mxfp4_quant(
    x: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    return_normed: bool = False,
) -> List[Optional[torch.Tensor]]:
    """Fuse residual add, RMSNorm and MXFP4 (group-32) quantization.

    Args:
        x: Contiguous BF16/FP16 XPU input [M, K]; K is a multiple of 32 and
            at most 32768. Not modified.
        residual: Optional contiguous [M, K] tensor of x's dtype. Updated in
            place to x + residual, which is then normalized. If None, x is
            normalized directly.
        weight: Contiguous RMSNorm weight [K] of x's dtype.
        eps: Epsilon added to the mean square.
        return_normed: Also return the BF16/FP16 normalized rows.

    Returns:
        [q, scale, normed]: q is uint8 [M, K / 2] packed E2M1 (low nibble is
        the even element) and scale is float8_e8m0fnu [M, K / 32].
        The third element is the normalized [M, K] tensor when
        ``return_normed=True`` and ``None`` otherwise. Matches
        fused_add_rms_norm followed by per-token-group MXFP4 quantization of
        the rounded normed values. x, residual and weight must be 16-byte
        aligned.
    """
    return _kernel("add_rms_norm_mxfp4_quant")(x, residual, weight, eps, return_normed)


def head_rms_norm_dynamic_quant_forward(*args, **kwargs):
    return _kernel("head_rms_norm_dynamic_quant_forward")(*args, **kwargs)


def qk_rms_norm_forward(*args, **kwargs):
    return _kernel("qk_rms_norm_forward")(*args, **kwargs)


def grouped_gemma_rmsnorm(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    num_groups: int,
) -> torch.Tensor:
    return _kernel("grouped_gemma_rmsnorm")(inputs, weight, epsilon, num_groups)
