# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""BF16 conv3d forward on channels-last activations (Xe3P/CRI), for convolution stacks that assemble the temporal
input themselves (e.g. the Wan VAE decoder: cached causal frames).

    y[d, h, w, co] = bias[co] + sum_{kd, kh, kw, ci} x[d + kd, h + kh - P, w + kw - P, ci] * weight[co, ci, kd, kh, kw]

Stride 1, dilation 1, groups 1, spatial zero padding P of 0 or 1 (done inside the op), no temporal padding, a 3x3
spatial kernel with a temporal size of 3 or 1.
bf16 activations, weights, bias and output; fp32 accumulation, one rounding at the output.
Cin must be a multiple of 32. Inputs outside this contract raise; callers that need a
fallback check :func:`conv3d_cl_supported` first.
"""

from typing import Optional

import torch


__all__ = [
    "conv3d_cf",
    "conv3d_cf_prepare_weight",
    "conv3d_cf_supported",
    "conv3d_cl",
    "conv3d_cl_prepare_weight",
    "conv3d_cl_supported",
]

_MAX_ROWS = (1 << 24) - 1
_MAX_BYTES = (1 << 24) - 1  # block-2D surface width / pitch
_MAX_INT32 = (1 << 31) - 1


def _device_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """bf16 x and weights on one Xe3P device."""
    if x.device.type != "xpu" or x.dtype != torch.bfloat16:
        return False
    if weight.dtype != torch.bfloat16 or weight.device != x.device:
        return False
    index = x.device.index if x.device.index is not None else torch.xpu.current_device()
    return bool(torch.ops.deepklox.is_xe3p(index))


def conv3d_cl_prepare_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack ``nn.Conv3d`` weights ``[Cout, Cin, KD, 3, 3]`` (or ``nn.Conv2d`` ``[Cout, Cin, 3, 3]``) for
    :func:`conv3d_cl`: returns a contiguous bf16 ``[KD*9*Cin, max(32, Cout rounded up to 8)]`` tensor, row
    ``(kd*9 + kh*3 + kw)*Cin + ci``, zero columns past Cout. Run once per layer and keep the result with it.
    """
    if weight.dim() == 4:
        weight = weight.unsqueeze(2)
    if (
        weight.dim() != 5
        or tuple(weight.shape[3:]) != (3, 3)
        or weight.shape[2] not in (1, 3)
    ):
        raise ValueError(
            f"conv3d_cl_prepare_weight: expected [Cout, Cin, 1|3, 3, 3] weights, got {tuple(weight.shape)}"
        )
    if weight.dtype != torch.bfloat16:
        raise ValueError(
            f"conv3d_cl_prepare_weight: weights must be bfloat16, got {weight.dtype}"
        )
    cout, cin, kd = weight.shape[:3]
    packed = weight.permute(2, 3, 4, 1, 0).reshape(kd * 9 * cin, cout)
    cols = max(32, (cout + 7) // 8 * 8)
    if cols != cout:
        packed = torch.nn.functional.pad(packed, (0, cols - cout))
    return packed.contiguous()


def conv3d_cl_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    padding: int = 0,
    x_prev: Optional[torch.Tensor] = None,
    zero_frames: int = 0,
) -> bool:
    """Whether :func:`conv3d_cl` takes ``x`` (``[N, Cin, D, H, W]``, or ``[N, Cin, H, W]`` for a 2-D conv) with
    ``nn.Conv3d`` / ``nn.Conv2d`` weights ``weight``, spatial padding ``padding`` and the given ``x_prev`` /
    ``zero_frames``."""
    if not hasattr(torch.ops.deepklox, "conv3d_cl_fwd") or not _device_ok(x, weight):
        return False
    if padding not in (0, 1) or zero_frames < 0:
        return False
    frames = 0
    if x_prev is not None or zero_frames:
        if x.dim() != 5 or x.shape[0] != 1:
            return False
        if x_prev is not None and not (
            x_prev.dim() == 5
            and x_prev.device == x.device
            and x_prev.dtype == x.dtype
            and x_prev.shape[0] == 1
            and x_prev.shape[1] == x.shape[1]
            and x_prev.shape[3:] == x.shape[3:]
            and x_prev.is_contiguous(memory_format=torch.channels_last_3d)
        ):
            return False
        frames = zero_frames + (0 if x_prev is None else x_prev.shape[2])
    if weight.dim() == 4 and x.dim() == 4:
        ok_layout = x.is_contiguous(memory_format=torch.channels_last)
        kd, n_ok = 1, True
        rows = x.shape[0] * x.shape[2] * x.shape[3]
    elif weight.dim() == 5 and x.dim() == 5:
        ok_layout = x.is_contiguous(memory_format=torch.channels_last_3d)
        kd = weight.shape[2]
        n_ok = x.shape[0] == 1 or kd == 1
        rows = x.shape[0] * x.shape[2] * x.shape[3] * x.shape[4]
    else:
        return False
    cout, cin = weight.shape[:2]
    return (
        ok_layout
        and n_ok
        and kd in (1, 3)
        and tuple(weight.shape[-2:]) == (3, 3)
        and x.shape[1] == cin
        and cin % 32 == 0
        and x.shape[-1] + 2 * padding >= 3
        and x.shape[-2] + 2 * padding >= 3
        and (x.dim() == 4 or frames + x.shape[2] >= kd)
        and x.shape[-1] <= _MAX_ROWS
        and rows <= _MAX_INT32
        and kd * 9 * cin <= _MAX_ROWS
        and cin * 2 <= _MAX_BYTES
        and max(32, (cout + 7) // 8 * 8) * 2 <= _MAX_BYTES
    )


def conv3d_cl(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    kd: int = 3,
    out: Optional[torch.Tensor] = None,
    padding: int = 0,
    cout: Optional[int] = None,
    x_prev: Optional[torch.Tensor] = None,
    zero_frames: int = 0,
    residual: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Convolve a channels-last input with spatial zero padding ``padding`` (0 or 1).

    The temporal input is ``[zero_frames zero frames | x_prev | x]`` along time, read in place (no concatenation):
    a causal conv passes its cached frames as ``x_prev``. ``residual`` is added to the output before the one
    rounding to bf16: ``out = conv(...) + bias + residual``.

    Args:
        x: ``[1, Cin, D + kd - 1, Hin, Win]`` bf16, ``channels_last_3d`` contiguous. With ``kd == 1`` a batch
            ``[N, Cin, Din, Hin, Win]`` or a 2-D conv input ``[N, Cin, Hin, Win]`` (``channels_last``) is accepted;
            the batch is folded into the frame axis.
        weight_packed: from :func:`conv3d_cl_prepare_weight`, ``[kd*9*Cin, max(32, Cout rounded up to 8)]``.
        bias: ``[Cout]`` bf16 or fp32, or None.
        kd: temporal kernel size, 3 or 1.
        out: optional output, same shape the op returns.
        padding: spatial zero padding on each side of H and W, 0 or 1.
        cout: output channels (``weight.shape[0]`` of the unpacked weights); default ``out.shape[1]`` if ``out`` is
            given, else the packed width. Required when Cout is not the packed width (Cout < 32 or not a multiple
            of 8).
        x_prev: ``[1, Cin, Tp, Hin, Win]`` channels_last_3d frames before ``x``, or None (batch-1 5-D ``x`` only).
        zero_frames: zero frames before ``x_prev`` (batch-1 5-D ``x`` only).
        residual: tensor of the output's shape and memory format, or None.

    Returns:
        ``[1, Cout, D, H, W]`` (``[N, Cout, H, W]`` for a 2-D input) bf16 in the input's channels-last format, with
        ``H = Hin + 2*padding - 2`` and ``W = Win + 2*padding - 2``.
    """
    if cout is None:
        cout = out.shape[1] if out is not None else weight_packed.shape[1]
    two_d = x.dim() == 4
    # Folding replaces the strides: check the layout of the tensors it folds first.
    if (two_d or (x.dim() == 5 and x.shape[0] > 1)) and not x.is_contiguous(
        memory_format=_memory_format(x)
    ):
        raise ValueError(
            "conv3d_cl: x must be channels_last (4-D) or channels_last_3d (5-D) contiguous"
        )
    if two_d:  # [N, C, Hp, Wp] channels_last has the memory of [1, C, N, Hp, Wp] channels_last_3d
        n, c, hp, wp = x.shape
        x5 = x.as_strided(
            (1, c, n, hp, wp), (n * hp * wp * c, 1, hp * wp * c, wp * c, c)
        )
        if kd != 1:
            raise ValueError("conv3d_cl: a 2-D input needs kd == 1")
    elif x.shape[0] > 1:
        if kd != 1:
            raise ValueError("conv3d_cl: batch > 1 needs kd == 1")
        n, c, dp, hp, wp = x.shape
        x5 = x.as_strided(
            (1, c, n * dp, hp, wp), (n * dp * hp * wp * c, 1, hp * wp * c, wp * c, c)
        )
    else:
        x5 = x
    if (x_prev is not None or zero_frames) and x5 is not x:
        raise ValueError("conv3d_cl: x_prev / zero_frames need a batch-1 5-D x")
    tp = 0 if x_prev is None else x_prev.shape[2]
    d = zero_frames + tp + x5.shape[2] - (kd - 1)
    h, w = x5.shape[3] + 2 * padding - 2, x5.shape[4] + 2 * padding - 2
    if two_d:
        out_shape = (x.shape[0], cout, h, w)
    elif x.shape[0] > 1:
        out_shape = (x.shape[0], cout, x.shape[2], h, w)
    else:
        out_shape = (1, cout, d, h, w)
    if out is not None and (
        tuple(out.shape) != out_shape
        or not out.is_contiguous(memory_format=_memory_format(out))
    ):
        raise ValueError(
            f"conv3d_cl: out must be {list(out_shape)} in x's channels-last format"
        )
    if out is None:
        if two_d:
            out = torch.empty(
                (x.shape[0], cout, h, w),
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last,
            )
        elif x.shape[0] > 1:
            out = torch.empty(
                (x.shape[0], cout, x.shape[2], h, w),
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
        else:
            out = torch.empty(
                (1, cout, d, h, w),
                dtype=x.dtype,
                device=x.device,
                memory_format=torch.channels_last_3d,
            )
    out5, res5 = out, residual
    if out.dim() == 4 or out.shape[0] > 1:

        def as5(t):
            return t.as_strided(
                (1, cout, d, h, w), (d * h * w * cout, 1, h * w * cout, w * cout, cout)
            )

        if residual is not None:
            if residual.shape != out.shape or not residual.is_contiguous(
                memory_format=_memory_format(out)
            ):
                raise ValueError(
                    "conv3d_cl: residual must have the output's shape and memory format"
                )
            res5 = as5(residual)
        out5 = as5(out)
    torch.ops.deepklox.conv3d_cl_fwd(
        x5, weight_packed, bias, out5, kd, padding, x_prev, zero_frames, res5
    )
    return out


def _memory_format(t: torch.Tensor) -> torch.memory_format:
    return torch.channels_last if t.dim() == 4 else torch.channels_last_3d


def _cf_view(t: torch.Tensor) -> Optional[torch.Tensor]:
    """``[1, C, T, H, W]`` view of a contiguous channels-first 5-D batch-1 tensor or of a contiguous ``[N, C, H, W]``
    batch (images as frames), else None."""
    if not t.is_contiguous():
        return None
    if t.dim() == 5 and t.shape[0] == 1:
        return t
    if t.dim() == 4:
        n, c, h, w = t.shape
        return t.as_strided((1, c, n, h, w), (n * c * h * w, h * w, c * h * w, w, 1))
    return None


def conv3d_cf_supported(
    x: torch.Tensor,
    weight: torch.Tensor,
    padding: int = 0,
    x_prev: Optional[torch.Tensor] = None,
    zero_frames: int = 0,
) -> bool:
    """Whether :func:`conv3d_cf` takes ``x`` (contiguous ``[1, Cin, T, Hin, Win]``, or ``[N, Cin, Hin, Win]`` with 2-D
    weights) with ``nn.Conv3d`` / ``nn.Conv2d`` weights ``weight``, spatial padding ``padding`` and the given
    ``x_prev`` / ``zero_frames``."""
    if not hasattr(torch.ops.deepklox, "conv3d_cf_fwd") or not _device_ok(x, weight):
        return False
    if padding not in (0, 1) or zero_frames < 0 or weight.dim() != x.dim():
        return False
    if x.dim() == 4 and (x_prev is not None or zero_frames):
        return False
    x5 = _cf_view(x)
    w5 = weight if weight.dim() == 5 else weight.unsqueeze(2)
    if x5 is None or w5.dim() != 5:
        return False
    cout, cin, kd = w5.shape[:3]
    if (
        tuple(w5.shape[3:]) != (3, 3)
        or kd not in (1, 3)
        or x5.shape[1] != cin
        or cin % 16
    ):
        return False
    xs = [x5]
    tp = 0
    if x_prev is not None:
        if not (
            x_prev.dim() == 5
            and x_prev.is_contiguous()
            and x_prev.dtype == x.dtype
            and x_prev.device == x.device
            and x_prev.shape[0] == 1
            and x_prev.shape[1] == cin
            and x_prev.shape[3:] == x.shape[3:]
        ):
            return False
        xs.append(x_prev)
        tp = x_prev.shape[2]
    hin, win = x5.shape[3], x5.shape[4]
    d, h, w = (
        zero_frames + tp + x5.shape[2] - (kd - 1),
        hin + 2 * padding - 2,
        win + 2 * padding - 2,
    )
    if d < 1 or h < 1 or w < 1:
        return False
    if (
        kd * 9 * cin * 2 > _MAX_BYTES
        or win * 2 > _MAX_BYTES
        or max(cin, cout) > _MAX_ROWS
    ):
        return False
    # Output view strides as conv3d_cf allocates it (same form as the input).
    y_cs = h * w if x.dim() == 4 else d * h * w
    for cs in [t.stride(1) for t in xs] + [y_cs]:
        if cs * 2 % 16 or cs * 2 >= 1 << 24:
            return False
    if padding == 1:
        if win * 2 % 64 or any(
            t.data_ptr() % 64 or t.stride(1) * 2 % 64 or t.stride(2) * 2 % 64
            for t in xs
        ):
            return False
    elif (
        win % 2
        or any(t.stride(1) % 2 or t.stride(2) % 2 for t in xs)
        or len({(t.data_ptr() >> 1) & 1 for t in xs}) != 1
    ):
        return False
    return True


def conv3d_cf_prepare_weight(weight: torch.Tensor) -> torch.Tensor:
    """Pack ``nn.Conv3d`` weights ``[Cout, Cin, KD, 3, 3]`` (or ``nn.Conv2d`` ``[Cout, Cin, 3, 3]``) for
    :func:`conv3d_cf`: contiguous bf16 ``[Cout, KD*9*Cin]`` with K index ``((cb*KD + kd)*3 + kh)*3 + kw)*16 + ci``
    (Cin in blocks of 16). Run once per layer."""
    if weight.dim() == 4:
        weight = weight.unsqueeze(2)
    if (
        weight.dim() != 5
        or tuple(weight.shape[3:]) != (3, 3)
        or weight.shape[2] not in (1, 3)
        or weight.shape[1] % 16
    ):
        raise ValueError(
            f"conv3d_cf_prepare_weight: expected [Cout, 16*n, 1|3, 3, 3] weights, got {tuple(weight.shape)}"
        )
    if weight.dtype != torch.bfloat16:
        raise ValueError(
            f"conv3d_cf_prepare_weight: weights must be bfloat16, got {weight.dtype}"
        )
    cout, cin, kd = weight.shape[:3]
    w = weight.reshape(cout, cin // 16, 16, kd, 3, 3).permute(0, 1, 3, 4, 5, 2)
    return w.reshape(cout, cin * kd * 9).contiguous()


def conv3d_cf(
    x: torch.Tensor,
    weight_packed: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    kd: int = 3,
    padding: int = 0,
    x_prev: Optional[torch.Tensor] = None,
    zero_frames: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Channels-first conv: ``x`` / ``x_prev`` contiguous ``[1, Cin, T, Hin, Win]`` bf16 with temporal input
    ``[zero_frames zeros | x_prev | x]``, or a contiguous 2-D batch ``[N, Cin, Hin, Win]`` with ``kd == 1``; spatial
    zero padding ``padding`` (0 or 1). Summation order: 16-channel block, then kd, kh, kw. Returns a contiguous
    ``[1, Cout, D, H, W]`` (``[N, Cout, H, W]`` for a 2-D batch) with ``H = Hin + 2*padding - 2``,
    ``W = Win + 2*padding - 2``."""
    cout = weight_packed.shape[0]
    x5 = _cf_view(x)
    if x5 is None or (x.dim() == 4 and (kd != 1 or x_prev is not None or zero_frames)):
        raise ValueError(
            "conv3d_cf: x must be contiguous [1, C, T, H, W], or [N, C, H, W] with kd == 1"
        )
    tp = 0 if x_prev is None else x_prev.shape[2]
    d = zero_frames + tp + x5.shape[2] - (kd - 1)
    h, w = x5.shape[3] + 2 * padding - 2, x5.shape[4] + 2 * padding - 2
    shape = (x.shape[0], cout, h, w) if x.dim() == 4 else (1, cout, d, h, w)
    if out is None:
        out = torch.empty(shape, dtype=x.dtype, device=x.device)
    out5 = _cf_view(out) if tuple(out.shape) == shape else None
    if out5 is None:
        raise ValueError(f"conv3d_cf: out must be a contiguous {list(shape)} tensor")
    torch.ops.deepklox.conv3d_cf_fwd(x5, weight_packed, bias, out5, kd, padding, x_prev, zero_frames)
    return out
