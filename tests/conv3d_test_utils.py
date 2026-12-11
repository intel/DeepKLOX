# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tolerance of the BF16 conv3d tests (conv3d_cl, conv3d_cf), shared by both test files.

The ops multiply bf16 inputs and weights exactly in fp32, sum the K = Cin*kd*9 products (plus bias and residual) in
fp32 and round the sum to bf16 once. The reference is the fp32 conv of the same bf16 values. With u32 = 2^-24 and
u16 = 2^-8 (bf16 unit roundoff), each fp32 sum of n = K + 2 terms is within g_n * A of the exact sum, where
g_n = n*u32 / (1 - n*u32) and A = sum |terms| (the conv of |x| and |w|, plus |bias| and |residual|), so

    |out - ref| <= u16 * |ref| + (1 + u16) * 2 * g_n * A    (elementwise)

The first term is the output rounding (reached by construction, so max |out - ref| / bound is close to 1), the second
the two summation orders (kernel and reference).
"""

import torch
import torch.nn.functional as F

U16 = 2.0**-8
U32 = 2.0**-24


def _conv(x, w, padding):
    if w.dim() == 4:
        return F.conv2d(x, w, padding=padding)
    return F.conv3d(x, w, padding=(0, padding, padding))


def conv_reference(x, w, bias=None, residual=None, padding=0):
    """(ref, bound) for bf16 ``x`` / ``w`` (``nn.Conv2d`` / ``nn.Conv3d`` layout), fp32."""
    ref = _conv(x.float(), w.float(), padding)
    mag = _conv(x.float().abs(), w.float().abs(), padding)
    shape = (1, -1) + (1,) * (ref.dim() - 2)
    if bias is not None:
        ref = ref + bias.float().view(shape)
        mag = mag + bias.float().abs().view(shape)
    if residual is not None:
        ref = ref + residual.float()
        mag = mag + residual.float().abs()
    n = w.shape[1] * w[0, 0].numel() + 2
    g_n = n * U32 / (1 - n * U32)
    return ref, U16 * ref.abs() + (1 + U16) * 2 * g_n * mag


def assert_conv_close(out, x, w, bias=None, residual=None, padding=0):
    """Assert the bound above; returns max |out - ref| / bound."""
    ref, bound = conv_reference(x, w, bias, residual, padding)
    assert out.shape == ref.shape, (out.shape, ref.shape)
    ratio = (out.float() - ref).abs() / bound
    worst = ratio.max().item()
    assert worst <= 1.0, (
        f"max |out - ref| / bound = {worst:.3f} at {tuple(torch.nonzero(ratio == ratio.max())[0].tolist())}"
    )
    return worst


def injected_bugs(x, w, bias, padding):
    """bf16 outputs with typical kernel bugs, each of which the bound must reject."""
    b = bias.float().view((1, -1) + (1,) * (x.dim() - 2))
    ref = _conv(x.float(), w.float(), padding) + b
    no_tap = w.clone()
    no_tap[..., -1] = 0  # one kw tap dropped
    tail = ref.clone()
    tail[..., -1] = 0  # last output column (a tail tile) not written
    # bf16 accumulator: the running sum rounded to bf16 after every tap and 16-channel block.
    acc = b.expand_as(ref).to(torch.bfloat16)
    for tap in range(w[0, 0].numel()):
        mask = torch.zeros(w[0, 0].numel(), device=w.device)
        mask[tap] = 1
        wt = w.float() * mask.view(w.shape[2:])
        for c in range(0, w.shape[1], 16):
            part = _conv(x[:, c : c + 16].float(), wt[:, c : c + 16], padding)
            acc = (acc.float() + part).to(torch.bfloat16)
    return {
        "dropped tap": (_conv(x.float(), no_tap.float(), padding) + b).to(
            torch.bfloat16
        ),
        "unwritten tail column": tail.to(torch.bfloat16),
        "bf16 accumulator": acc,
    }
