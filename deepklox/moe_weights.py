# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Expert-weight prepacking for the Xe3 (CRI) MoE grouped GEMM (deepklox.moe_gemm).

On an XPU tensor the pack is the kernel's own (deepklox::moe::prepack_b, the
device cute::xe_vnni_pack, through deepklox._C.moe_prepack_b), so it always
matches the kernel's layout; the torch permutation below is the CPU fallback
and the test oracle for it.

The greedy MoE kernel reads B as the DPAS B register image, not its natural
[E, N, K] layout: the host permutes each expert's weight once, and the kernel
fetches it with plain block-2D loads (no VNNI / transpose load, no register
reorder). The Xe3 moe_gemm adapter does NO packing itself: the `b` passed to
moe_gemm MUST be the output of prepack_moe_weights_xe3. Plain weights are not
detectable and produce wrong results silently.

Prepack once at weight-load time, not per call. The packed tensor keeps the
dtype and device of its input and is [E, N, padded K] ([E, N, padded K/2] for
packed 4-bit): K is padded with zeros to whole K-atom groups (64 for 4-bit, 32
for fp8 and bf16), so it is the input's shape unless K has a tail. The kernel
strides the experts by the padded K.

Layout (deepklox::moe::prepack_b_kn / prepack_mxfp4_b in runner/moe_inputs.hpp):
a dword holds kPack = 32/bits consecutive K of one N column, lowest K in the
lowest bits; a DPAS atom spans kKAtom = 256/bits K (64 e2m1, 32 fp8, 16 bf16);
dwords are laid out [K/kKAtom][N/16][8 K-dwords][16 N], so every 64-byte row is
one DPAS B register. bf16 and fp8 store G = 2 K atoms of one N block back to
back: [K/(G*kKAtom)][N/16][G][8][16]. The pack is a pure permutation of whole elements
(whole dwords for e2m1), so it runs on any device on a raw integer view of `b`.

W4A8 (mxfp4 weights under mxfp8 activations): the kernel loads the 4-bit B
and converts it to e4m3 in registers, so after the e2m1 dword permutation
every dword's eight e2m1 values are also re-placed for that conversion
(cute::Xe_Dequantize_B<float_e2m1_t, float_e4m3_t>::place). Pass
activation_dtype=torch.float8_e4m3fn to get that image; the plain mxfp4 image
is wrong for the W4A8 kernel, and the W4A8 image is wrong for the mxfp4 one.
INT4 x INT8 (s4 weights under int8 activations) is the same: pass
activation_dtype=torch.int8 for the s4 placement
(cute::Xe_Dequantize_B<int4b_t, int8_t>::place); s4 weights arrive as uint8,
two per byte, lower K in the low nibble, like e2m1.

This module assumes the kernel's defaults MOE_PREPACKED_B_LOAD_{MXFP4,FP8,BF16}
= 1 and MOE_PREPACKED_B_ATOM_GROUP_{BF16,FP8} = 2; the adapter static_asserts them.
"""

from typing import Optional

import torch

# deepklox::moe::prepack_atom_group(16 / 8): bf16 / fp8 K atoms per prepacked group.
XE3_PREPACK_ATOM_GROUP_BF16 = 2
XE3_PREPACK_ATOM_GROUP_FP8 = 2


def prepack_geometry_xe3(bits):
    """(kPack, kKAtom, atom group) of deepklox::moe::prepack_* for a B width."""
    if bits not in (4, 8, 16):
        raise ValueError(f"unsupported expert weight width {bits} bits")
    k_pack = 32 // bits
    k_atom = 256 // bits
    group = {16: XE3_PREPACK_ATOM_GROUP_BF16, 8: XE3_PREPACK_ATOM_GROUP_FP8}.get(bits, 1)
    return k_pack, k_atom, group


def prepack_shape_supported_xe3(bits, n, k):
    """cute::XeVnniPack::can_pack: N % 16 == 0 and K > 0 (a K that is not whole
    K-atom groups packs as zeros up to prepacked_k_xe3)."""
    prepack_geometry_xe3(bits)
    return n > 0 and n % 16 == 0 and k > 0


def prepacked_k_xe3(bits, k):
    """cute::XeVnniPack::padded_k: K rounded up to whole K-atom groups (64 for
    e2m1 / s4, 32 for fp8, 2 * 16 = 32 for bf16), the K of the packed image."""
    _, k_atom, group = prepack_geometry_xe3(bits)
    return -(-k // (k_atom * group)) * (k_atom * group)


def _check_shape(bits, n, k):
    if not prepack_shape_supported_xe3(bits, n, k):
        raise ValueError(
            f"prepack_moe_weights_xe3: {bits}-bit weights need N % 16 == 0 and "
            f"K > 0, got N={n}, K={k}"
        )


def _device_prepack():
    """deepklox._C.moe_prepack_b when this build has it (Xe3 moe_gemm builds), else None."""
    try:
        from . import _C
    except ImportError:
        return None
    return getattr(_C, "moe_prepack_b", None)


def _placement(b, activation_dtype):
    """The 8-bit activation dtype a 4-bit weight is placed for: torch.float8_e4m3fn
    (W4A8), torch.int8 (INT4 x INT8), or None (no placement: the plain image).
    Raises on a weight / activation pair no Xe3 kernel runs."""
    if activation_dtype is None:
        return None
    if b.dtype == torch.uint8:
        if activation_dtype == torch.uint8:          # mxfp4: e2m1 x e2m1
            return None
        if activation_dtype in (torch.float8_e4m3fn, torch.int8):
            return activation_dtype                  # W4A8 / INT4 x INT8
    elif activation_dtype == b.dtype:
        return None
    raise ValueError(
        f"prepack_moe_weights_xe3: no Xe3 moe_gemm kernel takes {b.dtype} weights "
        f"with {activation_dtype} activations"
    )


def prepack_moe_weights_xe3(
    b: torch.Tensor,
    activation_dtype: Optional[torch.dtype] = None,
    gate_up: bool = False,
) -> torch.Tensor:
    """Permute MoE expert weights into the layout the Xe3 moe_gemm kernel reads.

    b: [E, N, K] bf16 or fp8 (any 1- or 2-byte dtype), or [E, N, K/2] uint8 of
    4-bit values (e2m1 or s4) packed two per byte (lower K in the low nibble),
    i.e. the natural deepklox weight layout. Returns a new contiguous tensor of
    the same dtype and device holding the prepacked image, [E, N, padded K]
    (see prepacked_k_xe3; b's shape unless K has a tail); pass it as moe_gemm's
    `b`. Idempotence is NOT a property: packing twice is wrong.

    activation_dtype: the dtype of moe_gemm's `a`. It matters only for uint8
    (4-bit) weights: torch.float8_e4m3fn selects the W4A8 image, torch.int8 the
    INT4 x INT8 one, None or torch.uint8 the mxfp4 one. Any other pair than the
    kernels' own is rejected.

    gate_up: pack for the fused gate/up GEMM (moe_gemm(activation="silu")).
    b's rows [0, N/2) are the gate projection and [N/2, N) the up projection
    (the usual w13 order), N % 32 == 0. The image is the plain one of b with
    its N rows interleaved per 16-row block (gate block j, then up block j), so
    each subgroup's accumulator holds a gate column next to its up column.
    Only the fused gate/up GEMM reads it; the plain moe_gemm needs
    gate_up=False.

    Raises ValueError for N % 32 != 0 with gate_up, and for unsupported dtype
    pairs and shapes.
    """
    return _prepack(b, activation_dtype, gate_up)


def _interleave_gate_up(b: torch.Tensor) -> torch.Tensor:
    """[E, N, K] with rows [gate | up] -> rows interleaved per 16-row block: row
    nl + 16 h + 32 j is b's row nl + h N/2 + 16 j (deepklox::moe::prepack_b_n_mode)."""
    num_experts, n, k_stored = b.shape
    return b.reshape(num_experts, 2, n // 32, 16, k_stored).transpose(1, 2).reshape(b.shape)


def _prepack(b: torch.Tensor, activation_dtype, gate_up: bool) -> torch.Tensor:
    if b.dim() != 3:
        raise ValueError(f"expert weights must be 3D [E, N, K], got {b.dim()}D")
    num_experts, n, k_stored = b.shape
    placement = _placement(b, activation_dtype)

    if b.dtype == torch.uint8:
        _check_shape(4, n, 2 * k_stored)
    else:
        bits = b.element_size() * 8
        if bits not in (8, 16):
            raise TypeError(f"unsupported expert weight dtype {b.dtype}")
        _check_shape(bits, n, k_stored)
    if gate_up and n % 32 != 0:
        raise ValueError(
            f"prepack_moe_weights_xe3(gate_up=True): N must be whole 16-row gate and up "
            f"blocks (N % 32 == 0), got N={n}"
        )
    device_pack = _device_prepack()
    if b.device.type == "xpu" and device_pack is not None:
        # b as given: the backend checks the packed image's size before it
        # makes b contiguous, so an oversized view is rejected uncopied.
        return device_pack(
            b,
            e4m3_activations=placement == torch.float8_e4m3fn,
            int8_activations=placement == torch.int8,
            gate_up=gate_up,
        )
    return _prepack_moe_weights_torch(_interleave_gate_up(b) if gate_up else b, placement)


def _place_e2m1_for_e4m3(d: torch.Tensor) -> torch.Tensor:
    """cute::Xe_Dequantize_B<float_e2m1_t, float_e4m3_t>::place over int32 dwords
    of 8 e2m1 values (K 0..7 in nibbles 0..7): K i < 4 goes to byte i bits
    {7: s, 4: e1, 3: e0, 2: m}, K 4 + i to byte i bits {5: s, 6: e1, 1: e0, 0: m}."""
    x = d.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(x)
    for i in range(4):
        lo = (x >> (4 * i)) & 0xF
        hi = (x >> (4 * (4 + i))) & 0xF
        lo_byte = ((lo & 0x8) << 4) | ((lo & 0x7) << 2)
        hi_byte = ((hi & 0x8) << 2) | ((hi & 0x4) << 4) | (hi & 0x3)
        out |= (lo_byte | hi_byte) << (8 * i)
    return _as_int32_dwords(out)


def _place_int4_for_int8(d: torch.Tensor) -> torch.Tensor:
    """cute::Xe_Dequantize_B<int4b_t, int8_t>::place over int32 dwords of 8 s4
    values (K 0..7 in nibbles 0..7): K i < 4 goes to the low nibble of byte i,
    K 4 + i to its high nibble."""
    x = d.to(torch.int64) & 0xFFFFFFFF
    out = torch.zeros_like(x)
    for i in range(4):
        lo = (x >> (4 * i)) & 0xF
        hi = (x >> (4 * (4 + i))) & 0xF
        out |= (lo | (hi << 4)) << (8 * i)
    return _as_int32_dwords(out)


def _as_int32_dwords(x: torch.Tensor) -> torch.Tensor:
    """int64 values of 32-bit dwords -> int32 with the same bits."""
    return torch.where(x >= 1 << 31, x - (1 << 32), x).to(torch.int32)


def _prepack_moe_weights_torch(
    b: torch.Tensor, placement: Optional[torch.dtype] = None
) -> torch.Tensor:
    """The pack as a torch permutation: the CPU path of prepack_moe_weights_xe3, and
    the reference the device pack is tested against. placement: the
    activation dtype 4-bit weights are placed for, torch.float8_e4m3fn (see
    _place_e2m1_for_e4m3) or torch.int8 (see _place_int4_for_int8). A K tail is
    packed as if b were zero-padded to prepacked_k_xe3(K)."""
    num_experts, n, k_stored = b.shape

    if b.dtype == torch.uint8:
        # 4-bit, two per byte: a dword already is 8 consecutive K of one N, so
        # this is a dword permutation (prepack_mxfp4_b):
        #   dst[((kd/8 * N/16 + n/16) * 8 + kd%8) * 16 + n%16] = src[n * K/8 + kd]
        k = 2 * k_stored
        _check_shape(4, n, k)
        k = prepacked_k_xe3(4, k)
        d = _pad_k(b, k // 2).view(torch.int32)                   # [E, N, K/8]
        d = d.view(num_experts, n // 16, 16, k // 64, 8)          # [E, nb, nl, ka, kd]
        d = d.permute(0, 3, 1, 4, 2).contiguous()                 # [E, ka, nb, kd, nl]
        if placement == torch.float8_e4m3fn:
            d = _place_e2m1_for_e4m3(d)
        elif placement == torch.int8:
            d = _place_int4_for_int8(d)
        return d.view(torch.uint8).view(num_experts, n, k // 2)

    bits = b.element_size() * 8
    if bits not in (8, 16):
        raise TypeError(f"unsupported expert weight dtype {b.dtype}")
    _check_shape(bits, n, k_stored)
    k = prepacked_k_xe3(bits, k_stored)
    k_pack, k_atom, group = prepack_geometry_xe3(bits)
    raw_dtype = torch.uint8 if bits == 8 else torch.int16
    # prepack_b_kn, with a = k / kKAtom, g = a / G, ag = a % G:
    #   row = ((g * N/16 + n/16) * G + ag) * 8 + (k % kKAtom) / kPack
    #   dst[(row * 16 + n%16) * kPack + k % kPack] = B[n][k]
    # i.e. element (n, k) with k = ((g*G + ag) * 8 + kd) * kPack + p and
    # n = nb*16 + nl lands at [g][nb][ag][kd][nl][p].
    r = _pad_k(b.view(raw_dtype), k)                              # [E, N, K]
    r = r.view(num_experts, n // 16, 16, k // (group * k_atom), group, 8, k_pack)
    r = r.permute(0, 3, 1, 4, 5, 2, 6)                            # [E, g, nb, ag, kd, nl, p]
    return r.contiguous().view(b.dtype).view(num_experts, n, k)


def _pad_k(b: torch.Tensor, k_stored: int) -> torch.Tensor:
    """b contiguous, zero-padded along its last (K) dim to k_stored entries."""
    b = b.contiguous()
    if b.shape[-1] == k_stored:
        return b
    return torch.nn.functional.pad(b, (0, k_stored - b.shape[-1]))
