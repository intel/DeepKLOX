# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""deepklox.prepack_moe_weights_xe3: the host side of the Xe3 MoE prepacked-B
contract. Pure permutation, so it is checked on the CPU against the index
formulas of deepklox::moe::prepack_b_kn / prepack_mxfp4_b (runner/
moe_inputs.hpp) written out literally. No XPU needed. A K tail packs as the K
zero-padded to whole atom groups (cute::XeVnniPack::padded_k)."""

import pytest
import torch

from deepklox.moe_weights import (
    XE3_PREPACK_ATOM_GROUP_BF16,
    _interleave_gate_up,
    _place_e2m1_for_e4m3,
    _place_int4_for_int8,
    _prepack_moe_weights_torch,
    _device_prepack,
    prepack_geometry_xe3,
    prepack_moe_weights_xe3,
    prepack_shape_supported_xe3,
    prepacked_k_xe3,
)
from deepklox.moe_scales import pack_moe_scales_xe3


def _zero_pad_k(b, group_k):
    """b with its K (last dim, in stored entries) zero-padded to whole groups."""
    k_stored = b.shape[-1]
    padded = -(-k_stored // group_k) * group_k
    out = torch.zeros(*b.shape[:-1], padded, dtype=b.dtype)
    out[..., :k_stored] = b
    return out


def _reference_prepack_kn(b):
    """prepack_b_kn's formula over an [E, N, K] 1- or 2-byte tensor, K zero-padded
    to whole atom groups (32 K for bf16, 64 K for fp8; two atoms each):
      a = k / kKAtom; row = ((a/G * N/16 + n/16) * G + a%G) * 8 + (k % kKAtom) / kPack
      dst[(row * 16 + n%16) * kPack + k % kPack] = B[n][k]"""
    bits = b.element_size() * 8
    raw = _zero_pad_k(
        b.contiguous().view(torch.uint8 if bits == 8 else torch.int16),
        64 if bits == 8 else 32,
    )
    num_experts, n_dim, k_dim = raw.shape
    k_pack, k_atom, group = prepack_geometry_xe3(bits)
    k = torch.arange(k_dim)[:, None]
    n = torch.arange(n_dim)[None, :]
    atom = k // k_atom
    row = (((atom // group) * (n_dim // 16) + n // 16) * group + atom % group) * 8
    row = row + (k % k_atom) // k_pack
    dst = (row * 16 + n % 16) * k_pack + k % k_pack  # [K, N]
    out = torch.empty(num_experts, n_dim * k_dim, dtype=raw.dtype)
    out[:, dst.reshape(-1)] = raw.permute(0, 2, 1).reshape(
        num_experts, -1
    )  # B[k][n] order
    return out.view(b.dtype).view(num_experts, n_dim, k_dim)


def _reference_prepack_mxfp4(b):
    """prepack_mxfp4_b's formula over [E, N, K/2] uint8 (dwords [N][K/8]), K
    zero-padded to whole 64-K atoms:
      dst[((kd/8 * N/16 + n/16) * 8 + kd%8) * 16 + n%16] = src[n * K/8 + kd]"""
    b = _zero_pad_k(b, 32)
    num_experts, n_dim, k_stored = b.shape
    kd_dim = k_stored // 4  # dwords per N
    d = b.contiguous().view(torch.int32).reshape(num_experts, n_dim * kd_dim)
    n = torch.arange(n_dim)[:, None]
    kd = torch.arange(kd_dim)[None, :]
    dst = (((kd // 8) * (n_dim // 16) + n // 16) * 8 + kd % 8) * 16 + n % 16  # [N, kd]
    out = torch.empty_like(d)
    out[:, dst.reshape(-1)] = d
    return out.view(torch.uint8).view(num_experts, n_dim, k_stored)


def _random_weights(dtype, num_experts, n, k):
    if dtype == torch.uint8:  # packed e2m1
        return torch.randint(0, 256, (num_experts, n, k // 2), dtype=torch.uint8)
    if dtype.is_floating_point and dtype.itemsize == 1:  # fp8: random bytes
        return torch.randint(0, 256, (num_experts, n, k), dtype=torch.uint8).view(dtype)
    return torch.randn(num_experts, n, k, dtype=dtype)


# Smallest whole-atom shapes per dtype, odd block counts, benchmark-like shapes,
# then K tails (not whole atom groups: the down-projection K of sycl-tla's
# k_tail_stress.in and a sub-atom K).
_SHAPES = [
    (1, 16, 32),
    (2, 32, 64),
    (3, 48, 96),
    (2, 256, 512),
    (1, 1536, 256),
    (1, 16, 16),
    (2, 32, 80),
    (3, 48, 176),
    (2, 256, 288),
]
_SHAPES_MXFP4 = [
    (1, 16, 64),
    (2, 32, 128),
    (3, 48, 192),
    (1, 256, 1280),
    (1, 512, 3584),
    (1, 16, 16),
    (2, 32, 80),
    (3, 48, 160),
    (2, 256, 288),
    (1, 64, 352),
]


def _packed_shape(dtype, num_experts, n, k):
    """[E, N, padded K] (padded K/2 for 4-bit) of the packed image."""
    if dtype == torch.uint8:
        return (num_experts, n, -(-k // 64) * 32)
    group_k = 64 if dtype.itemsize == 1 else 32
    return (num_experts, n, -(-k // group_k) * group_k)


class TestPrepackMoeWeights:
    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8_e4m3"]
    )
    @pytest.mark.parametrize("num_experts,n,k", _SHAPES)
    def test_matches_prepack_b_kn(self, dtype, num_experts, n, k):
        torch.manual_seed(0)
        b = _random_weights(dtype, num_experts, n, k)
        packed = prepack_moe_weights_xe3(b)
        assert packed.shape == _packed_shape(dtype, num_experts, n, k)
        assert packed.dtype == b.dtype
        assert packed.is_contiguous() and packed.data_ptr() != b.data_ptr()
        ref = _reference_prepack_kn(b)
        assert torch.equal(packed.view(torch.uint8), ref.view(torch.uint8))

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_matches_prepack_mxfp4_b(self, num_experts, n, k):
        torch.manual_seed(0)
        b = _random_weights(torch.uint8, num_experts, n, k)
        packed = prepack_moe_weights_xe3(b)
        assert packed.shape == _packed_shape(torch.uint8, num_experts, n, k)
        assert packed.dtype == torch.uint8
        assert torch.equal(packed, _reference_prepack_mxfp4(b))

    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float8_e4m3fn, torch.uint8],
        ids=["bf16", "fp8_e4m3", "mxfp4"],
    )
    def test_is_a_per_expert_permutation(self, dtype):
        # Every expert's bytes are preserved (only reordered), and no byte
        # crosses an expert boundary: the expert stride is unchanged.
        torch.manual_seed(0)
        b = _random_weights(dtype, 3, 64, 256)
        packed = prepack_moe_weights_xe3(b)
        for e in range(3):
            src = b[e].contiguous().view(torch.uint8).reshape(-1)
            dst = packed[e].contiguous().view(torch.uint8).reshape(-1)
            assert torch.equal(src.sort().values, dst.sort().values)
        assert not torch.equal(packed.view(torch.uint8), b.view(torch.uint8))

    def test_works_on_a_non_contiguous_input(self):
        torch.manual_seed(0)
        w_kn = torch.randn(2, 64, 32, dtype=torch.bfloat16)  # [E, K, N]
        b = w_kn.transpose(1, 2)  # [E, N, K] view
        assert torch.equal(
            prepack_moe_weights_xe3(b), prepack_moe_weights_xe3(b.contiguous())
        )

    @pytest.mark.parametrize(
        "dtype,n,k",
        [
            (torch.bfloat16, 24, 32),  # N not a multiple of 16
            (torch.uint8, 8, 64),
            (torch.bfloat16, 16, 0),  # no K
        ],
        ids=["bf16_n_not_16", "mxfp4_n_not_16", "bf16_k_0"],
    )
    def test_rejects_unsupported_shapes(self, dtype, n, k):
        b = _random_weights(dtype, 1, n, k)
        bits = 4 if dtype == torch.uint8 else dtype.itemsize * 8
        assert not prepack_shape_supported_xe3(bits, n, k)
        with pytest.raises(ValueError, match="N % 16 == 0 and K > 0"):
            prepack_moe_weights_xe3(b)

    @pytest.mark.parametrize(
        "bits,k,padded",
        [
            (16, 16, 32),
            (16, 32, 32),
            (16, 80, 96),
            (8, 80, 128),
            (8, 288, 320),
            (4, 16, 64),
            (4, 80, 128),
            (4, 288, 320),
            (4, 3584, 3584),
        ],
    )
    def test_padded_k(self, bits, k, padded):
        # cute::XeVnniPack::padded_k: whole groups of 64 K (4-bit, fp8) or 32 K (bf16).
        assert prepack_shape_supported_xe3(bits, 16, k)
        assert prepacked_k_xe3(bits, k) == padded

    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float8_e4m3fn, torch.uint8],
        ids=["bf16", "fp8_e4m3", "mxfp4"],
    )
    def test_k_tail_pads_with_zeros(self, dtype):
        # The image of a K tail equals the image of B zero-padded to whole atom
        # groups, so the kernel's last K group multiplies zeros past K.
        torch.manual_seed(0)
        b = _random_weights(dtype, 2, 32, 80)
        raw = b.view(torch.int16 if dtype == torch.bfloat16 else torch.uint8)
        padded = _zero_pad_k(raw, 32).view(b.dtype)  # 32 stored entries: 64 K at 4 bit
        assert torch.equal(
            prepack_moe_weights_xe3(b).view(torch.uint8),
            prepack_moe_weights_xe3(padded).view(torch.uint8),
        )

    def test_rejects_wrong_rank_and_dtype(self):
        with pytest.raises(ValueError, match="3D"):
            prepack_moe_weights_xe3(torch.zeros(16, 32, dtype=torch.bfloat16))
        with pytest.raises(TypeError):
            prepack_moe_weights_xe3(torch.zeros(1, 16, 32, dtype=torch.float32))

    @pytest.mark.parametrize(
        "b_dtype,activation_dtype",
        [
            (torch.uint8, torch.bfloat16),
            (torch.bfloat16, torch.float8_e4m3fn),
            (torch.float8_e4m3fn, torch.uint8),
            (torch.float8_e4m3fn, torch.int8),
        ],
        ids=["e2m1_bf16", "bf16_e4m3", "e4m3_e2m1", "e4m3_int8"],
    )
    def test_rejects_unsupported_activation_dtype(self, b_dtype, activation_dtype):
        b = _random_weights(b_dtype, 1, 16, 64)
        with pytest.raises(ValueError, match="no Xe3 moe_gemm kernel"):
            prepack_moe_weights_xe3(b, activation_dtype=activation_dtype)

    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float8_e4m3fn, torch.uint8],
        ids=["bf16", "fp8_e4m3", "mxfp4"],
    )
    def test_own_activation_dtype_is_the_default_pack(self, dtype):
        b = _random_weights(dtype, 2, 32, 128)
        assert torch.equal(
            prepack_moe_weights_xe3(b, activation_dtype=dtype).view(torch.uint8),
            prepack_moe_weights_xe3(b).view(torch.uint8),
        )

    def test_geometry_matches_sycl_tla_defaults(self):
        # kPack = 32/bits, kKAtom = 256/bits, bf16 / fp8 atom group 2 (moe_inputs.hpp).
        assert XE3_PREPACK_ATOM_GROUP_BF16 == 2
        assert prepack_geometry_xe3(4) == (8, 64, 1)
        assert prepack_geometry_xe3(8) == (4, 32, 2)
        assert prepack_geometry_xe3(16) == (2, 16, 2)


# e2m1 decode table, nibble -> float (sign, 2 exponent bits, 1 mantissa bit).
_E2M1_VALUES = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def _decode_w4a8_dwords(placed):
    """The W4A8 kernel's in-register e2m1 -> e4m3 conversion over placed int32
    dwords, decoded: [..., 8] float, K 0..7 of each dword. Byte i yields K i as
    byte & 0x9C and K 4 + i as ((byte << 2) & 0x8C) | ((byte >> 2) & 0x10)
    (cute::Xe_Dequantize_B<float_e2m1_t, float_e4m3_t>::convert); each e4m3
    image reads as the e2m1 value times 2^-6."""
    by = placed.contiguous().view(torch.uint8).view(*placed.shape, 4).to(torch.int32)
    lo = by & 0x9C
    hi = ((by << 2) & 0x8C) | ((by >> 2) & 0x10)
    image = torch.cat((lo, hi), dim=-1).to(torch.uint8)
    return image.view(torch.float8_e4m3fn).float()


def _nibbles(dwords):
    """[..., 8] e2m1 values of int32 dwords, K 0..7 in nibbles 0..7."""
    x = dwords.to(torch.int64) & 0xFFFFFFFF
    idx = torch.stack([(x >> (4 * j)) & 0xF for j in range(8)], dim=-1)
    return _E2M1_VALUES[idx]


def _gate_up_rows(n):
    """The b row of every packed gate/up row: gate block j, then up block j."""
    return [
        h * n // 2 + 16 * j + nl
        for j in range(n // 32)
        for h in range(2)
        for nl in range(16)
    ]


class TestPrepackMoeGateUpWeights:
    """prepack_moe_weights_xe3(gate_up=True) = the plain pack of b's rows reordered
    gate block 0, up block 0, gate block 1, ..."""

    @pytest.mark.parametrize(
        "dtype",
        [torch.bfloat16, torch.float8_e4m3fn, torch.uint8],
        ids=["bf16", "fp8_e4m3", "mxfp4"],
    )
    def test_is_the_plain_pack_of_interleaved_rows(self, dtype):
        torch.manual_seed(0)
        b = _random_weights(dtype, 2, 96, 64)
        # Rows gathered on bytes: CPU fp8 has no index kernel.
        expected = prepack_moe_weights_xe3(
            b.view(torch.uint8)[:, _gate_up_rows(96)].view(dtype)
        )
        assert torch.equal(
            prepack_moe_weights_xe3(b, gate_up=True).view(torch.uint8),
            expected.view(torch.uint8),
        )

    def test_rejects_n_not_whole_block_pairs(self):
        with pytest.raises(ValueError, match="N % 32 == 0"):
            prepack_moe_weights_xe3(
                torch.zeros(1, 48, 32, dtype=torch.bfloat16), gate_up=True
            )


class TestGateUpScaleInterleaveMatchesWeightInterleave:
    """pack_moe_scales_xe3(gate_up=True)'s B scale N-row interleave must be the
    same permutation prepack_moe_weights_xe3(gate_up=True) applies to the weight's N
    rows -- both call deepklox.moe_weights._interleave_gate_up, the one helper
    this interleave is defined in."""

    def test_interleave_gate_up_matches_weight_row_order(self):
        # _gate_up_rows(n) is the independent reference TestPrepackMoeGateUpWeights
        # already checks prepack_moe_weights_xe3(gate_up=True)'s weight row order
        # against; _interleave_gate_up must permute any [E, N, *] tensor's N
        # rows the same way regardless of what the trailing axis holds (K for a
        # weight, scale_k_logical for a B scale).
        n = 64
        tagged = torch.arange(n).reshape(1, n, 1).expand(1, n, 3).clone()
        interleaved = _interleave_gate_up(tagged)
        assert interleaved[0, :, 0].tolist() == _gate_up_rows(n)

    def test_pack_moe_scales_xe3_gate_up_matches_pre_interleaved_weight_order(self):
        torch.manual_seed(0)
        num_experts, n, k, group_k = 2, 64, 128, 32
        scale_k = k // group_k
        total_m = 8
        m_counts = torch.tensor(
            [total_m // num_experts] * num_experts, dtype=torch.int32
        )

        a_scale = torch.randint(0, 256, (total_m, scale_k), dtype=torch.uint8).view(
            torch.float8_e8m0fnu
        )
        b_scale = torch.randint(
            0, 256, (num_experts, n, scale_k), dtype=torch.uint8
        ).view(torch.float8_e8m0fnu)

        # gate_up=True interleaving b_scale's N rows inside the pack must equal
        # pre-interleaving it with the same helper the weight path uses, then
        # packing plain (gate_up=False): the row permutation is the only thing
        # gate_up changes here.
        _, packed_gate_up = pack_moe_scales_xe3(
            a_scale, b_scale, m_counts, n, k, num_experts, is_tensor=False, gate_up=True
        )
        _, packed_pre_interleaved = pack_moe_scales_xe3(
            a_scale,
            _interleave_gate_up(b_scale),
            m_counts,
            n,
            k,
            num_experts,
            is_tensor=False,
        )
        assert torch.equal(
            packed_gate_up.view(torch.uint8), packed_pre_interleaved.view(torch.uint8)
        )


class TestPrepackMoeWeightsW4A8:
    """W4A8 weights (e2m1 for e4m3 activations): the mxfp4 dword permutation,
    then the bit placement the kernel's in-register conversion expects. Checked
    against the conversion itself, not against a copy of the placement: every
    placed value must decode to its e2m1 value times 2^-6 (exact for all 16)."""

    def test_placement_is_exact_for_every_value_pair(self):
        # Byte i holds K i and K 4 + i: all 16 x 16 pairs in every byte slot.
        lo = torch.arange(16).repeat_interleave(16)
        hi = torch.arange(16).repeat(16)
        x = torch.zeros(256, dtype=torch.int64)
        for i in range(4):
            x |= (lo << (4 * i)) | (hi << (4 * (4 + i)))
        dwords = torch.where(x >= 1 << 31, x - (1 << 32), x).to(torch.int32)
        decoded = _decode_w4a8_dwords(_place_e2m1_for_e4m3(dwords))
        expected = _nibbles(dwords) * 2.0**-6
        assert torch.equal(decoded, expected)
        assert torch.equal(decoded.signbit(), expected.signbit())  # -0 stays -0

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_is_the_mxfp4_pack_then_placed(self, num_experts, n, k):
        torch.manual_seed(0)
        b = _random_weights(torch.uint8, num_experts, n, k)
        packed = prepack_moe_weights_xe3(b, activation_dtype=torch.float8_e4m3fn)
        assert packed.shape == _packed_shape(torch.uint8, num_experts, n, k)
        assert packed.dtype == torch.uint8
        plain = _reference_prepack_mxfp4(b).view(torch.int32)
        decoded = _decode_w4a8_dwords(packed.view(torch.int32))
        assert torch.equal(decoded, _nibbles(plain) * 2.0**-6)


def _decode_int4_int8_dwords(placed):
    """The INT4 x INT8 kernel's in-register s4 -> s8 conversion over placed int32
    dwords, decoded: [..., 8] float, K 0..7 of each dword. Byte i yields K i as
    (byte << 4) & 0xF0 and K 4 + i as byte & 0xF0, read as int8, times the
    AccumulatorScale 1/16 (cute::Xe_Dequantize_B<int4b_t, int8_t>::convert)."""
    by = placed.contiguous().view(torch.uint8).view(*placed.shape, 4).to(torch.int32)
    image = torch.cat(((by << 4) & 0xF0, by & 0xF0), dim=-1).to(torch.uint8)
    return image.view(torch.int8).float() / 16


def _s4_nibbles(dwords):
    """[..., 8] s4 values (two's complement) of int32 dwords, K 0..7 in nibbles 0..7."""
    x = dwords.to(torch.int64) & 0xFFFFFFFF
    idx = torch.stack([(x >> (4 * j)) & 0xF for j in range(8)], dim=-1)
    return torch.where(idx >= 8, idx - 16, idx).float()


class TestPrepackMoeWeightsInt4Int8:
    """INT4 x INT8 weights (s4 for int8 activations): the mxfp4 dword permutation,
    then the placement the kernel's in-register s4 -> s8 conversion expects,
    checked against that conversion: every placed value decodes to its s4 value."""

    def test_placement_is_exact_for_every_value_pair(self):
        lo = torch.arange(16).repeat_interleave(16)
        hi = torch.arange(16).repeat(16)
        x = torch.zeros(256, dtype=torch.int64)
        for i in range(4):
            x |= (lo << (4 * i)) | (hi << (4 * (4 + i)))
        dwords = torch.where(x >= 1 << 31, x - (1 << 32), x).to(torch.int32)
        decoded = _decode_int4_int8_dwords(_place_int4_for_int8(dwords))
        assert torch.equal(decoded, _s4_nibbles(dwords))

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_is_the_mxfp4_pack_then_placed(self, num_experts, n, k):
        torch.manual_seed(0)
        b = _random_weights(torch.uint8, num_experts, n, k)
        packed = prepack_moe_weights_xe3(b, activation_dtype=torch.int8)
        assert packed.shape == _packed_shape(torch.uint8, num_experts, n, k)
        assert packed.dtype == torch.uint8
        plain = _reference_prepack_mxfp4(b).view(torch.int32)
        decoded = _decode_int4_int8_dwords(packed.view(torch.int32))
        assert torch.equal(decoded, _s4_nibbles(plain))

    def test_differs_from_the_w4a8_image(self):
        torch.manual_seed(0)
        b = _random_weights(torch.uint8, 1, 16, 64)
        assert not torch.equal(
            prepack_moe_weights_xe3(b, activation_dtype=torch.int8),
            prepack_moe_weights_xe3(b, activation_dtype=torch.float8_e4m3fn),
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def _xe3_device_pack_available():
    if not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return False
    from .mha_test_utils import is_xe3

    return is_xe3() and _device_prepack() is not None


@pytest.mark.skipif(
    not _xe3_device_pack_available(),
    reason="needs an Xe3 XPU and a _C built with moe_prepack_b",
)
class TestPrepackMoeWeightsOnDevice:
    """On an XPU tensor prepack_moe_weights_xe3 runs the kernel's own device
    pack (deepklox::moe::prepack_b -> cute::xe_vnni_pack); it must equal the
    torch permutation byte for byte, for every dtype and shape."""

    @staticmethod
    def _check(b_cpu):
        expected = _prepack_moe_weights_torch(b_cpu)
        packed = prepack_moe_weights_xe3(b_cpu.to("xpu"))
        assert packed.device.type == "xpu"
        assert packed.shape == expected.shape and packed.dtype == b_cpu.dtype
        got = packed.cpu().view(torch.uint8)
        want = expected.view(torch.uint8)
        mismatches = int((got != want).sum())
        print(
            f"[deepklox prepack device] dtype={b_cpu.dtype} shape={tuple(b_cpu.shape)} "
            f"bytes={want.numel()} mismatches={mismatches}"
        )
        assert mismatches == 0

    @pytest.mark.parametrize(
        "dtype", [torch.bfloat16, torch.float16, torch.float8_e4m3fn]
    )
    @pytest.mark.parametrize("num_experts,n,k", _SHAPES)
    def test_matches_torch_pack(self, dtype, num_experts, n, k):
        torch.manual_seed(num_experts * 131 + n + k)
        self._check(_random_weights(dtype, num_experts, n, k))

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_matches_torch_pack_mxfp4(self, num_experts, n, k):
        torch.manual_seed(num_experts * 137 + n + k)
        self._check(_random_weights(torch.uint8, num_experts, n, k))

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_matches_torch_pack_w4a8(self, num_experts, n, k):
        torch.manual_seed(num_experts * 139 + n + k)
        b_cpu = _random_weights(torch.uint8, num_experts, n, k)
        expected = _prepack_moe_weights_torch(b_cpu, torch.float8_e4m3fn)
        packed = prepack_moe_weights_xe3(
            b_cpu.to("xpu"), activation_dtype=torch.float8_e4m3fn
        )
        assert packed.device.type == "xpu"
        assert torch.equal(packed.cpu(), expected)

    @pytest.mark.parametrize("num_experts,n,k", _SHAPES_MXFP4)
    def test_matches_torch_pack_int4_int8(self, num_experts, n, k):
        torch.manual_seed(num_experts * 149 + n + k)
        b_cpu = _random_weights(torch.uint8, num_experts, n, k)
        expected = _prepack_moe_weights_torch(b_cpu, torch.int8)
        packed = prepack_moe_weights_xe3(b_cpu.to("xpu"), activation_dtype=torch.int8)
        assert packed.device.type == "xpu"
        assert torch.equal(packed.cpu(), expected)

    @pytest.mark.parametrize(
        "dtype,activation_dtype",
        [
            (torch.bfloat16, None),
            (torch.float8_e4m3fn, None),
            (torch.uint8, None),
            (torch.uint8, torch.float8_e4m3fn),
            (torch.uint8, torch.int8),
        ],
        ids=["bf16", "fp8_e4m3", "mxfp4", "w4a8", "int4_int8"],
    )
    def test_gate_up_matches_torch_pack(self, dtype, activation_dtype):
        torch.manual_seed(1)
        b_cpu = _random_weights(dtype, 2, 96, 64)
        packed = prepack_moe_weights_xe3(
            b_cpu.to("xpu"), activation_dtype, gate_up=True
        )
        assert packed.device.type == "xpu"
        assert torch.equal(
            packed.cpu().view(torch.uint8),
            prepack_moe_weights_xe3(b_cpu, activation_dtype, gate_up=True).view(
                torch.uint8
            ),
        )

    def test_many_experts(self):
        torch.manual_seed(7)
        self._check(_random_weights(torch.uint8, 64, 512, 2048))
        self._check(_random_weights(torch.bfloat16, 16, 1024, 512))

    def test_uses_the_device_pack(self):
        b = _random_weights(torch.bfloat16, 1, 16, 32).to("xpu")
        assert _device_prepack() is not None
        assert prepack_moe_weights_xe3(b).device.type == "xpu"

    def test_rejects_oversized_view_uncopied(self):
        # A 1-element expand view, 2^31 bytes if made contiguous: the backend's
        # block-2D height check must reject it before any copy.
        b = torch.empty(1, 1, 1, device="xpu", dtype=torch.bfloat16).expand(
            1, 65536, 16384
        )
        with pytest.raises(
            RuntimeError, match="33554432 rows per expert, above the block-2D height"
        ):
            prepack_moe_weights_xe3(b)
