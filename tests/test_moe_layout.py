# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 Intel Corporation, All rights reserved.
"""Unit tests for the shared tag-based MoE weight/scale layout contract API."""

import pathlib
import re

import pytest
import torch

from deepklox.megamoe_interface import _grouped_gemm_b_image
from deepklox.moe_layout import (
    LAYOUT_REGISTRY_VERSION,
    LayoutPair,
    LayoutTag,
    TaggedTensor,
    TileGeometry,
    choose_layout,
    convert_weight_scale_layout,
    describe_layout,
    layout_geometry,
    layout_shape,
    query_supported_layouts,
    standard_layout,
)
from deepklox.moe_scales import pack_moe_scales_xe3
from deepklox.moe_weights import prepack_moe_weights_xe3, prepacked_k_xe3

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_cpp_header_in_lockstep_with_python():
    header = (_REPO_ROOT / "csrc" / "moe_layout.h").read_text()

    ver_match = re.search(r'kLayoutRegistryVersion\s*=\s*"([^"]+)"', header)
    assert ver_match is not None
    assert ver_match.group(1) == LAYOUT_REGISTRY_VERSION

    enum_block = re.search(
        r"enum class LayoutTag\s*:\s*int64_t\s*\{(.*?)\};", header, re.DOTALL
    )
    assert enum_block is not None
    enum_body = re.sub(r"//.*", "", enum_block.group(1))
    cpp_tags = {
        name: int(val)
        for name, val in re.findall(r"(\w+)\s*=\s*(\d+)", enum_body)
    }
    py_tags = {tag.name: int(tag) for tag in LayoutTag}
    assert cpp_tags == py_tags


def test_standard_layout_and_describe_layout():
    for name in ("NONE", "ENK", "EKN", "ENG", "EGN", "E"):
        tag = standard_layout(name)
        assert isinstance(tag, int)
        assert describe_layout(tag) == name

    # Tiled layouts cannot be constructed via standard_layout.
    for tiled in (
        "EKN_8R16C",
        "EKN_8R16C_K2",
        "EKN_8R16C_FP4_TO_E4M3",
        "EKN_8R16C_S4_TO_S8",
        "EGN_PAD64",
        "UNKNOWN",
    ):
        with pytest.raises(ValueError):
            standard_layout(tiled)

    for tag in LayoutTag:
        assert describe_layout(int(tag)) == tag.name

    with pytest.raises(ValueError):
        describe_layout(9999)


def test_layout_geometry():
    assert layout_geometry(LayoutTag.ENK) == TileGeometry(0, 0, 0, 0, 1)
    assert layout_geometry(LayoutTag.EKN_8R16C) == TileGeometry(4, 8, 16, 1, 1)
    assert layout_geometry(LayoutTag.EKN_8R16C_K2) == TileGeometry(4, 8, 16, 2, 1)
    assert layout_geometry(LayoutTag.EKN_8R16C_FP4_TO_E4M3) == TileGeometry(
        4, 8, 16, 1, 1
    )
    assert layout_geometry(LayoutTag.EKN_8R16C_S4_TO_S8) == TileGeometry(
        4, 8, 16, 1, 1
    )
    assert layout_geometry(LayoutTag.EGN_PAD64) == TileGeometry(0, 0, 0, 0, 64)


def test_layout_shape_standard_and_scale():
    assert layout_shape(LayoutTag.ENK, (4, 64, 128)) == (4, 64, 128)
    assert layout_shape(LayoutTag.EKN, (4, 64, 128)) == (4, 64, 128)
    assert layout_shape(LayoutTag.ENG, (4, 64, 8)) == (4, 64, 8)
    assert layout_shape(LayoutTag.EGN, (4, 64, 8)) == (4, 64, 8)
    assert layout_shape(LayoutTag.E, (4,)) == (4,)
    assert layout_shape(LayoutTag.EGN_PAD64, (4, 32, 8)) == (4, 64, 8)
    assert layout_shape(LayoutTag.EGN_PAD64, (4, 65, 8)) == (4, 128, 8)
    assert layout_shape(LayoutTag.EGN_PAD64, (4,)) == (4, 64, 2)


def test_layout_shape_tiled_matches_prepacked_k():
    # BF16 EKN_8R16C_K2: K padded to 32
    assert layout_shape(
        LayoutTag.EKN_8R16C_K2, (2, 64, 48), dtype=torch.bfloat16
    ) == (2, 64, prepacked_k_xe3(16, 48))
    # FP8 EKN_8R16C: K padded to 32; EKN_8R16C_K2: K padded to 64
    assert layout_shape(
        LayoutTag.EKN_8R16C, (2, 64, 48), dtype=torch.float8_e4m3fn
    ) == (2, 64, prepacked_k_xe3(8, 48))
    assert layout_shape(
        LayoutTag.EKN_8R16C_K2, (2, 64, 48), dtype=torch.float8_e4m3fn
    ) == (2, 64, 64)
    # 4-bit (uint8, K_stored = K // 2) EKN_8R16C: K_stored padded to 32 (K=64)
    assert layout_shape(
        LayoutTag.EKN_8R16C, (2, 64, 40), dtype=torch.uint8
    ) == (2, 64, prepacked_k_xe3(4, 80) // 2)
    assert layout_shape(
        LayoutTag.EKN_8R16C_FP4_TO_E4M3, (2, 64, 40), dtype=torch.uint8
    ) == (2, 64, 64)
    assert layout_shape(
        LayoutTag.EKN_8R16C_S4_TO_S8, (2, 64, 40), dtype=torch.int8
    ) == (2, 64, 64)
    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_x2 is not None:
        assert layout_shape(
            LayoutTag.EKN_8R16C, (2, 64, 40), dtype=fp4_x2
        ) == (2, 64, 64)
        assert layout_shape(
            LayoutTag.EKN_8R16C_FP4_TO_E4M3, (2, 64, 40), dtype=fp4_x2
        ) == (2, 64, 64)


def test_layout_shape_errors():
    with pytest.raises(ValueError):
        layout_shape(LayoutTag.NONE, (2, 64, 64))
    with pytest.raises(ValueError):
        layout_shape(LayoutTag.EKN_8R16C, (2, 64, 64))  # missing dtype
    with pytest.raises(ValueError):
        layout_shape(LayoutTag.EKN_8R16C, (2, 24, 64), dtype=torch.bfloat16)  # N % 16 != 0
    with pytest.raises(ValueError):
        layout_shape(
            LayoutTag.EKN_8R16C_FP4_TO_E4M3, (2, 64, 64), dtype=torch.float8_e4m3fn
        )
    with pytest.raises(ValueError):
        layout_shape(LayoutTag.E, (2, 64))


def test_choose_layout():
    p1 = LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.ENG))
    p2 = LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN))
    p3 = LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64))

    assert choose_layout([]) is None
    assert choose_layout([[p1, p2]]) == p1
    assert choose_layout([[p1, p2], [p2, p3]]) == p2
    assert choose_layout([[p1, p2], [p2, p1]]) == p1  # primary order wins
    assert choose_layout([[p1], [p3]]) is None


def test_query_supported_layouts_moe_gemm_and_megamoe():
    # Non-xe3p arch returns empty
    assert (
        query_supported_layouts(
            "moe_gemm", "xe3", 8, 128, 128, 0, 0, torch.bfloat16, torch.bfloat16, None
        )
        == []
    )

    # BF16: compatible between moe_gemm and megamoe_decode
    mg_bf16 = query_supported_layouts(
        "moe_gemm", "xe3p", 8, 128, 128, 0, 0, torch.bfloat16, torch.bfloat16, None
    )
    mm_bf16 = query_supported_layouts(
        "megamoe_decode",
        "xe3p",
        8,
        128,
        128,
        0,
        0,
        torch.bfloat16,
        torch.bfloat16,
        None,
    )
    expected_bf16 = LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE))
    assert mg_bf16 == [expected_bf16]
    assert mm_bf16 == [expected_bf16]
    assert choose_layout([mm_bf16, mg_bf16]) == expected_bf16

    # FP8 variants for moe_gemm: two-atom weights, E8M0 scales padded
    expected_fp8 = [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.EGN_PAD64))]
    assert (
        query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            128,
            128,
            0,
            0,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
        )
        == expected_fp8
    )
    assert (
        query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            128,
            128,
            1,
            32,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float8_e8m0fnu,
        )
        == expected_fp8
    )
    assert (
        query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            128,
            128,
            0,
            0,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float32,
        )
        == [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.E))]
    )
    assert (
        query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            128,
            128,
            128,
            128,
            torch.float8_e4m3fn,
            torch.float8_e4m3fn,
            torch.float32,
        )
        == [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.ENG))]
    )

    # MXFP4: moe_gemm (EGN_PAD64) vs megamoe_decode (ENG/EGN) -> scale conflict caught
    mg_mx4 = query_supported_layouts(
        "moe_gemm",
        "xe3p",
        8,
        128,
        128,
        1,
        32,
        torch.uint8,
        torch.uint8,
        torch.float8_e8m0fnu,
    )
    mm_mx4 = query_supported_layouts(
        "megamoe_decode",
        "xe3p",
        8,
        128,
        128,
        1,
        32,
        torch.uint8,
        torch.uint8,
        torch.float8_e8m0fnu,
    )
    assert mg_mx4 == [LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64))]
    assert mm_mx4 == [
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.ENG)),
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN)),
    ]
    assert choose_layout([mm_mx4, mg_mx4]) is None

    # W4A8 and INT4 x INT8 for moe_gemm
    assert query_supported_layouts(
        "moe_gemm",
        "xe3p",
        8,
        128,
        128,
        1,
        32,
        torch.float8_e4m3fn,
        torch.uint8,
        torch.float8_e8m0fnu,
    ) == [LayoutPair(int(LayoutTag.EKN_8R16C_FP4_TO_E4M3), int(LayoutTag.EGN_PAD64))]

    assert query_supported_layouts(
        "moe_gemm",
        "xe3p",
        8,
        128,
        128,
        1,
        0,
        torch.int8,
        torch.uint8,
        torch.float32,
    ) == [LayoutPair(int(LayoutTag.EKN_8R16C_S4_TO_S8), int(LayoutTag.EGN_PAD64))]

    # INT4 x INT8 K > 131071 exceeds int32 accumulator bound
    assert (
        query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            131072,
            128,
            1,
            0,
            torch.int8,
            torch.uint8,
            torch.float32,
        )
        == []
    )

    # MXFP8 for megamoe_decode
    assert query_supported_layouts(
        "megamoe_decode",
        "xe3p",
        8,
        128,
        128,
        1,
        32,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e8m0fnu,
    ) == [
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.EGN)),
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.ENG)),
    ]

    # float4_e2m1fn_x2 accepted alongside uint8 for MXFP4 / W4A8
    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_x2 is not None:
        assert query_supported_layouts(
            "moe_gemm", "xe3p", 8, 128, 128, 1, 32, fp4_x2, fp4_x2, torch.float8_e8m0fnu
        ) == [LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64))]
        assert query_supported_layouts(
            "moe_gemm",
            "xe3p",
            8,
            128,
            128,
            1,
            32,
            torch.float8_e4m3fn,
            fp4_x2,
            torch.float8_e8m0fnu,
        ) == [
            LayoutPair(
                int(LayoutTag.EKN_8R16C_FP4_TO_E4M3), int(LayoutTag.EGN_PAD64)
            )
        ]
        assert query_supported_layouts(
            "megamoe_decode",
            "xe3p",
            8,
            128,
            128,
            1,
            32,
            fp4_x2,
            fp4_x2,
            torch.float8_e8m0fnu,
        ) == [
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.ENG)),
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN)),
        ]


def test_convert_weight_scale_layout_standard():
    w = torch.arange(2 * 32 * 48, dtype=torch.int16).view(2, 32, 48).view(torch.bfloat16)
    s = torch.arange(2 * 32 * 4, dtype=torch.uint8).view(2, 32, 4).view(torch.float8_e8m0fnu)

    src = LayoutPair(standard_layout("ENK"), standard_layout("ENG"))
    dst_same = LayoutPair(standard_layout("ENK"), standard_layout("ENG"))
    tw, ts = convert_weight_scale_layout(w, s, src, dst_same)
    assert tw.layout == int(LayoutTag.ENK)
    assert ts is not None and ts.layout == int(LayoutTag.ENG)
    assert tw.data.data_ptr() != w.data_ptr()
    assert ts.data.data_ptr() != s.data_ptr()
    assert torch.equal(tw.data.view(torch.int16), w.view(torch.int16))
    assert torch.equal(ts.data.view(torch.uint8), s.view(torch.uint8))

    dst_t = LayoutPair(standard_layout("EKN"), standard_layout("EGN"))
    tw_t, ts_t = convert_weight_scale_layout(w, s, src, dst_t)
    assert tw_t.data.is_contiguous()
    assert tw_t.data.shape == layout_shape(LayoutTag.EKN, w.shape) == w.shape
    assert ts_t is not None and ts_t.data.is_contiguous()
    assert ts_t.data.shape == layout_shape(LayoutTag.EGN, s.shape) == s.shape
    assert torch.equal(
        tw_t.data.view(torch.int16).reshape(-1),
        w.transpose(1, 2).contiguous().view(torch.int16).reshape(-1),
    )
    assert torch.equal(
        ts_t.data.view(torch.uint8).reshape(-1),
        s.view(torch.uint8).transpose(1, 2).contiguous().reshape(-1),
    )

    # Round-trip EKN/EGN back to ENK/ENG
    tw_rt, ts_rt = convert_weight_scale_layout(tw_t.data, ts_t.data, dst_t, src)
    assert torch.equal(tw_rt.data.view(torch.int16), w.view(torch.int16))
    assert ts_rt is not None
    assert torch.equal(ts_rt.data.view(torch.uint8), s.view(torch.uint8))

    # EKN -> EKN stays out-of-place without aliasing
    tw_ekn2, ts_egn2 = convert_weight_scale_layout(tw_t.data, ts_t.data, dst_t, dst_t)
    assert tw_ekn2.data.data_ptr() != tw_t.data.data_ptr()
    assert ts_egn2 is not None and ts_egn2.data.data_ptr() != ts_t.data.data_ptr()
    assert torch.equal(tw_ekn2.data.view(torch.int16), tw_t.data.view(torch.int16))

    # Singleton inner dim: transposes must still return independent storage
    w_s = torch.arange(2 * 64 * 1, dtype=torch.int16).view(2, 64, 1).view(torch.bfloat16)
    s_s = torch.arange(2 * 64 * 1, dtype=torch.uint8).view(2, 64, 1).view(torch.float8_e8m0fnu)
    tw_s1, ts_s1 = convert_weight_scale_layout(w_s, s_s, src, dst_t)
    assert tw_s1.data.data_ptr() != w_s.data_ptr()
    assert ts_s1 is not None and ts_s1.data.data_ptr() != s_s.data_ptr()
    tw_s2, ts_s2 = convert_weight_scale_layout(tw_s1.data, ts_s1.data, dst_t, src)
    assert tw_s2.data.data_ptr() != tw_s1.data.data_ptr()
    assert ts_s2 is not None and ts_s2.data.data_ptr() != ts_s1.data.data_ptr()
    _, ts_pad = convert_weight_scale_layout(
        w_s,
        s_s,
        src,
        LayoutPair(standard_layout("ENK"), int(LayoutTag.EGN_PAD64)),
    )
    assert ts_pad is not None and ts_pad.data.data_ptr() != s_s.data_ptr()


def test_convert_weight_scale_layout_tiled_matches_existing_packers():
    e, n, k = 2, 48, 80  # K non-multiple of 32/64 to exercise padding

    # BF16 -> EKN_8R16C_K2 (from both ENK and EKN)
    w_bf16 = torch.arange(e * n * k, dtype=torch.int16).view(e, n, k).view(torch.bfloat16)
    ref_bf16 = prepack_moe_weights_xe3(w_bf16)
    tw, ts = convert_weight_scale_layout(
        w_bf16,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE)),
    )
    assert ts is None
    assert tw.layout == int(LayoutTag.EKN_8R16C_K2)
    assert tw.data.shape == layout_shape(LayoutTag.EKN_8R16C_K2, w_bf16.shape, torch.bfloat16)
    assert torch.equal(tw.data.view(torch.int16), ref_bf16.view(torch.int16))

    # EKN input keeps logical shape (E, N, K) with physical [E, K, N] bytes
    w_bf16_ekn = w_bf16.transpose(1, 2).contiguous().view(e, n, k)
    tw_from_ekn, _ = convert_weight_scale_layout(
        w_bf16_ekn,
        None,
        LayoutPair(standard_layout("EKN"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE)),
    )
    assert torch.equal(tw_from_ekn.data.view(torch.int16), ref_bf16.view(torch.int16))

    # FP8 -> EKN_8R16C_K2 matches prepack_moe_weights_xe3 (two K atoms per group)
    w_fp8 = torch.arange(e * n * k, dtype=torch.uint8).view(e, n, k).view(torch.float8_e4m3fn)
    ref_fp8 = prepack_moe_weights_xe3(w_fp8)
    tw_fp8, _ = convert_weight_scale_layout(
        w_fp8,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE)),
    )
    assert tw_fp8.data.shape == layout_shape(
        LayoutTag.EKN_8R16C_K2, w_fp8.shape, torch.float8_e4m3fn
    )
    assert torch.equal(tw_fp8.data.view(torch.uint8), ref_fp8.view(torch.uint8))

    # FP8 -> EKN_8R16C: one K atom; byte (k // 32, n // 16, (k % 32) // 4, n % 16, k % 4)
    # is weight[n, k], zero past K
    tw_fp8_1, _ = convert_weight_scale_layout(
        w_fp8,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.NONE)),
    )
    assert tw_fp8_1.data.shape == layout_shape(
        LayoutTag.EKN_8R16C, w_fp8.shape, torch.float8_e4m3fn
    )
    k1 = tw_fp8_1.data.shape[2]
    got = tw_fp8_1.data.view(torch.uint8).reshape(e, k1 // 32, n // 16, 8, 16, 4)
    src = w_fp8.view(torch.uint8)
    for kk in range(k1):
        for nn in range(n):
            want = src[:, nn, kk] if kk < k else torch.zeros(e, dtype=torch.uint8)
            assert torch.equal(
                got[:, kk // 32, nn // 16, (kk % 32) // 4, nn % 16, kk % 4], want
            ), (kk, nn)

    # FP8 -> EKN_8R16C_K2 matches megamoe _grouped_gemm_b_image
    w_fp8_64 = torch.arange(e * 64 * 128, dtype=torch.uint8).view(e, 64, 128).view(torch.float8_e4m3fn)
    tw_fp8_k2, _ = convert_weight_scale_layout(
        w_fp8_64,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE)),
    )
    assert tw_fp8_k2.data.shape == layout_shape(
        LayoutTag.EKN_8R16C_K2, w_fp8_64.shape, torch.float8_e4m3fn
    )
    ref_mm = torch.stack(
        [_grouped_gemm_b_image(w_fp8_64[i]).view(torch.uint8).reshape(-1) for i in range(e)]
    )
    assert torch.equal(tw_fp8_k2.data.view(torch.uint8).reshape(e, -1), ref_mm)

    # 4-bit MXFP4, W4A8, INT4xINT8
    w_4b = torch.arange(e * n * (k // 2), dtype=torch.uint8).view(e, n, k // 2)
    tw_mx4, _ = convert_weight_scale_layout(
        w_4b,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.NONE)),
    )
    assert torch.equal(tw_mx4.data, prepack_moe_weights_xe3(w_4b))

    tw_w4a8, _ = convert_weight_scale_layout(
        w_4b,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_FP4_TO_E4M3), int(LayoutTag.NONE)),
    )
    assert torch.equal(
        tw_w4a8.data, prepack_moe_weights_xe3(w_4b, activation_dtype=torch.float8_e4m3fn)
    )

    w_s4 = w_4b.view(torch.int8)
    tw_s4, _ = convert_weight_scale_layout(
        w_s4,
        None,
        LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
        LayoutPair(int(LayoutTag.EKN_8R16C_S4_TO_S8), int(LayoutTag.NONE)),
    )
    assert tw_s4.data.dtype == torch.int8
    assert torch.equal(
        tw_s4.data.view(torch.uint8),
        prepack_moe_weights_xe3(w_4b, activation_dtype=torch.int8),
    )

    fp4_x2 = getattr(torch, "float4_e2m1fn_x2", None)
    if fp4_x2 is not None:
        w_fp4 = w_4b.view(fp4_x2)
        tw_fp4, _ = convert_weight_scale_layout(
            w_fp4,
            None,
            LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.NONE)),
        )
        assert tw_fp4.data.dtype == fp4_x2
        assert torch.equal(tw_fp4.data.view(torch.uint8), tw_mx4.data)

        tw_fp4_w4a8, _ = convert_weight_scale_layout(
            w_fp4,
            None,
            LayoutPair(standard_layout("ENK"), standard_layout("NONE")),
            LayoutPair(int(LayoutTag.EKN_8R16C_FP4_TO_E4M3), int(LayoutTag.NONE)),
        )
        assert tw_fp4_w4a8.data.dtype == fp4_x2
        assert torch.equal(tw_fp4_w4a8.data.view(torch.uint8), tw_w4a8.data)


def test_convert_scale_egn_pad64_matches_pack_moe_scales():
    e, n, k = 3, 48, 128
    g = k // 32
    w = torch.zeros(e, n, k, dtype=torch.float8_e4m3fn)
    a_scale = torch.ones(e, g, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    b_scale_eng = torch.arange(e * n * g, dtype=torch.uint8).view(e, n, g).view(torch.float8_e8m0fnu)
    m_counts = torch.ones(e, dtype=torch.int32)

    _, ref_b = pack_moe_scales_xe3(
        a_scale, b_scale_eng, m_counts, n, k, e, is_tensor=False, group_k=32, group_n=1
    )
    _, ts = convert_weight_scale_layout(
        w,
        b_scale_eng,
        LayoutPair(standard_layout("ENK"), standard_layout("ENG")),
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64)),
    )
    assert ts is not None
    assert ts.data.shape == layout_shape(LayoutTag.EGN_PAD64, b_scale_eng.shape)
    assert torch.equal(ts.data.view(torch.uint8).reshape(-1), ref_b.view(torch.uint8))

    # Per-expert scalar scale E -> EGN_PAD64 matches pack_moe_scales_xe3(is_tensor=True)
    a_scale_t = torch.ones(e, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    b_scale_e = torch.tensor([11, 22, 33], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    _, ref_b_t = pack_moe_scales_xe3(
        a_scale_t, b_scale_e, m_counts, n, k, e, is_tensor=True
    )
    _, ts_t = convert_weight_scale_layout(
        w,
        b_scale_e,
        LayoutPair(standard_layout("ENK"), standard_layout("E")),
        LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.EGN_PAD64)),
    )
    assert ts_t is not None
    assert ts_t.data.shape == layout_shape(LayoutTag.EGN_PAD64, b_scale_e.shape)
    assert torch.equal(ts_t.data.view(torch.uint8).reshape(-1), ref_b_t.view(torch.uint8))


def test_convert_weight_scale_layout_validation():
    w = torch.empty(2, 64, 64, dtype=torch.bfloat16)
    src = LayoutPair(standard_layout("ENK"), standard_layout("NONE"))
    dst = LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.NONE))

    # Non-standard src weight rejected
    with pytest.raises(ValueError):
        convert_weight_scale_layout(w, None, dst, dst)

    # Non-contiguous weight rejected
    with pytest.raises(ValueError):
        convert_weight_scale_layout(w.transpose(1, 2), None, src, dst)

    # Missing scale with non-NONE scale tag rejected
    with pytest.raises(ValueError):
        convert_weight_scale_layout(
            w,
            None,
            LayoutPair(standard_layout("ENK"), standard_layout("ENG")),
            dst,
        )

    # Unsupported BF16 -> EKN_8R16C rejected
    with pytest.raises(ValueError):
        convert_weight_scale_layout(
            w, None, src, LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.NONE))
        )

    # 4-bit EKN rejected
    w_4b = torch.empty(2, 64, 32, dtype=torch.uint8)
    with pytest.raises(ValueError):
        convert_weight_scale_layout(
            w_4b,
            None,
            LayoutPair(standard_layout("EKN"), standard_layout("NONE")),
            LayoutPair(int(LayoutTag.EKN_8R16C), int(LayoutTag.NONE)),
        )

    # Expert count mismatch rejected
    s_bad = torch.empty(3, 64, 2, dtype=torch.float32)
    with pytest.raises(ValueError):
        convert_weight_scale_layout(
            w,
            s_bad,
            LayoutPair(standard_layout("ENK"), standard_layout("ENG")),
            LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.EGN)),
        )

    # TaggedTensor sanity check
    tt = TaggedTensor(w, standard_layout("ENK"))
    assert tt.data is w and tt.layout == int(LayoutTag.ENK)


def _has_xe3p_op(op_name: str) -> bool:
    if not torch.xpu.is_available():
        return False
    try:
        from deepklox import _C
    except ImportError:
        return False
    return bool(hasattr(_C, "is_xe3p") and _C.is_xe3p() and hasattr(_C, op_name))


@pytest.mark.skipif(
    not _has_xe3p_op("moe_gemm"),
    reason="moe_gemm E2E layout test requires Xe3P XPU with moe_gemm built",
)
@pytest.mark.parametrize(
    "variant",
    ["bf16", "mxfp8", "fp8_block", "fp8_tensor_fp32", "mxfp4", "w4a8", "int4_int8"],
)
def test_xpu_moe_gemm_e2e_matches_legacy_prepack(variant):
    from deepklox.moe_gemm_interface import moe_gemm
    from deepklox.moe_scales import XE3_FP8_BLOCK_GROUP, XE3_INT4_INT8_GROUP_K

    dev = "xpu"
    e, n, k = 2, 128, 128
    m_counts = torch.tensor([4, 4], dtype=torch.int32, device=dev)
    total_m = 8
    gen = torch.Generator(device=dev).manual_seed(0)

    if variant == "bf16":
        a = torch.randn(total_m, k, dtype=torch.bfloat16, device=dev, generator=gen)
        b = torch.randn(e, n, k, dtype=torch.bfloat16, device=dev, generator=gen)
        pairs = query_supported_layouts(
            "moe_gemm", "xe3p", e, k, n, 0, 0, a.dtype, b.dtype, None
        )
        assert len(pairs) == 1
        tw, ts = convert_weight_scale_layout(
            b, None, LayoutPair(standard_layout("ENK"), standard_layout("NONE")), pairs[0]
        )
        assert ts is None
        out_new = moe_gemm(a, tw.data, None, None, m_counts=m_counts)
        out_ref = moe_gemm(a, prepack_moe_weights_xe3(b), None, None, m_counts=m_counts)
        assert torch.equal(out_new, out_ref)
        return

    if variant == "fp8_tensor_fp32":
        a = torch.randn(total_m, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        b = torch.randn(e, n, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        a_scale = torch.tensor([0.5], dtype=torch.float32, device=dev)
        b_scale = torch.tensor([0.25, 0.75], dtype=torch.float32, device=dev)
        pairs = query_supported_layouts(
            "moe_gemm", "xe3p", e, k, n, 0, 0, a.dtype, b.dtype, b_scale.dtype
        )
        assert pairs == [LayoutPair(int(LayoutTag.EKN_8R16C_K2), int(LayoutTag.E))]
        tw, ts = convert_weight_scale_layout(
            b, b_scale, LayoutPair(standard_layout("ENK"), standard_layout("E")), pairs[0]
        )
        assert ts is not None
        out_new = moe_gemm(a, tw.data, a_scale, ts.data, m_counts=m_counts)
        out_ref = moe_gemm(
            a, prepack_moe_weights_xe3(b), a_scale, b_scale, m_counts=m_counts
        )
        assert torch.equal(out_new, out_ref)
        return

    if variant == "mxfp8":
        a = torch.randn(total_m, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        b = torch.randn(e, n, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        a_s_raw = torch.randint(
            124, 130, (total_m, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        b_s_raw = torch.randint(
            124, 130, (e, n, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        block_n, block_k = 1, 32
        pack_kw = dict(is_tensor=False, group_k=32, group_n=1)
        act_dtype = None
    elif variant == "fp8_block":
        a = torch.randn(total_m, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        b = torch.randn(e, n, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        a_s_raw = torch.rand(
            total_m, k // XE3_FP8_BLOCK_GROUP, dtype=torch.float32, device=dev, generator=gen
        )
        b_s_raw = torch.rand(
            e,
            n // XE3_FP8_BLOCK_GROUP,
            k // XE3_FP8_BLOCK_GROUP,
            dtype=torch.float32,
            device=dev,
            generator=gen,
        )
        block_n, block_k = XE3_FP8_BLOCK_GROUP, XE3_FP8_BLOCK_GROUP
        pack_kw = dict(
            is_tensor=False, group_k=XE3_FP8_BLOCK_GROUP, group_n=XE3_FP8_BLOCK_GROUP
        )
        act_dtype = None
    elif variant == "mxfp4":
        a = torch.randint(0, 256, (total_m, k // 2), dtype=torch.uint8, device=dev, generator=gen)
        b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev, generator=gen)
        a_s_raw = torch.randint(
            124, 130, (total_m, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        b_s_raw = torch.randint(
            124, 130, (e, n, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        block_n, block_k = 1, 32
        pack_kw = dict(is_tensor=False, group_k=32, group_n=1)
        act_dtype = None
    elif variant == "w4a8":
        a = torch.randn(total_m, k, dtype=torch.float32, device=dev, generator=gen).to(
            torch.float8_e4m3fn
        )
        b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev, generator=gen)
        a_s_raw = torch.randint(
            124, 130, (total_m, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        b_s_raw = torch.randint(
            124, 130, (e, n, k // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        block_n, block_k = 1, 32
        pack_kw = dict(is_tensor=False, group_k=32, group_n=1)
        act_dtype = torch.float8_e4m3fn
    else:  # int4_int8
        a = torch.randint(-64, 64, (total_m, k), dtype=torch.int8, device=dev, generator=gen)
        b = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8, device=dev, generator=gen)
        a_s_raw = torch.rand(total_m, 1, dtype=torch.float32, device=dev, generator=gen)
        b_s_raw = torch.rand(e, n, 1, dtype=torch.float32, device=dev, generator=gen)
        block_n, block_k = 1, 0
        pack_kw = dict(is_tensor=False, group_k=XE3_INT4_INT8_GROUP_K, group_n=1)
        act_dtype = torch.int8

    pairs = query_supported_layouts(
        "moe_gemm", "xe3p", e, k, n, block_n, block_k, a.dtype, b.dtype, b_s_raw.dtype
    )
    assert len(pairs) == 1
    tw, ts = convert_weight_scale_layout(
        b, b_s_raw, LayoutPair(standard_layout("ENK"), standard_layout("ENG")), pairs[0]
    )
    assert ts is not None
    packed_a_s, ref_b_s = pack_moe_scales_xe3(
        a_s_raw, b_s_raw, m_counts, n, k, e, **pack_kw
    )
    ref_b = prepack_moe_weights_xe3(b, activation_dtype=act_dtype)

    out_new = moe_gemm(a, tw.data, packed_a_s, ts.data, m_counts=m_counts)
    out_ref = moe_gemm(a, ref_b, packed_a_s, ref_b_s, m_counts=m_counts)
    assert torch.equal(out_new, out_ref)


@pytest.mark.skipif(
    not _has_xe3p_op("megamoe_decode"),
    reason="megamoe_decode E2E layout test requires Xe3P XPU with megamoe_decode built",
)
@pytest.mark.parametrize("variant", ["mxfp4_eng", "mxfp4_egn", "mxfp8", "bf16"])
def test_xpu_megamoe_decode_e2e_matches_legacy_prepack(variant):
    from deepklox.megamoe_interface import megamoe_decode, megamoe_workspace

    dev = "xpu"
    e, h, inter, m = 4, 256, 128, 2
    gen = torch.Generator(device=dev).manual_seed(1)
    ws = megamoe_workspace(dev, h)
    x = torch.randn(m, h, dtype=torch.bfloat16, device=dev, generator=gen) * 0.1
    topk_ids = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32, device=dev)
    topk_weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32, device=dev)

    if variant == "bf16":
        w13 = torch.randn(e, 2 * inter, h, dtype=torch.bfloat16, device=dev, generator=gen) * 0.05
        w2 = torch.randn(e, h, inter, dtype=torch.bfloat16, device=dev, generator=gen) * 0.05
        pairs13 = query_supported_layouts(
            "megamoe_decode", "xe3p", e, h, 2 * inter, 0, 0, x.dtype, w13.dtype, None
        )
        pairs2 = query_supported_layouts(
            "megamoe_decode", "xe3p", e, inter, h, 0, 0, x.dtype, w2.dtype, None
        )
        tw13, _ = convert_weight_scale_layout(
            w13, None, LayoutPair(standard_layout("ENK"), standard_layout("NONE")), pairs13[0]
        )
        tw2, _ = convert_weight_scale_layout(
            w2, None, LayoutPair(standard_layout("ENK"), standard_layout("NONE")), pairs2[0]
        )
        ref_w13 = prepack_moe_weights_xe3(w13)
        ref_w2 = prepack_moe_weights_xe3(w2)
        assert torch.equal(tw13.data.view(torch.int16), ref_w13.view(torch.int16))
        assert torch.equal(tw2.data.view(torch.int16), ref_w2.view(torch.int16))

        # P1 metadata-only view for legacy megamoe_decode [E, K, N] shape check.
        out_new = megamoe_decode(
            x,
            tw13.data.view(e, h, 2 * inter),
            None,
            tw2.data.view(e, inter, h),
            None,
            ws,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        out_ref = megamoe_decode(
            x,
            ref_w13.view(e, h, 2 * inter),
            None,
            ref_w2.view(e, inter, h),
            None,
            ws,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        # FP32 atomic sums can round differently to BF16 when task order changes.
        torch.testing.assert_close(
            out_new, out_ref, rtol=torch.finfo(x.dtype).eps, atol=1e-8
        )
        return

    if variant == "mxfp8":
        w13 = (
            torch.randn(e, 2 * inter, h, dtype=torch.float32, device=dev, generator=gen) * 0.05
        ).to(torch.float8_e4m3fn)
        w2 = (
            torch.randn(e, h, inter, dtype=torch.float32, device=dev, generator=gen) * 0.05
        ).to(torch.float8_e4m3fn)
        s13 = torch.randint(
            124, 130, (e, 2 * inter, h // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        s2 = torch.randint(
            124, 130, (e, h, inter // 32), dtype=torch.uint8, device=dev, generator=gen
        ).view(torch.float8_e8m0fnu)
        pairs13 = query_supported_layouts(
            "megamoe_decode", "xe3p", e, h, 2 * inter, 1, 32, x.dtype, w13.dtype, s13.dtype
        )
        pairs2 = query_supported_layouts(
            "megamoe_decode", "xe3p", e, inter, h, 1, 32, x.dtype, w2.dtype, s2.dtype
        )
        tw13, ts13 = convert_weight_scale_layout(
            w13, s13, LayoutPair(standard_layout("ENK"), standard_layout("ENG")), pairs13[0]
        )
        tw2, ts2 = convert_weight_scale_layout(
            w2, s2, LayoutPair(standard_layout("ENK"), standard_layout("ENG")), pairs2[0]
        )
        assert ts13 is not None and ts2 is not None
        ref_w13 = torch.stack([_grouped_gemm_b_image(w13[i]) for i in range(e)])
        ref_w2 = torch.stack([_grouped_gemm_b_image(w2[i]) for i in range(e)])
        s13_in = ts13.data.view(e, h // 32, 2 * inter).transpose(1, 2)
        s2_in = ts2.data.view(e, inter // 32, h).transpose(1, 2)
        assert torch.equal(
            tw13.data.view(e, h, 2 * inter).view(torch.uint8), ref_w13.view(torch.uint8)
        )
        assert torch.equal(
            tw2.data.view(e, inter, h).view(torch.uint8), ref_w2.view(torch.uint8)
        )
        assert torch.equal(s13_in.view(torch.uint8), s13.view(torch.uint8))
        assert torch.equal(s2_in.view(torch.uint8), s2.view(torch.uint8))
        # P1 metadata-only views for legacy megamoe_decode [E, K, N] weights and strided EGN scales.
        out_new = megamoe_decode(
            x,
            tw13.data.view(e, h, 2 * inter),
            s13_in,
            tw2.data.view(e, inter, h),
            s2_in,
            ws,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        out_ref = megamoe_decode(
            x,
            ref_w13,
            s13,
            ref_w2,
            s2,
            ws,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        # FP32 atomic sums can round differently to BF16 when task order changes.
        torch.testing.assert_close(
            out_new, out_ref, rtol=torch.finfo(x.dtype).eps, atol=1e-8
        )
        return

    # mxfp4_eng / mxfp4_egn
    w13 = torch.randint(0, 256, (e, 2 * inter, h // 2), dtype=torch.uint8, device=dev, generator=gen)
    w2 = torch.randint(0, 256, (e, h, inter // 2), dtype=torch.uint8, device=dev, generator=gen)
    s13 = torch.randint(
        124, 130, (e, 2 * inter, h // 32), dtype=torch.uint8, device=dev, generator=gen
    ).view(torch.float8_e8m0fnu)
    s2 = torch.randint(
        124, 130, (e, h, inter // 32), dtype=torch.uint8, device=dev, generator=gen
    ).view(torch.float8_e8m0fnu)
    pairs13 = query_supported_layouts(
        "megamoe_decode", "xe3p", e, h, 2 * inter, 1, 32, x.dtype, w13.dtype, s13.dtype
    )
    pairs2 = query_supported_layouts(
        "megamoe_decode", "xe3p", e, inter, h, 1, 32, x.dtype, w2.dtype, s2.dtype
    )
    pair_idx = 0 if variant == "mxfp4_eng" else 1
    tw13, ts13 = convert_weight_scale_layout(
        w13, s13, LayoutPair(standard_layout("ENK"), standard_layout("ENG")), pairs13[pair_idx]
    )
    tw2, ts2 = convert_weight_scale_layout(
        w2, s2, LayoutPair(standard_layout("ENK"), standard_layout("ENG")), pairs2[pair_idx]
    )
    assert ts13 is not None and ts2 is not None
    ref_w13 = prepack_moe_weights_xe3(w13)
    ref_w2 = prepack_moe_weights_xe3(w2)
    assert torch.equal(tw13.data, ref_w13)
    assert torch.equal(tw2.data, ref_w2)
    s13_in = (
        ts13.data
        if variant == "mxfp4_eng"
        else ts13.data.view(e, h // 32, 2 * inter).transpose(1, 2)
    )
    s2_in = (
        ts2.data
        if variant == "mxfp4_eng"
        else ts2.data.view(e, inter // 32, h).transpose(1, 2)
    )
    assert torch.equal(s13_in.view(torch.uint8), s13.view(torch.uint8))
    assert torch.equal(s2_in.view(torch.uint8), s2.view(torch.uint8))
    out_new = megamoe_decode(
        x, tw13.data, s13_in, tw2.data, s2_in, ws, topk_ids=topk_ids, topk_weights=topk_weights
    )
    out_ref = megamoe_decode(
        x,
        ref_w13,
        s13,
        ref_w2,
        s2,
        ws,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
    )
    # FP32 atomic sums can round differently to BF16 when task order changes.
    torch.testing.assert_close(
        out_new, out_ref, rtol=torch.finfo(x.dtype).eps, atol=1e-8
    )
