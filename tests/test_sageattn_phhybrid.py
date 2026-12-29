# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import inspect
import math
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from deepklox import _C, sageattn, sageattn_phhybrid
from deepklox import phhybrid_interface as _pi
from deepklox.phhybrid_interface import (
    _HAS_PHYBRID,
    _HAS_V3_PURE,
    _HAS_V3_HYBRID,
    _is_cri,
)
from deepklox.sageattn_interface import _rotation_mask, _rotation_signs
from .utils import get_scope_params


requires_cri = pytest.mark.skipif(
    not torch.xpu.is_available() or not _HAS_PHYBRID or not _is_cri(),
    reason="phhybrid tests require a CRI build with DEEPKLOX_SAGEATTN_PHYBRID=1",
)


def _reference(q, k, v):
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2))
    scores *= 1.0 / math.sqrt(q.shape[-1])
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
@pytest.mark.parametrize("hmt", [False, True])
def test_phhybrid_cross_attention_supports_independent_q_kv_lengths(
    layout, method, hmt, monkeypatch
):
    q, k, v = _cross_attention_inputs()
    k[:, -1] *= 8
    _check_cross_attention(q, k, v, layout, method, hmt, [3], "k", monkeypatch)


def _cross_attention_inputs():
    torch.manual_seed(2029)
    q = torch.randn(1, 4, 256, 128, dtype=torch.bfloat16, device="xpu")
    k = torch.randn(1, 4, 129, 128, dtype=torch.bfloat16, device="xpu")
    return q, k, torch.randn_like(k)


def _check_cross_attention(
    q, k, v, layout, method, hmt, selected, outlier_mode, monkeypatch
):
    if method == "v3_pure" and not _HAS_V3_PURE:
        pytest.skip("V3 pure main-head method not built")
    if method == "v3_hybrid" and not _HAS_V3_HYBRID:
        pytest.skip("V3 hybrid main-head method not built")

    batch, heads, seq_q, dim = q.shape
    outlier_heads = len(selected)
    reference = _reference(q.cpu(), k.cpu(), v.cpu())

    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
    else:
        q_in, k_in, v_in = q, k, v

    output = sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        tensor_layout=layout,
        outlier_heads=outlier_heads,
        main_head_method=method,
        hmt=hmt,
        outlier_mode=outlier_mode,
    )
    native = _C.sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        layout == "NHD",
        outlier_heads,
        method,
        -1.0,
        0,
        0,
        "per_head",
        hmt,
        outlier_mode,
    )
    torch.xpu.synchronize()
    assert torch.equal(output, native)
    output_hnd = output if layout == "HND" else output.permute(0, 2, 1, 3).contiguous()

    expected_shape = (
        (batch, seq_q, heads, dim) if layout == "NHD" else (batch, heads, seq_q, dim)
    )
    assert output.shape == expected_shape
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()

    main_heads = [head for head in range(heads) if head not in selected]
    main_cosine = torch.nn.functional.cosine_similarity(
        output_hnd[:, main_heads].cpu().float().flatten(2),
        reference[:, main_heads].flatten(2),
        dim=-1,
    )
    assert main_cosine.min().item() >= 0.75
    for outlier_head in selected:
        outlier_error = (
            output_hnd[:, outlier_head].cpu().float() - reference[:, outlier_head]
        ).norm()
        outlier_norm = reference[:, outlier_head].norm().clamp_min(1e-8)
        assert (outlier_error / outlier_norm).item() < 0.02


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
@pytest.mark.parametrize("hmt", [False, True])
def test_phhybrid_cross_attention_normal_amplitude_without_fallback(
    layout, method, hmt, monkeypatch
):
    # K=0 tests rectangular ordinary-head accuracy, not unhandled Q clipping.
    q, k, v = _cross_attention_inputs()
    _check_cross_attention(q, k, v, layout, method, hmt, [], "k", monkeypatch)


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
@pytest.mark.parametrize("hmt", [False, True])
@pytest.mark.parametrize("outlier_mode", ["q", "qk"])
def test_phhybrid_cross_attention_selected_q_outlier_accuracy(
    layout, method, hmt, outlier_mode, monkeypatch
):
    q, k, v = _cross_attention_inputs()
    q[:, 1] *= 16
    k[:, -1] *= 8
    q_max = q.abs().amax(dim=(2, 3)).float()
    k_max = k.abs().amax(dim=(2, 3)).float()
    scores = q_max if outlier_mode == "q" else q_max * k_max
    assert scores.argmax(dim=1).cpu().tolist() == [1]
    _check_cross_attention(q, k, v, layout, method, hmt, [1], outlier_mode, monkeypatch)


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("count", [0, 1])
def test_phhybrid_cross_attention_default_backend_is_bf16(layout, count):
    inputs = _cross_attention_inputs()
    inputs[1][:, -1] *= 8
    if layout == "NHD":
        inputs = tuple(t.transpose(1, 2).contiguous() for t in inputs)
    options = dict(tensor_layout=layout, outlier_heads=count, hmt=False)
    default = sageattn_phhybrid(*inputs, **options)
    assert torch.equal(
        default, sageattn_phhybrid(*inputs, **options, fallback_backend="bf16")
    )
    native_options = dict(nhd=layout == "NHD", outlier_heads=count, hmt=False)
    native = _C.sageattn_phhybrid(*inputs, **native_options)
    assert torch.equal(default, native)
    assert torch.equal(
        native, _C.sageattn_phhybrid(*inputs, **native_options, fallback_backend="bf16")
    )


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_phhybrid_cross_attention_qk_alias_is_bitwise(layout):
    inputs = _cross_attention_inputs()
    inputs[0][:, 1] *= 16
    inputs[1][:, -1] *= 8
    if layout == "NHD":
        inputs = tuple(t.transpose(1, 2).contiguous() for t in inputs)
    options = dict(tensor_layout=layout, outlier_heads=1, hmt=False)
    qk = sageattn_phhybrid(*inputs, **options, outlier_mode="qk")
    assert torch.equal(qk, sageattn_phhybrid(*inputs, **options, outlier_mode="q+k"))
    native_options = dict(nhd=layout == "NHD", outlier_heads=1, hmt=False)
    assert torch.equal(
        qk, _C.sageattn_phhybrid(*inputs, **native_options, outlier_mode="qk")
    )
    assert torch.equal(
        qk, _C.sageattn_phhybrid(*inputs, **native_options, outlier_mode="q+k")
    )


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_phhybrid_s512_matches_fp32_reference(layout):
    torch.manual_seed(2026)
    batch, heads, seq, dim = 1, 4, 512, 128
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    # Make the final K head the unambiguous top-1 outlier expected by this test.
    k[:, -1] *= 8

    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    if layout == "NHD":
        q_nhd = q.permute(0, 2, 1, 3).contiguous()
        k_nhd = k.permute(0, 2, 1, 3).contiguous()
        v_nhd = v.permute(0, 2, 1, 3).contiguous()
        out = sageattn_phhybrid(q_nhd, k_nhd, v_nhd, tensor_layout="NHD",
                                outlier_heads=1)
        torch.xpu.synchronize()
        out_hnd = out.permute(0, 2, 1, 3).contiguous()
    else:
        out = sageattn_phhybrid(q, k, v, tensor_layout="HND", outlier_heads=1)
        torch.xpu.synchronize()
        out_hnd = out

    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert out.shape == (batch, seq, heads, dim) if layout == "NHD" else (batch, heads, seq, dim)

    error = (out_hnd.cpu().float() - reference).flatten(2).norm(dim=-1)
    reference_norm = reference.flatten(2).norm(dim=-1).clamp_min(1e-8)
    relative_l2 = error / reference_norm
    assert relative_l2[:, :-1].max().item() < 0.15
    assert relative_l2[:, -1].max().item() < 0.02


_FALLBACK_SEQUENCES = get_scope_params({"default": [64, 96, 512]}, {"default": [96]})
_MAIN_METHODS = [
    "fp8",
    pytest.param(
        "v3_pure",
        marks=pytest.mark.skipif(not _HAS_V3_PURE, reason="V3 pure was not built"),
    ),
    pytest.param(
        "v3_hybrid",
        marks=pytest.mark.skipif(not _HAS_V3_HYBRID, reason="V3 hybrid was not built"),
    ),
]
_CONTROL_METHODS = get_scope_params({"default": _MAIN_METHODS}, {"default": ["fp8"]})
_FALLBACK_CONTROLS = [
    ("none", 42, False),
    ("none", 43, True),
    ("rh128", 42, False),
    ("rh128", 43, True),
]
_requires_mxfp8 = pytest.mark.skipif(
    not torch.xpu.is_available()
    or not _HAS_PHYBRID
    or not _is_cri()
    or not _pi._HAS_V2,
    reason="MXFP8 fallback tests require CRI with phhybrid and SageAttention V2",
)


def _probe_mxfp8():
    q = torch.zeros(1, 2, 32, 128, dtype=torch.bfloat16, device="xpu")
    try:
        sageattn(
            q,
            q,
            q,
            tensor_layout="HND",
            precision="mxfp8",
            qk_rotation="none",
            smooth_v=False,
        )
    except RuntimeError as err:
        if not str(err).startswith(
            "SageAttention V2 MXFP8 head_dim 128/bf16 was not compiled."
        ):
            raise
        pytest.skip(str(err))


@pytest.fixture(scope="module")
def compiled_mxfp8():
    _probe_mxfp8()


@pytest.mark.parametrize(
    "message",
    [
        None,
        "SageAttention V2 MXFP8 head_dim 128/bf16 was not compiled. Rebuild with "
        "DEEPKLOX_SAGEATTN_HEAD_DIMS and DEEPKLOX_SAGEATTN_DTYPES including it.",
        "unexpected kernel failure",
        "SageAttention V2 FP8 head_dim 128/bf16 was not compiled.",
        "SageAttention V2 MXFP8 head_dim 64/bf16 was not compiled.",
        "SageAttention V2 MXFP8 head_dim 128/fp16 was not compiled.",
        "SageAttention V3 was not compiled.",
    ],
)
def test_phhybrid_mxfp8_probe_only_skips_missing_configuration(message, monkeypatch):
    tensor = object()
    zeros = Mock(return_value=tensor)
    native = Mock(side_effect=RuntimeError(message) if message else None)
    monkeypatch.setattr(torch, "zeros", zeros)
    monkeypatch.setitem(_probe_mxfp8.__globals__, "sageattn", native)
    if message and message.startswith(
        "SageAttention V2 MXFP8 head_dim 128/bf16 was not compiled."
    ):
        with pytest.raises(pytest.skip.Exception, match="128/bf16 was not compiled"):
            _probe_mxfp8()
    elif message:
        with pytest.raises(RuntimeError) as caught:
            _probe_mxfp8()
        assert caught.value is native.side_effect
    else:
        _probe_mxfp8()
    zeros.assert_called_once_with(1, 2, 32, 128, dtype=torch.bfloat16, device="xpu")
    native.assert_called_once_with(
        tensor,
        tensor,
        tensor,
        tensor_layout="HND",
        precision="mxfp8",
        qk_rotation="none",
        smooth_v=False,
    )


@pytest.fixture(autouse=True)
def _fixed_phhybrid_environment():
    """All phhybrid controls are call parameters now; no env to isolate."""


def _fallback_inputs(layout, sequence=256):
    generator = torch.Generator(device="cpu").manual_seed(2031)
    q, k, v = [
        torch.randn(1, 6, sequence, 128, generator=generator).bfloat16().xpu()
        for _ in range(3)
    ]
    # Exact, distinct per-head maxima make fixed and dynamic selection independent
    # of random sampling; the two largest heads are noncontiguous.
    k /= k.abs().amax(dim=(2, 3), keepdim=True)
    k[:, 1] *= 8
    k[:, 4] *= 5
    v += 2
    if layout == "NHD":
        return tuple(t.transpose(1, 2).contiguous() for t in (q, k, v))
    return q, k, v


def _hnd(tensor, layout):
    return tensor if layout == "HND" else tensor.transpose(1, 2)


def _check_fallback(q, k, v, layout, method, selected, **options):
    head_axis = 1 if layout == "HND" else 2
    # Default and explicit BF16 must be bit-identical, including ordinary heads.
    # The default call must forward the SAME options as the two explicit-backend
    # calls below, or the comparison is not like-for-like: with dynamic
    # selection on, omitting dynamic_ratio/kmin/kmax here made this call keep
    # `selected` fixed heads while the others selected dynamically, so at
    # ratio > 1 it compared 2 heads against 0.
    default = sageattn_phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        main_head_method=method,
        outlier_heads=options.get("outlier_heads", len(selected)),
        hmt=options.get("hmt"),
        fp8_scale_mode=options.get("fp8_scale_mode", "per_head"),
        outlier_mode=options.get("outlier_mode", "k"),
        dynamic_ratio=options.get("dynamic_ratio", -1.0),
        dynamic_kmin=options.get("dynamic_kmin", 2),
        dynamic_kmax=options.get("dynamic_kmax", 8),
    )
    bf16 = sageattn_phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        main_head_method=method,
        fallback_backend="bf16",
        **options,
    )
    assert torch.equal(default, bf16)
    actual = sageattn_phhybrid(
        q,
        k,
        v,
        tensor_layout=layout,
        main_head_method=method,
        fallback_backend="mxfp8",
        **options,
    )
    assert actual.shape == q.shape and actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    ordinary = [h for h in range(q.shape[head_axis]) if h not in selected]
    index = torch.tensor(ordinary, device=q.device)
    assert torch.equal(
        actual.index_select(head_axis, index), bf16.index_select(head_axis, index)
    )
    if not selected:
        assert torch.equal(actual, bf16)
        reference = _reference(*[_hnd(t, layout).cpu() for t in (q, k, v)])
        cosine = torch.nn.functional.cosine_similarity(
            _hnd(actual, layout).cpu().float().flatten(2),
            reference.flatten(2),
            dim=-1,
        )
        assert cosine.min().item() >= 0.75
        return actual
    index = torch.tensor(selected, device=q.device)
    compact = [t.index_select(head_axis, index).contiguous() for t in (q, k, v)]
    expected = sageattn(
        *compact,
        tensor_layout=layout,
        precision="mxfp8",
        is_causal=False,
        qk_rotation=options.get("fallback_qk_rotation", "rh128"),
        rotation_seed=options.get("fallback_rotation_seed", 42),
        smooth_v=options.get("fallback_smooth_v", True),
    )
    gathered = actual.index_select(head_axis, index)
    # Mapped and standalone V2 calls can use different normalization denominators.
    # Compare with mixed tolerances; retain the FP32 accuracy gates below.
    torch.testing.assert_close(
        _hnd(gathered, layout).float(),
        _hnd(expected, layout).float(),
        rtol=0.02,
        atol=0.01,
    )
    reference = _reference(*[_hnd(t, layout).cpu() for t in compact])
    output = _hnd(gathered, layout).cpu().float()
    relative_l2 = (output - reference).flatten(2).norm(dim=-1) / reference.flatten(
        2
    ).norm(dim=-1).clamp_min(1e-8)
    cosine = torch.nn.functional.cosine_similarity(
        output.flatten(2), reference.flatten(2), dim=-1
    )
    assert relative_l2.max().item() < 0.15
    assert cosine.min().item() > 0.98
    return actual


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@pytest.mark.parametrize("sequence", _FALLBACK_SEQUENCES)
@pytest.mark.parametrize("count", [0, 1, 2])
@_requires_mxfp8
def test_phhybrid_mxfp8_selected_heads(layout, method, sequence, count, request):
    if count:
        request.getfixturevalue("compiled_mxfp8")
    q, k, v = _fallback_inputs(layout, sequence)
    _check_fallback(q, k, v, layout, method, [1, 4][:count], outlier_heads=count)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@pytest.mark.parametrize(
    "mode,selected",
    [("k", [1, 4]), ("q", [2, 5]), ("qk", [2, 1])],
)
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_outlier_modes(layout, method, mode, selected):
    q, k, v = _fallback_inputs("HND", 96)
    q /= q.abs().amax(dim=(2, 3), keepdim=True)
    q[:, 2] *= 12
    q[:, 5] *= 6
    if layout == "NHD":
        q, k, v = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    _check_fallback(
        q, k, v, layout, method, selected, outlier_heads=2, outlier_mode=mode
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_qk_alias_is_bitwise(layout):
    q, k, v = _fallback_inputs("HND", 96)
    q /= q.abs().amax(dim=(2, 3), keepdim=True)
    q[:, 2] *= 12
    q[:, 5] *= 6
    if layout == "NHD":
        q, k, v = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    options = dict(tensor_layout=layout, outlier_heads=2, fallback_backend="mxfp8")
    qk = sageattn_phhybrid(q, k, v, **options, outlier_mode="qk")
    assert torch.equal(qk, sageattn_phhybrid(q, k, v, **options, outlier_mode="q+k"))


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@pytest.mark.parametrize("count", [0, 2])
@_requires_mxfp8
def test_phhybrid_mxfp8_rejects_rectangular_even_without_outliers(
    layout, method, count
):
    q, k, v = _fallback_inputs("HND", 96)
    q = q[:, :, :64].contiguous()
    if layout == "NHD":
        q, k, v = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    options = dict(
        outlier_heads=count,
        main_head_method=method,
        fallback_backend="mxfp8",
        fallback_qk_rotation="none",
    )
    with pytest.raises(ValueError, match="self-attention|Sq.*Skv|rectangular"):
        sageattn_phhybrid(q, k, v, tensor_layout=layout, **options)
    with pytest.raises(RuntimeError, match="self-attention|Sq.*Skv|rectangular"):
        _C.sageattn_phhybrid(q, k, v, layout == "NHD", **options)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@pytest.mark.parametrize("count", [1, 2, 4])
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_mapped_original_head_ids(layout, method, count):
    generator = torch.Generator(device="cpu").manual_seed(4159)
    q, k, v = [
        torch.randn(1, 16, 96, 128, generator=generator).bfloat16().xpu()
        for _ in range(3)
    ]
    k /= k.abs().amax(dim=(2, 3), keepdim=True)
    selected = [5, 9, 12, 15][:count]
    for rank, head in enumerate(selected):
        k[:, head] *= 8 - rank
    v += 2
    if layout == "NHD":
        q, k, v = [t.transpose(1, 2).contiguous() for t in (q, k, v)]
    # Mapping varies by main method; the shared V2 quantizer controls are
    # covered independently instead of multiplying every mapping case in CI.
    for rotation, seed, smooth in get_scope_params(
        {"default": _FALLBACK_CONTROLS}, {"default": [("rh128", 43, True)]}
    ):
        _check_fallback(
            q,
            k,
            v,
            layout,
            method,
            selected,
            outlier_heads=count,
            fallback_qk_rotation=rotation,
            fallback_rotation_seed=seed,
            fallback_smooth_v=smooth,
        )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_current_stream(layout, method):
    q, k, v = _fallback_inputs(layout, 96)
    options = dict(
        tensor_layout=layout,
        main_head_method=method,
        outlier_heads=2,
        fallback_backend="mxfp8",
    )
    expected = sageattn_phhybrid(q, k, v, **options)
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(stream):
        outputs = [sageattn_phhybrid(q, k, v, **options) for _ in range(8)]
    torch.xpu.current_stream().wait_stream(stream)
    for output in outputs:
        assert torch.equal(output, expected)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_preserves_fp8_scale_modes(layout, scale_mode):
    q, k, v = _fallback_inputs(layout)
    _check_fallback(
        q,
        k,
        v,
        layout,
        "fp8",
        [1, 4],
        outlier_heads=2,
        fp8_scale_mode=scale_mode,
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _CONTROL_METHODS)
@pytest.mark.parametrize("rotation,seed,smooth", _FALLBACK_CONTROLS)
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_controls(layout, method, rotation, seed, smooth):
    q, k, v = _fallback_inputs(layout)
    _check_fallback(
        q,
        k,
        v,
        layout,
        method,
        [1, 4],
        outlier_heads=2,
        fallback_qk_rotation=rotation,
        fallback_rotation_seed=seed,
        fallback_smooth_v=smooth,
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@_requires_mxfp8
def test_phhybrid_mxfp8_dynamic_counts(layout, method, request):
    q, k, v = _fallback_inputs(layout)
    for ratio, selected in [(1.1, []), (0.9, [1]), (0.5, [1, 4])]:
        if selected:
            request.getfixturevalue("compiled_mxfp8")
        _check_fallback(
            q, k, v, layout, method, selected, outlier_heads=2,
            dynamic_ratio=ratio, dynamic_kmin=0, dynamic_kmax=2,
        )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.skipif(not _HAS_V3_HYBRID, reason="V3 hybrid was not built")
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_main_hmt_independent_of_fallback(layout):
    q, k, v = _fallback_inputs(layout)
    for rotation in ("none", "rh128"):
        off, on = [
            _check_fallback(
                q,
                k,
                v,
                layout,
                "v3_hybrid",
                [1, 4],
                outlier_heads=2,
                hmt=hmt,
                fallback_qk_rotation=rotation,
            )
            for hmt in (False, True)
        ]
        off, on = _hnd(off, layout), _hnd(on, layout)
        assert torch.equal(off[:, [1, 4]], on[:, [1, 4]])
        assert not torch.equal(off[:, [0, 2, 3, 5]], on[:, [0, 2, 3, 5]])


@_requires_mxfp8
def test_phhybrid_zero_outliers_does_not_prepare_rotation(monkeypatch):
    q, k, v = _fallback_inputs("HND")

    def unexpected(*args):
        pytest.fail("zero-outlier call must not prepare fallback rotation")

    monkeypatch.setattr(_pi, "_rotation_signs", unexpected)
    monkeypatch.setattr(_pi, "_rotation_mask", unexpected)
    sageattn_phhybrid(q, k, v, outlier_heads=0, fallback_backend="mxfp8")
    # Direct native call also needs no rotation tensors for zero outliers.
    _C.sageattn_phhybrid(q, k, v, outlier_heads=0, fallback_backend="mxfp8")


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _CONTROL_METHODS)
@pytest.mark.parametrize("rotation,seed,smooth", _FALLBACK_CONTROLS)
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_non_aligned_selected_heads(
    layout, method, rotation, seed, smooth
):
    q, k, v = _fallback_inputs(layout, 33)
    actual = _check_fallback(
        q,
        k,
        v,
        layout,
        method,
        [1, 4],
        outlier_heads=2,
        fallback_qk_rotation=rotation,
        fallback_rotation_seed=seed,
        fallback_smooth_v=smooth,
    )
    native = _C.sageattn_phhybrid(
        q,
        k,
        v,
        nhd=layout == "NHD",
        outlier_heads=2,
        main_head_method=method,
        fallback_backend="mxfp8",
        fallback_qk_rotation=rotation,
        fallback_smooth_v=smooth,
        fallback_rotation_signs=(
            _rotation_signs(q.device, seed) if rotation == "rh128" else None
        ),
        fallback_rotation_mask=(
            _rotation_mask(q.device, seed) if rotation == "rh128" else None
        ),
    )
    assert torch.equal(actual, native)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@pytest.mark.parametrize("sequence", [17, 33, 513])
@_requires_mxfp8
@pytest.mark.usefixtures("compiled_mxfp8")
def test_phhybrid_mxfp8_partial_qk_scale_tiles(layout, method, sequence):
    q, k, v = _fallback_inputs(layout, sequence)
    selected = [1, 4]
    maxima = _hnd(k, layout).abs().amax(dim=(2, 3))
    assert maxima.topk(2, dim=1).indices.cpu().tolist() == [selected]
    options = dict(
        outlier_heads=2,
        fallback_qk_rotation="rh128",
        fallback_rotation_seed=42,
        fallback_smooth_v=True,
    )
    actual = _check_fallback(q, k, v, layout, method, selected, **options)
    for _ in range(2):
        repeated = sageattn_phhybrid(
            q,
            k,
            v,
            tensor_layout=layout,
            main_head_method=method,
            fallback_backend="mxfp8",
            **options,
        )
        assert torch.isfinite(repeated).all()
        assert torch.equal(actual, repeated)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", _MAIN_METHODS)
@_requires_mxfp8
def test_phhybrid_mxfp8_non_aligned_zero_outliers(layout, method):
    q, k, v = _fallback_inputs(layout, 257)
    _check_fallback(q, k, v, layout, method, [], outlier_heads=0)


@pytest.mark.parametrize(
    "options,match",
    [
        ({"fallback_backend": "fp8"}, "fallback_backend"),
        ({"fallback_qk_rotation": "auto"}, "fallback_qk_rotation"),
        ({"fallback_rotation_seed": 1.5}, "fallback_rotation_seed"),
        ({"fallback_smooth_v": "yes"}, "fallback_smooth_v"),
    ],
)
@requires_cri
def test_phhybrid_invalid_fallback_controls(options, match):
    q, k, v = _fallback_inputs("HND")
    with pytest.raises(ValueError, match=match):
        sageattn_phhybrid(q, k, v, **options)


@requires_cri
def test_phhybrid_unavailable_v2(monkeypatch):
    q, k, v = _fallback_inputs("HND")
    monkeypatch.setattr(_pi, "_HAS_V2", False)
    with pytest.raises(RuntimeError, match="requires SageAttention V2"):
        sageattn_phhybrid(q, k, v, fallback_backend="mxfp8")
    if not hasattr(_C, "sageattn_v2"):
        with pytest.raises(RuntimeError, match="requires DEEPKLOX_SAGEATTN_V2=1"):
            _C.sageattn_phhybrid(q, k, v, fallback_backend="mxfp8")
    assert torch.isfinite(sageattn_phhybrid(q, k, v)).all()


@pytest.mark.parametrize(
    "options,match",
    [
        ({"fallback_backend": "fp8"}, "fallback_backend"),
        ({"fallback_qk_rotation": "auto"}, "fallback_qk_rotation"),
        ({"fallback_qk_rotation": "rh128"}, "requires rotation signs and mask"),
    ],
)
@_requires_mxfp8
def test_phhybrid_native_fallback_controls(options, match):
    q, k, v = _fallback_inputs("HND")
    with pytest.raises(RuntimeError, match=match):
        _C.sageattn_phhybrid(q, k, v, **({"fallback_backend": "mxfp8"} | options))


@pytest.mark.parametrize(
    "bad_tensor", ["cpu", "dtype", "shape", "stride", "mask", "missing"]
)
@_requires_mxfp8
def test_phhybrid_native_rotation_validation(bad_tensor):
    q, k, v = _fallback_inputs("HND")
    signs, mask = _rotation_signs(q.device), _rotation_mask(q.device)
    if bad_tensor == "cpu":
        signs = signs.cpu()
    elif bad_tensor == "dtype":
        signs = signs.bfloat16()
    elif bad_tensor == "shape":
        signs = signs.reshape(1, 128)
    elif bad_tensor == "stride":
        signs = torch.ones(256, device=q.device)[::2]
    elif bad_tensor == "mask":
        mask = mask.long()
    else:
        mask = torch.empty(0, dtype=torch.int32, device=q.device)
    with pytest.raises(RuntimeError, match="sageattn_phhybrid: fallback"):
        _C.sageattn_phhybrid(
            q,
            k,
            v,
            fallback_backend="mxfp8",
            fallback_rotation_signs=signs,
            fallback_rotation_mask=mask,
        )


@pytest.mark.parametrize(
    "invalid", ["dim", "dtype", "shape", "packed", "device", "batch", "empty"]
)
@_requires_mxfp8
def test_phhybrid_mxfp8_invalid_inputs(invalid):
    q, k, v = _fallback_inputs("HND")
    if invalid == "dim":
        q, k, v = [t[..., :64].contiguous() for t in (q, k, v)]
    elif invalid == "dtype":
        q, k, v = [t.half() for t in (q, k, v)]
    elif invalid == "shape":
        v = v[:, :-1]
    elif invalid == "packed":
        q, k, v = [t[:, :, ::2] for t in (q, k, v)]
    elif invalid == "device":
        v = v.cpu()
    elif invalid == "batch":
        q, k, v = [t.repeat(2, 1, 1, 1) for t in (q, k, v)]
    else:
        q, k, v = [t[:, :, :0].contiguous() for t in (q, k, v)]
    with pytest.raises(ValueError):
        sageattn_phhybrid(q, k, v, fallback_backend="mxfp8")
    with pytest.raises(RuntimeError, match="sageattn_phhybrid"):
        _C.sageattn_phhybrid(
            q, k, v, fallback_backend="mxfp8", fallback_qk_rotation="none"
        )


@pytest.fixture
def fp8_hmt_env():
    """All phhybrid controls are call parameters now; nothing to set."""


def test_phhybrid_preserves_positional_api_and_keyword_only_fallback():
    parameters = inspect.signature(sageattn_phhybrid).parameters
    positional = [
        name
        for name, parameter in parameters.items()
        if parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
    ]
    assert positional == [
        "q",
        "k",
        "v",
        "tensor_layout",
        "outlier_heads",
        "main_head_method",
        "fp8_scale_mode",
        "hmt",
        "outlier_mode",
    ]
    assert parameters["hmt"].default is None
    for name in (
        "fallback_backend",
        "fallback_qk_rotation",
        "fallback_rotation_seed",
        "fallback_smooth_v",
    ):
        assert parameters[name].kind == inspect.Parameter.KEYWORD_ONLY


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_wrapper_forwards_hmt_per_call(
    layout, method, scale_mode, monkeypatch
):
    _check_wrapper_forwarding(layout, method, scale_mode, "k", monkeypatch)


@pytest.mark.parametrize(
    "layout,method,scale_mode,outlier_mode",
    [
        pytest.param("HND", "fp8", "per_head", "q", id="q-fp8-default"),
        pytest.param("NHD", "fp8", "per_tensor", "qk", id="qk-fp8-off"),
        pytest.param(
            "HND", "v3_pure", "per_tensor", "q+k", id="alias-pure-on"
        ),
        pytest.param(
            "NHD", "v3_pure", "per_head", "q", id="q-pure-default"
        ),
        pytest.param(
            "HND", "v3_hybrid", "per_head", "qk", id="qk-hybrid-default"
        ),
        pytest.param(
            "NHD", "v3_hybrid", "per_tensor", "q+k", id="alias-hybrid-on"
        ),
    ],
)
def test_phhybrid_wrapper_forwards_outlier_mode(
    layout, method, scale_mode, outlier_mode, monkeypatch
):
    _check_wrapper_forwarding(layout, method, scale_mode, outlier_mode, monkeypatch)


def _check_wrapper_forwarding(layout, method, scale_mode, outlier_mode, monkeypatch):
    native = Mock(return_value=object())
    monkeypatch.setattr(
        torch.ops, "deepklox", SimpleNamespace(sageattn_phhybrid=native, is_xe3p=lambda index: True)
    )
    monkeypatch.setattr(_pi, "_HAS_PHYBRID", True)
    monkeypatch.setattr(_pi, "_HAS_V3_PURE", True)
    monkeypatch.setattr(_pi, "_HAS_V3_HYBRID", True)
    shape = (1, 4, 128, 128) if layout == "HND" else (1, 128, 4, 128)
    storage = torch.empty(shape, dtype=torch.bfloat16)
    # Only tensor metadata is consumed before the mocked native call.
    inputs = tuple(
        SimpleNamespace(
            device=torch.device("xpu:0"), dtype=storage.dtype,
            shape=storage.shape, ndim=storage.ndim, stride=storage.stride,
        )
        for _ in range(3)
    )
    # The environment override is gone, so the value that reaches the kernel is
    # whatever this call asked for: omitted -> the method's documented default,
    # explicit -> exactly what was passed. Assert that, not a fixed constant.
    default_hmt = method in ("fp8", "v3_pure")
    calls = [({}, default_hmt), ({"hmt": True}, True),
             ({"hmt": False}, False), ({}, default_hmt)]
    for hmt_kwargs, expected in calls:
        result = sageattn_phhybrid(
            *inputs, tensor_layout=layout, main_head_method=method,
            fp8_scale_mode=scale_mode, outlier_mode=outlier_mode, **hmt_kwargs
        )
        assert result is native.return_value, (
            f"unexpected result for hmt_kwargs={hmt_kwargs}"
        )
        native.assert_called_with(
            *inputs, layout == "NHD", 1, method, -1.0, 2, 8, scale_mode, expected,
            outlier_mode, fallback_backend="bf16", fallback_qk_rotation="rh128",
            fallback_smooth_v=True, fallback_rotation_signs=None,
            fallback_rotation_mask=None, bf16_scores=False,
        )
    assert native.call_count == len(calls)


@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
def test_phhybrid_wrapper_disables_hmt_when_head_dim_not_supported(method, monkeypatch):
    native = Mock(return_value=object())
    monkeypatch.setattr(
        torch.ops, "deepklox", SimpleNamespace(sageattn_phhybrid=native, is_xe3p=lambda index: True)
    )
    monkeypatch.setattr(_pi, "_HAS_PHYBRID", True)
    monkeypatch.setattr(_pi, "_HAS_V3_PURE", True)
    monkeypatch.setattr(_pi, "_HAS_V3_HYBRID", True)
    monkeypatch.setattr(_pi, "_HMT_SUPPORTED_HEAD_DIMS", {method: ()})
    storage = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16)
    inputs = tuple(
        SimpleNamespace(
            device=torch.device("xpu:0"), dtype=storage.dtype,
            shape=storage.shape, ndim=storage.ndim, stride=storage.stride,
        )
        for _ in range(3)
    )
    for hmt_kwargs in ({}, {"hmt": True}):
        sageattn_phhybrid(*inputs, main_head_method=method, **hmt_kwargs)
        native.assert_called_with(
            *inputs, False, 1, method, -1.0, 2, 8, "per_head", False,
            "k", fallback_backend="bf16", fallback_qk_rotation="rh128",
            fallback_smooth_v=True, fallback_rotation_signs=None,
            fallback_rotation_mask=None, bf16_scores=False,
        )


@pytest.mark.parametrize(
    "method,feature", [("v3_pure", "_HAS_V3_PURE"), ("v3_hybrid", "_HAS_V3_HYBRID")]
)
def test_phhybrid_wrapper_hmt_requires_main_head_build(method, feature, monkeypatch):
    native = Mock()
    monkeypatch.setattr(torch.ops, "deepklox", SimpleNamespace(sageattn_phhybrid=native))
    monkeypatch.setattr(_pi, "_HAS_PHYBRID", True)
    monkeypatch.setattr(_pi, feature, False)
    q = torch.empty((1, 2, 128, 128), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match=f"main_head_method='{method}' requires"):
        sageattn_phhybrid(q, q, q, main_head_method=method, hmt=True)
    native.assert_not_called()


def _fp8_hmt_inputs(seed=2026, heads=4, seq=128):
    torch.manual_seed(seed)
    q = torch.randn(1, heads, seq, 128, dtype=torch.bfloat16, device="xpu")
    return q, torch.randn_like(q), torch.randn_like(q)


def _relative_l2(actual, reference):
    error = (actual.cpu().float() - reference).flatten(2).norm(dim=-1)
    return error / reference.flatten(2).norm(dim=-1).clamp_min(1e-8)


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_fp8_hmt_default_is_exact_and_opt_in_isolated(
    layout, scale_mode, fp8_hmt_env
):
    inputs = _fp8_hmt_inputs()
    inputs[1][:, -1] *= 8
    if layout == "NHD":
        inputs = tuple(t.transpose(1, 2).contiguous() for t in inputs)
    originals = tuple(t.clone() for t in inputs)
    kwargs = dict(tensor_layout=layout, fp8_scale_mode=scale_mode, outlier_heads=1)
    default = sageattn_phhybrid(*inputs, **kwargs)
    enabled = sageattn_phhybrid(*inputs, **kwargs, hmt=True)
    disabled = sageattn_phhybrid(*inputs, **kwargs, hmt=False)
    assert torch.equal(default, enabled)
    assert torch.equal(default, sageattn_phhybrid(*inputs, **kwargs))
    assert torch.equal(disabled, sageattn_phhybrid(*inputs, **kwargs, hmt=False))
    assert not torch.equal(default, disabled), "FP8 HMT must not be a no-op"
    for tensor, original in zip(inputs, originals):
        assert torch.equal(tensor, original), "HMT must not mutate Q/K/V"


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_native_fp8_hmt_default_and_per_call_isolation(
    layout, scale_mode, fp8_hmt_env
):
    inputs = _fp8_hmt_inputs()
    if layout == "NHD":
        inputs = tuple(t.transpose(1, 2).contiguous() for t in inputs)
    args = (*inputs, layout == "NHD", 1, "fp8", -1.0, 2, 8, scale_mode)
    default = torch.ops.deepklox.sageattn_phhybrid(*args)
    enabled = torch.ops.deepklox.sageattn_phhybrid(*args, hmt=True)
    disabled = torch.ops.deepklox.sageattn_phhybrid(*args, hmt=False)
    assert torch.equal(default, enabled)
    assert torch.equal(default, torch.ops.deepklox.sageattn_phhybrid(*args))
    assert not torch.equal(default, disabled)
    assert torch.equal(
        enabled,
        sageattn_phhybrid(
            *inputs, tensor_layout=layout, fp8_scale_mode=scale_mode, hmt=True
        ),
    )


@requires_cri
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_fp8_hmt_layouts_agree_bitwise(scale_mode, fp8_hmt_env):
    inputs = _fp8_hmt_inputs()
    inputs[1][:, 1] *= 8
    kwargs = dict(outlier_heads=1, fp8_scale_mode=scale_mode, hmt=True)
    hnd = sageattn_phhybrid(*inputs, **kwargs)
    nhd = sageattn_phhybrid(
        *(t.transpose(1, 2).contiguous() for t in inputs),
        tensor_layout="NHD",
        **kwargs,
    )
    assert nhd.shape == (1, 128, 4, 128)
    assert nhd.dtype == torch.bfloat16
    assert torch.isfinite(hnd).all() and torch.isfinite(nhd).all()
    assert torch.equal(hnd, nhd.transpose(1, 2).contiguous())


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
@pytest.mark.parametrize("dynamic", [False, True])
def test_phhybrid_fp8_hmt_preserves_noncontiguous_outlier_heads(
    layout, scale_mode, dynamic, fp8_hmt_env, monkeypatch
):
    q, k, v = _fp8_hmt_inputs(heads=6)
    outliers = [1, 4]
    # Constant high-amplitude rows would grow under FWHT; these two heads
    # must instead stay unrotated BF16, selected from the original K.
    k[:, outliers] = 32
    q[:, 2] *= 16  # Q must not participate in K-only head selection.
    dynamic_kwargs = (
        dict(dynamic_ratio=0.8, dynamic_kmin=0, dynamic_kmax=3)
        if dynamic else {}
    )
    inputs = (q, k, v)
    if layout == "NHD":
        inputs = tuple(t.transpose(1, 2).contiguous() for t in inputs)
    kwargs = dict(
        tensor_layout=layout,
        outlier_heads=3 if dynamic else len(outliers),
        fp8_scale_mode=scale_mode,
        **dynamic_kwargs,
    )
    baseline = sageattn_phhybrid(*inputs, **kwargs, hmt=False)
    enabled = sageattn_phhybrid(*inputs, **kwargs, hmt=True)
    if layout == "NHD":
        baseline, enabled = (t.transpose(1, 2) for t in (baseline, enabled))
    assert torch.isfinite(enabled).all()
    assert torch.equal(baseline[:, outliers], enabled[:, outliers])
    if dynamic:
        fixed = sageattn_phhybrid(
            *inputs,
            **{**kwargs, "outlier_heads": len(outliers), "dynamic_ratio": -1.0},
            hmt=True,
        )
        fixed = fixed.transpose(1, 2) if layout == "NHD" else fixed
        assert torch.equal(enabled, fixed)
    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    assert _relative_l2(enabled, reference)[:, outliers].max().item() < 0.02


@requires_cri
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
@pytest.mark.parametrize("channel_outliers", [False, True], ids=["normal", "channel-outliers"])
@pytest.mark.parametrize("seed", [17, 29])
def test_phhybrid_fp8_hmt_reference_accuracy(
    scale_mode, channel_outliers, seed, fp8_hmt_env, record_property
):
    q, k, v = _fp8_hmt_inputs(seed=seed)
    if channel_outliers:
        q[..., [0, 37, 91]] *= 6
        k[..., [0, 37, 91]] *= 6
    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    errors = {}
    for hmt in (False, True):
        out = sageattn_phhybrid(
            q, k, v, outlier_heads=0, fp8_scale_mode=scale_mode, hmt=hmt
        )
        assert out.shape == q.shape and out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        relative_l2 = _relative_l2(out, reference).max().item()
        errors[hmt] = relative_l2
        rmse = (out.cpu().float() - reference).square().mean().sqrt().item()
        cosine = torch.nn.functional.cosine_similarity(
            out.cpu().float().flatten(2), reference.flatten(2), dim=-1
        ).min().item()
        record_property(f"hmt_{hmt}_relative_l2", relative_l2)
        record_property(f"hmt_{hmt}_rmse", rmse)
        record_property(f"hmt_{hmt}_cosine", cosine)
        # A rotation changes rounding, not the reference attention. Neither
        # random nor channel-outlier inputs imply universal improvement.
        assert relative_l2 < (0.25 if channel_outliers else 0.15), (
            f"hmt={hmt}: relative_l2={relative_l2:.5f}, rmse={rmse:.5f}, "
            f"cosine={cosine:.5f}"
        )
        assert cosine > (0.96 if channel_outliers else 0.98)
    if channel_outliers:
        # Seeded regression only, not a general guarantee of HMT improvement.
        assert errors[True] < errors[False]


@requires_cri
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_fp8_hmt_coherent_rows_do_not_clip(scale_mode, fp8_hmt_env):
    levels = torch.linspace(0.25, 1, 128, device="xpu")
    q = levels.reshape(1, 1, 128, 1).expand(1, 2, 128, 128).to(torch.bfloat16).contiguous()
    k = q.flip(2).contiguous()
    channels = torch.linspace(-1, 1, 128, device="xpu")
    v = ((2 * k.float()[..., :1] - 1) * channels).to(torch.bfloat16)
    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    # Each same-sign row concentrates into one FWHT component with sqrt(D)
    # peak growth. Reusing the unmodified FP8 scale clips it and flattens logits.
    for hmt in (False, True):
        out = sageattn_phhybrid(
            q, k, v, outlier_heads=0, fp8_scale_mode=scale_mode, hmt=hmt
        )
        assert torch.isfinite(out).all()
        error = _relative_l2(out, reference).max().item()
        assert error < 0.10, f"hmt={hmt}: coherent-row relative_l2={error:.5f}"


@requires_cri
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_fp8_hmt_leaves_value_basis_unchanged(scale_mode, fp8_hmt_env):
    q, k, v = _fp8_hmt_inputs()
    channels = torch.linspace(-1, 1, 128, device="xpu").to(torch.bfloat16)
    v.copy_(channels)
    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    for hmt in (False, True):
        out = sageattn_phhybrid(
            q, k, v, outlier_heads=0, fp8_scale_mode=scale_mode, hmt=hmt
        )
        assert torch.isfinite(out).all()
        assert _relative_l2(out, reference).max().item() < 0.06


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.skipif(not _HAS_V3_PURE, reason="V3 pure main-head method not built")
def test_phhybrid_v3_pure_main_preserves_bf16_outlier(layout):
    torch.manual_seed(2027)
    batch, heads, seq, dim = 1, 4, 512, 128
    outlier_head = 1
    main_heads = [head for head in range(heads) if head != outlier_head]
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    k[:, outlier_head] *= 8
    reference = _reference(q.cpu(), k.cpu(), v.cpu())

    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
    else:
        q_in, k_in, v_in = q, k, v
    out = sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        tensor_layout=layout,
        outlier_heads=1,
        main_head_method="v3_pure",
    )
    torch.xpu.synchronize()
    out_hnd = out if layout == "HND" else out.permute(0, 2, 1, 3).contiguous()
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    main_cosine = torch.nn.functional.cosine_similarity(
        out_hnd[:, main_heads].cpu().float().flatten(2),
        reference[:, main_heads].flatten(2),
        dim=-1,
    )
    assert main_cosine.min().item() >= 0.85
    outlier_error = (
        out_hnd[:, outlier_head].cpu().float() - reference[:, outlier_head]
    ).norm()
    outlier_norm = reference[:, outlier_head].norm().clamp_min(1e-8)
    assert (outlier_error / outlier_norm).item() < 0.02


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.skipif(not _HAS_V3_PURE, reason="V3 pure main-head method not built")
def test_phhybrid_v3_pure_noncontiguous_outliers(layout):
    torch.manual_seed(2028)
    batch, heads, seq, dim = 1, 6, 512, 128
    outlier_heads = [1, 4]
    main_heads = [h for h in range(heads) if h not in outlier_heads]
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for oh in outlier_heads:
        k[:, oh] *= 8
    reference = _reference(q.cpu(), k.cpu(), v.cpu())

    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
    else:
        q_in, k_in, v_in = q, k, v
    out = sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        tensor_layout=layout,
        outlier_heads=len(outlier_heads),
        main_head_method="v3_pure",
    )
    torch.xpu.synchronize()
    out_hnd = out if layout == "HND" else out.permute(0, 2, 1, 3).contiguous()
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    main_cosine = torch.nn.functional.cosine_similarity(
        out_hnd[:, main_heads].cpu().float().flatten(2),
        reference[:, main_heads].flatten(2),
        dim=-1,
    )
    assert main_cosine.min().item() >= 0.85
    for oh in outlier_heads:
        outlier_error = (
            out_hnd[:, oh].cpu().float() - reference[:, oh]
        ).norm()
        outlier_norm = reference[:, oh].norm().clamp_min(1e-8)
        assert (outlier_error / outlier_norm).item() < 0.02


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.skipif(not _HAS_V3_HYBRID, reason="V3 hybrid main-head method not built")
def test_phhybrid_v3_hybrid_main_preserves_bf16_outlier(layout):
    torch.manual_seed(2027)
    batch, heads, seq, dim = 1, 4, 512, 128
    outlier_head = 1
    main_heads = [head for head in range(heads) if head != outlier_head]
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    k[:, outlier_head] *= 8
    reference = _reference(q.cpu(), k.cpu(), v.cpu())

    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
    else:
        q_in, k_in, v_in = q, k, v
    out = sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        tensor_layout=layout,
        outlier_heads=1,
        main_head_method="v3_hybrid",
    )
    torch.xpu.synchronize()
    out_hnd = out if layout == "HND" else out.permute(0, 2, 1, 3).contiguous()
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    main_cosine = torch.nn.functional.cosine_similarity(
        out_hnd[:, main_heads].cpu().float().flatten(2),
        reference[:, main_heads].flatten(2),
        dim=-1,
    )
    assert main_cosine.min().item() >= 0.85
    outlier_error = (
        out_hnd[:, outlier_head].cpu().float() - reference[:, outlier_head]
    ).norm()
    outlier_norm = reference[:, outlier_head].norm().clamp_min(1e-8)
    assert (outlier_error / outlier_norm).item() < 0.02


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.skipif(not _HAS_V3_HYBRID, reason="V3 hybrid main-head method not built")
def test_phhybrid_v3_hybrid_noncontiguous_outliers(layout):
    torch.manual_seed(2028)
    batch, heads, seq, dim = 1, 6, 512, 128
    outlier_heads = [1, 4]
    main_heads = [h for h in range(heads) if h not in outlier_heads]
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for oh in outlier_heads:
        k[:, oh] *= 8
    reference = _reference(q.cpu(), k.cpu(), v.cpu())

    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
    else:
        q_in, k_in, v_in = q, k, v
    out = sageattn_phhybrid(
        q_in,
        k_in,
        v_in,
        tensor_layout=layout,
        outlier_heads=len(outlier_heads),
        main_head_method="v3_hybrid",
    )
    torch.xpu.synchronize()
    out_hnd = out if layout == "HND" else out.permute(0, 2, 1, 3).contiguous()
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    main_cosine = torch.nn.functional.cosine_similarity(
        out_hnd[:, main_heads].cpu().float().flatten(2),
        reference[:, main_heads].flatten(2),
        dim=-1,
    )
    assert main_cosine.min().item() >= 0.85
    for oh in outlier_heads:
        outlier_error = (
            out_hnd[:, oh].cpu().float() - reference[:, oh]
        ).norm()
        outlier_norm = reference[:, oh].norm().clamp_min(1e-8)
        assert (outlier_error / outlier_norm).item() < 0.02


def test_phhybrid_rejects_unknown_layout():
    q = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="tensor_layout"):
        sageattn_phhybrid(q, q, q, tensor_layout="XYZ")


def test_phhybrid_rejects_unknown_main_head_method():
    q = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="main_head_method"):
        sageattn_phhybrid(q, q, q, main_head_method="unknown")


def test_phhybrid_rejects_unknown_outlier_mode():
    q = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="outlier_mode"):
        sageattn_phhybrid(q, q, q, outlier_mode="invalid")


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("hmt", [False, True])
def test_phhybrid_native_rejects_partition_capacity_overflow(layout, hmt):
    shape = (1, 129, 17, 128) if layout == "HND" else (1, 17, 129, 128)
    q = torch.empty(shape, dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError, match="head count must be <= 128"):
        torch.ops.deepklox.sageattn_phhybrid(q, q, q, layout == "NHD", 1, "fp8", hmt=hmt)


@requires_cri
@pytest.mark.parametrize("method", ["fp8", "v3_pure", "v3_hybrid"])
def test_phhybrid_k_outliers(method):
    if method == "v3_pure" and not _HAS_V3_PURE:
        pytest.skip("V3 pure main-head method not built")
    if method == "v3_hybrid" and not _HAS_V3_HYBRID:
        pytest.skip("V3 hybrid main-head method not built")
    torch.manual_seed(42)
    batch, heads, seq, dim = 1, 4, 512, 128
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)

    # Inject large outlier in head 3 for K
    k[:, 3] *= 10.0

    out = sageattn_phhybrid(
        q, k, v,
        tensor_layout="HND",
        outlier_heads=1,
        main_head_method=method,
    )
    torch.xpu.synchronize()
    assert out.shape == (batch, heads, seq, dim)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()


def test_phhybrid_rejects_unknown_fp8_scale_mode():
    q = torch.empty((1, 4, 512, 128), dtype=torch.bfloat16, device="cpu")
    with pytest.raises(ValueError, match="fp8_scale_mode"):
        sageattn_phhybrid(q, q, q, fp8_scale_mode="invalid")


@requires_cri
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("scale_mode", ["per_head", "per_tensor"])
def test_phhybrid_fp8_scale_modes(layout, scale_mode):
    torch.manual_seed(2026)
    batch, heads, seq, dim = 1, 4, 512, 128
    q = torch.randn(batch, heads, seq, dim, dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    k[:, -1] *= 8

    reference = _reference(q.cpu(), k.cpu(), v.cpu())
    if layout == "NHD":
        q_in = q.permute(0, 2, 1, 3).contiguous()
        k_in = k.permute(0, 2, 1, 3).contiguous()
        v_in = v.permute(0, 2, 1, 3).contiguous()
        out = sageattn_phhybrid(q_in, k_in, v_in, tensor_layout="NHD",
                                outlier_heads=1, main_head_method="fp8",
                                fp8_scale_mode=scale_mode)
        torch.xpu.synchronize()
        out_hnd = out.permute(0, 2, 1, 3).contiguous()
    else:
        out = sageattn_phhybrid(q, k, v, tensor_layout="HND", outlier_heads=1,
                                main_head_method="fp8", fp8_scale_mode=scale_mode)
        torch.xpu.synchronize()
        out_hnd = out

    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert out.shape == (batch, seq, heads, dim) if layout == "NHD" else (batch, heads, seq, dim)

    error = (out_hnd.cpu().float() - reference).flatten(2).norm(dim=-1)
    reference_norm = reference.flatten(2).norm(dim=-1).clamp_min(1e-8)
    relative_l2 = error / reference_norm
    assert relative_l2[:, :-1].max().item() < 0.15
    assert relative_l2[:, -1].max().item() < 0.02
