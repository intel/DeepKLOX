# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Quant / compute split: format table and the two-step API.

``sageattn_quantize`` produces operands without running attention;
``sageattn_attention`` attends them without re-quantizing. These tests pin the
parts that need no device:

- the format table is total over the five legal shapes and self-consistent,
- an unsupported format explains itself instead of half-splitting,
- the padded extents come from the format, not from the caller,
- the attention step forwards every argument a ring block needs,
- the operands' layout and the output layout are independent.

The device-dependent accuracy path is covered by ``test_sageattn_v3.py`` and
``test_sageattn_v3_hybrid.py``; the split must reproduce those results exactly,
because ``sageattn_attention`` runs the same kernel the ``prequant_accumulate``
merge path does with ``first=True``.

Usage:
    python -m pytest tests/test_sageattn_quant_split.py -v
"""

import os

import pytest
import torch

from deepklox import sageattn, sageattn_quantized
from deepklox import sageattn_attention, sageattn_format_info, sageattn_formats
from deepklox import sageattn_quantize
from deepklox.sageattn_interface import (
    _HAS_V1,
    _HAS_V2,
    _HAS_V3_HYBRID,
    _HAS_V3_PURE,
    _is_cri,
)

requires_cri = pytest.mark.skipif(
    not torch.xpu.is_available() or not _is_cri(),
    reason="quant/compute split needs CRI (Xe3P)",
)

requires_v3_pure = pytest.mark.skipif(
    not _HAS_V3_PURE,
    reason="built without SageAttention V3 pure (DEEPKLOX_SAGEATTN_V3=1)",
)

requires_v2 = pytest.mark.skipif(
    not _HAS_V2,
    reason="built without the V2 family (DEEPKLOX_SAGEATTN_V2=1)",
)

requires_v3_hybrid = pytest.mark.skipif(
    not _HAS_V3_HYBRID,
    reason="built without SageAttention V3 Hybrid "
    "(DEEPKLOX_SAGEATTN_V3_HYBRID=1)",
)

requires_v1 = pytest.mark.skipif(
    not _HAS_V1,
    reason="built without SageAttention V1 (DEEPKLOX_SAGEATTN_V1=1)",
)

_NOT_COMPILED_MARKER = "was not compiled"


def _or_skip(fn, *args, **kwargs):
    """Call ``fn``, skipping when this build stubbed the config out.

    ``_HAS_V2`` only says the binding exists; it does not say which V2 configs
    were instantiated. A build with ``DEEPKLOX_SAGEATTN_V2_BACKENDS=fp8`` still
    exposes ``sageattn_v2``/``sageattn_mxfp8_quantize``, but their MXFP8
    launchers are generated stubs that raise "... was not compiled ...". The
    build scope is only observable by trying, so skip on exactly that error and
    let every other failure through, matching
    ``tests/test_sageattn_v2.py::_sageattn_or_skip``.
    """
    try:
        return fn(*args, **kwargs)
    except RuntimeError as err:
        if _NOT_COMPILED_MARKER not in str(err):
            raise
        pytest.skip(
            "not compiled into this build (set DEEPKLOX_SAGEATTN_HEAD_DIMS / "
            "DEEPKLOX_SAGEATTN_V2_HEAD_DIMS, DEEPKLOX_SAGEATTN_DTYPES and "
            f"DEEPKLOX_SAGEATTN_V2_BACKENDS to include it): {err}"
        )

# Formats whose operands the split can carry today, and the head dims each one
# serves. Everything else is still fused in its own entry point.
SPLITTABLE = {
    "mxfp4_mxfp8": (128, 256),
    "mxfp4": (128,),
    "mxfp8": (64, 128, 256),
    "int8_mxfp8": (64, 128, 256),
}
# Which build family implements each splittable format. A selective build (e.g.
# `--sageattn-only=v3-hybrid`) only registers that family's shared quantizers,
# so a format test must skip rather than fail when its family is absent.
FORMAT_FAMILY = {
    "mxfp4_mxfp8": "v3_hybrid",
    "mxfp4": "v3_pure",
    "mxfp8": "v2",
    "int8_mxfp8": "v1",
}
FAMILY_MARK = {
    "v3_hybrid": requires_v3_hybrid,
    "v3_pure": requires_v3_pure,
    "v2": requires_v2,
    "v1": requires_v1,
}
# One pytest.param per format, carrying the skip mark of the family that owns
# its quantizer bindings.
SPLITTABLE_PARAMS = [
    pytest.param(fmt, marks=FAMILY_MARK[FORMAT_FAMILY[fmt]])
    for fmt in SPLITTABLE
]
# Formats still quantizing inside their own entry point, and deprecated on top.
FUSED_ONLY = ("fp8_block64_fp8v",)
DEPRECATED = ("fp8_block64_fp8v",)


# ---------------------------------------------------------------------------
# Device-free contract checks
# ---------------------------------------------------------------------------


def test_format_table_is_total_and_consistent():
    """Every legal shape is listed exactly once, with a complete contract."""
    fmts = sageattn_formats()
    assert len(fmts) == 5, fmts
    assert len(set(fmts)) == len(fmts)

    shapes = set()
    for name in fmts:
        info = sageattn_format_info(name)
        for key in ("engine", "qk", "pv", "qk_scale", "pv_scale",
                    "alignment", "head_dims"):
            assert key in info, (name, key)
        # The four format fields must be unique across the table, otherwise
        # the C++ engine lookup would be order-dependent.
        shape = (info["qk"], info["pv"], info["qk_scale"], info["pv_scale"])
        assert shape not in shapes, f"duplicate format shape {shape} at {name}"
        shapes.add(shape)


def test_unknown_format_lists_the_valid_ones():
    with pytest.raises(ValueError) as err:
        sageattn_format_info("mxfp9")
    assert "mxfp4" in str(err.value)


@pytest.mark.parametrize("fmt", FUSED_ONLY)
def test_fused_only_formats_refuse_to_split(fmt):
    """A format without a separate quantizer must not silently half-split."""
    q = k = v = torch.empty(0)  # never reached; the check is up front
    with pytest.raises(NotImplementedError) as err:
        sageattn_quantize(q, k, v, fmt=fmt)
    message = str(err.value)
    assert "mxfp4_mxfp8" in message, (
        "the error should name a format that can be split"
    )


def test_attention_rejects_a_non_operand_argument():
    with pytest.raises(TypeError) as err:
        sageattn_attention(("q", "k", "v"))
    assert "sageattn_quantized" in str(err.value)


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


def _mk(heads, sq, skv, dim, layout="HND"):
    torch.manual_seed(0)
    if layout == "NHD":
        shape_q = (1, sq, heads, dim)
        shape_kv = (1, skv, heads, dim)
    else:
        shape_q = (1, heads, sq, dim)
        shape_kv = (1, heads, skv, dim)
    return (
        torch.randn(shape_q, dtype=torch.bfloat16, device="xpu"),
        torch.randn(shape_kv, dtype=torch.bfloat16, device="xpu"),
        torch.randn(shape_kv, dtype=torch.bfloat16, device="xpu"),
    )


@requires_cri
@pytest.mark.parametrize("fmt", SPLITTABLE_PARAMS)
def test_quantize_reports_format_derived_padding(fmt):
    """Padding is a property of the format, so the caller never guesses it."""
    dim = SPLITTABLE[fmt][0]
    q, k, v = _mk(2, 100, 300, dim)
    operands = sageattn_quantize(q, k, v, fmt=fmt)

    assert isinstance(operands, sageattn_quantized)
    # Every format now exposes the same six independent buffers, so a caller
    # can move or cache operands without knowing which engine produced them.
    assert len(operands.buffers()) == 6
    if fmt == "int8_mxfp8":
        # Q is padded to one kernel Q tile; K/V to the 64-token scale block.
        tile_q = 512 if dim == 128 else 256 if dim == 256 else 128
        assert operands.padded_seq_q == -(-100 // tile_q) * tile_q
        assert operands.padded_seq_kv == -(-300 // 64) * 64
    else:
        alignment = sageattn_format_info(fmt)["alignment"]
        assert operands.padded_seq_q == -(-100 // alignment) * alignment
        assert operands.padded_seq_kv == -(-300 // alignment) * alignment
    assert operands.head_dim == dim
    assert operands.layout == "HND"


@requires_cri
@requires_v1
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_v1_split_matches_the_fused_entry(layout):
    """INT8 QK + MXFP8 PV operands reproduce the fused V1 entry.

    ``_HAS_V1`` only says the binding exists. A build with
    ``DEEPKLOX_SAGEATTN_HEAD_DIMS=64`` or ``DEEPKLOX_SAGEATTN_DTYPES=fp16``
    still exports ``sageattn_v1_quantize``/``sageattn_v1_attend``, but the
    D=128/BF16 launchers are generated stubs that raise "was not compiled", so
    this has to skip on exactly that error like the V2 case below.
    """
    q, k, v = _mk(2, 100, 300, 128, layout=layout)
    expected = _or_skip(sageattn, q, k, v, tensor_layout=layout,
                        precision="v1")
    operands = _or_skip(sageattn_quantize, q, k, v, fmt="int8_mxfp8",
                        tensor_layout=layout)
    actual = _or_skip(sageattn_attention, operands, tensor_layout=layout)
    assert torch.equal(actual, expected)


@requires_cri
@requires_v3_pure
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_split_matches_the_fused_entry(layout):
    """quantize + attention must equal the combined entry point."""
    from deepklox import sageattn_v3

    q, k, v = _mk(2, 128, 256, 128, layout=layout)
    expected = sageattn_v3(q, k, v, tensor_layout=layout)
    operands = sageattn_quantize(q, k, v, fmt="mxfp4",
                                 tensor_layout=layout)
    actual = _or_skip(sageattn_attention, operands, tensor_layout=layout)
    assert torch.equal(actual, expected)


@requires_cri
@requires_v3_pure
def test_operand_set_is_reusable_across_callers():
    """One quantize serves several attention calls, which is the point of the
    split: the K/V payload is ~4x smaller than BF16 and need not be rebuilt.
    """
    q, k, v = _mk(2, 128, 256, 128)
    operands = sageattn_quantize(q, k, v, fmt="mxfp4")
    first = sageattn_attention(operands)
    second = sageattn_attention(operands)
    assert torch.equal(first, second)


@requires_cri
@requires_v3_pure
def test_output_layout_is_independent_of_operand_layout():
    """The payload layout and the output layout are separate concerns."""
    q, k, v = _mk(2, 128, 256, 128)
    operands = sageattn_quantize(q, k, v, fmt="mxfp4",
                                 tensor_layout="HND")
    nhd = sageattn_attention(operands, tensor_layout="NHD")
    hnd = sageattn_attention(operands, tensor_layout="HND")
    assert nhd.shape == (1, 128, 2, 128)
    assert hnd.shape == (1, 2, 128, 128)
    assert torch.equal(nhd, hnd.transpose(1, 2).contiguous())


@requires_cri
@requires_v3_pure
def test_return_lse_is_log2_domain():
    """The split returns the same LSE the ring-attention merge consumes."""
    from deepklox import sageattn_v3

    q, k, v = _mk(2, 128, 256, 128)
    _out, lse = sageattn_v3(q, k, v, return_lse=True)
    operands = sageattn_quantize(q, k, v, fmt="mxfp4")
    _out2, lse2 = sageattn_attention(operands, return_lse=True)
    assert torch.equal(lse, lse2)


@requires_cri
@requires_v3_hybrid
def test_hybrid_format_serves_head_dim_256():
    """Hybrid accepts D=256, pure does not; the table encodes that."""
    assert 256 in sageattn_format_info("mxfp4_mxfp8")["head_dims"]
    assert 256 not in sageattn_format_info("mxfp4")["head_dims"]

    q, k, v = _mk(2, 128, 128, 256)
    operands = sageattn_quantize(q, k, v, fmt="mxfp4_mxfp8")
    out = sageattn_attention(operands)
    assert out.shape == (1, 2, 128, 256)
    assert torch.isfinite(out).all()


# ---------------------------------------------------------------------------
# V2 MXFP8: the loosest of the splittable formats
# ---------------------------------------------------------------------------


@requires_cri
@requires_v2
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_v2_split_matches_the_fused_entry(layout, dtype):
    """The V2 split equals the fused entry, including its output dtype.

    V2, unlike the V3 engines, preserves the caller's dtype (fp16 in -> fp16
    out) and smooths V by default, so both are part of the contract this pins.
    """
    from deepklox import sageattn

    h, sq, skv, dim = 4, 128, 256, 128
    if layout == "NHD":
        shape_q, shape_kv = (1, sq, h, dim), (1, skv, h, dim)
    else:
        shape_q, shape_kv = (1, h, sq, dim), (1, h, skv, dim)
    torch.manual_seed(0)
    q = torch.randn(shape_q, dtype=dtype, device="xpu")
    k = torch.randn(shape_kv, dtype=dtype, device="xpu")
    v = torch.randn(shape_kv, dtype=dtype, device="xpu")

    fused = _or_skip(sageattn, q, k, v, tensor_layout=layout,
                      precision="mxfp8")
    operands = _or_skip(sageattn_quantize, q, k, v, fmt="mxfp8",
                                 tensor_layout=layout)
    actual = _or_skip(sageattn_attention, operands, tensor_layout=layout)
    assert actual.dtype == fused.dtype
    assert torch.equal(actual, fused)


@requires_cri
@requires_v2
def test_v2_split_supports_gqa():
    """V2 serves GQA, which the V3 formats cannot express at all."""
    from deepklox import sageattn

    h, hkv, sq, skv, dim = 8, 2, 128, 256, 128
    torch.manual_seed(0)
    q = torch.randn((1, sq, h, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((1, skv, hkv, dim), dtype=torch.bfloat16, device="xpu")
    v = torch.randn((1, skv, hkv, dim), dtype=torch.bfloat16, device="xpu")

    fused = _or_skip(sageattn, q, k, v, tensor_layout="NHD",
                      precision="mxfp8")
    operands = _or_skip(sageattn_quantize, q, k, v, fmt="mxfp8",
                                 tensor_layout="NHD")
    assert operands.heads == h and operands.heads_kv == hkv
    assert torch.equal(
        _or_skip(sageattn_attention, operands, tensor_layout="NHD"), fused
    )


@requires_cri
@requires_v2
def test_v2_operands_are_six_independent_buffers():
    """MXFP8 quantizes one operand per call, so nothing is packed together."""
    q = torch.randn((1, 2, 128, 128), dtype=torch.bfloat16, device="xpu")
    operands = _or_skip(sageattn_quantize, q, q, q, fmt="mxfp8",
                                 tensor_layout="HND")
    assert len(operands.buffers()) == 6
    for buf in operands.buffers():
        assert buf.dtype == torch.uint8
    # The six buffers are genuinely separate allocations now, not slices of one
    # workspace, which is what lets them be produced on different ranks.
    assert len({buf.data_ptr() for buf in operands.buffers()}) == 6


@requires_cri
@requires_v2
def test_v2_quantize_accepts_strided_views():
    """Every accepted view must quantize like its contiguous copy.

    The entry only requires ``stride(3) == 1``, so a fused-QKV projection view
    (sequence and head pitches larger than packed) and a stepped sequence slice
    are both legal inputs. Whether they are *read* correctly is a separate
    question: the kernel walks the source with explicit pitches, and a pitch
    taken from the packed shape instead of the tensor returns data from the
    wrong rows while still producing a plausible-looking buffer.

    Comparing against ``.contiguous()`` is what makes that visible -- the two
    hold the same values, so any difference is the quantizer's, not the data's.
    ``H``/``S`` here are the values this test passes; each case is built so they
    agree with the view's own extents, because mismatched extents would make the
    comparison meaningless.
    """
    from deepklox import _C

    dim = 128
    h, sq = 8, 256

    def quantize(t, nhd, heads, seq, kind=0):
        flags = torch.empty(0, device=t.device)
        mask = torch.empty(0, dtype=torch.int32, device=t.device)
        return _C.sageattn_mxfp8_quantize(
            t, kind, nhd, 1, heads, seq, dim, False, flags, mask, False
        )

    def assert_same(view, nhd, heads, seq, label, kind=0):
        got = quantize(view, nhd, heads, seq, kind)
        want = quantize(view.contiguous(), nhd, heads, seq, kind)
        for i, name in enumerate(("payload", "scale")):
            assert torch.equal(got[i], want[i]), (
                f"{label}: {name} differs from the contiguous copy"
            )

    # 1. Channel-contiguous projection view: [1, S, 3, H, D] -> one slot.
    #    Sequence pitch is 3*H*D and head pitch is D, so both differ from the
    #    packed HND pitches. Read as NHD, which is the layout these views have.
    qkv = torch.randn((1, sq, 3, h, dim), dtype=torch.bfloat16, device="xpu")
    proj = qkv[:, :, 0]
    assert not proj.is_contiguous() and proj.stride(3) == 1
    assert_same(proj, True, h, sq, "projection view (Q)")
    assert_same(proj, True, h, sq, "projection view (V)", kind=2)

    # 2. Stepped sequence slice: every other row of a 2x-long sequence. Read as
    #    HND, where the sequence pitch is 2*D instead of D.
    long_seq = torch.randn(
        (1, h, sq * 2, dim), dtype=torch.bfloat16, device="xpu"
    )
    stepped = long_seq[:, :, ::2]
    assert not stepped.is_contiguous() and stepped.stride(3) == 1
    assert_same(stepped, False, h, sq, "stepped sequence (Q)")

    # 3. A view whose sequence pitch is BOTH stepped and non-packed. Built as
    #    NHD memory (sequence outermost) then read as NHD, so the extents stay
    #    H=h / S=sq and the pitches are the only thing that varies.
    wide = torch.randn(
        (1, sq * 2, h, dim), dtype=torch.bfloat16, device="xpu"
    )
    both = wide[:, ::2]
    assert not both.is_contiguous() and both.stride(3) == 1
    assert both.shape == (1, sq, h, dim)
    assert_same(both, True, h, sq, "stepped sequence, NHD pitches (Q)")
    assert_same(both, True, h, sq, "stepped sequence, NHD pitches (V)", kind=2)


@requires_cri
def test_mxfp8_quantize_guards_the_input_device():
    """A foreign-device operand is rejected, not submitted to this stream.

    The entry takes its queue from the *current* device, so accepting an
    XPU-1 tensor while XPU 0 is current would hand device-1 pointers to
    device-0's queue. Nothing in the result says so -- it either faults or
    quietly reads another allocation.
    """
    from deepklox import _C

    if torch.xpu.device_count() < 2:
        pytest.skip("needs two XPU devices")

    q = torch.randn((1, 2, 64, 128), dtype=torch.bfloat16, device="xpu:0")
    other = torch.randn((1, 2, 64, 128), dtype=torch.bfloat16, device="xpu:1")
    flags = torch.empty(0, device=q.device)
    mask = torch.empty(0, dtype=torch.int32, device=q.device)
    with pytest.raises(RuntimeError, match="same device|device"):
        _C.sageattn_mxfp8_quantize(
            q, 3, False, 1, 2, 64, 128, False, flags, mask, False,
            partner=other, partner_heads=2, partner_seq_len=64,
        )


@requires_cri
@requires_v3_pure
@requires_v3_hybrid
@pytest.mark.parametrize("hmt", [False, True])
def test_mxfp4_qk_pair_matches_fused(hmt):
    """The MXFP4 Q/K split entry reproduces the fused quantizer bit for bit.

    Both transform settings must match: the fused dispatch picks a different
    Q/K kernel for hmt and for the plain path, and they do NOT emit the same
    bytes, so reproducing only one of them would silently change results.

    `_C.sageattn_mxfp4_quantize` and `_C.sageattn_v3_quantize` are registered
    under the V3-pure build flag, so this needs pure as well as the Hybrid
    engine whose bytes it compares against.
    """
    from deepklox import _C

    h, seq, dim = 8, 256, 128
    torch.manual_seed(0)
    q = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    v = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")

    split = _C.sageattn_mxfp4_quantize(
        q, 0, False, 1, h, seq, dim, 1 if hmt else 0,
        partner=k, partner_seq_len=seq,
    )
    fused = _C.sageattn_v3_quantize(q, k, v, False, hmt)
    for got, want in zip(split, (fused[0], fused[1], fused[2], fused[3])):
        assert torch.equal(got, want)


@requires_cri
@requires_v3_hybrid
@requires_v2
def test_hybrid_v_matches_mxfp8_quantizer():
    """Hybrid's V is plain unsmoothed MXFP8, so the MXFP8 entry serves it.

    This is what lets the Hybrid split quantize all three operands separately
    instead of falling back to the fused entry just to obtain V.

    `_C.sageattn_mxfp8_quantize` is registered only when V2 is built, so the
    comparison needs both families; a Hybrid-only build skips instead of
    failing with AttributeError.
    """
    from deepklox import _C

    h, seq, dim = 8, 256, 128
    torch.manual_seed(0)
    v = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")

    v_data, v_scale, v_mean = _C.sageattn_mxfp8_quantize(
        v, 2, False, 1, h, seq, dim, False,
        torch.empty(0, device=v.device),
        torch.empty(0, dtype=torch.int32, device=v.device), False)
    hybrid = _C.sageattn_v3_hybrid_quantize(v, v, v, False, False)
    assert torch.equal(v_data, hybrid[4])
    assert torch.equal(v_scale, hybrid[5])
    assert v_mean.numel() == 0


@requires_cri
@requires_v2
def test_v2_quantize_is_per_tensor():
    """Each operand can be quantized on its own, in any order."""
    from deepklox import _C

    h, sq, skv, dim = 4, 128, 256, 128
    torch.manual_seed(0)
    q = torch.randn((2, h, sq, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((2, h, skv, dim), dtype=torch.bfloat16, device="xpu")
    v = torch.randn((2, h, skv, dim), dtype=torch.bfloat16, device="xpu")

    ops = _or_skip(sageattn_quantize, q, k, v, fmt="mxfp8",
                   tensor_layout="HND", bf16_scores=True)
    # Match the auto default: rh128 rotates Q/K on CRI at head_dim 128, and
    # passing the same signs is what makes this a like-for-like comparison.
    from deepklox.sageattn_interface import _v2_rotation_tensors
    rot_signs, rot_mask = _v2_rotation_tensors(q.device, dim, "auto", 42)
    rotate = rot_signs.numel() > 0
    q_data, q_scale, per_q_mean = _C.sageattn_mxfp8_quantize(
        q, 0, False, 2, h, sq, dim, rotate, rot_signs, rot_mask, True)
    # interleave_keys mirrors the layout the V2 wrapper requests for its own
    # operands; the entry defaults to the plain order the Hybrid engine uses.
    v_data, v_scale, v_mean = _C.sageattn_mxfp8_quantize(
        v, 2, False, 2, h, skv, dim, False, rot_signs, rot_mask, True,
        interleave_keys=True)

    assert torch.equal(q_data, ops.q_data)
    assert torch.equal(q_scale, ops.q_scale)
    assert torch.equal(v_data, ops.v_data)
    assert torch.equal(v_scale, ops.v_scale)
    assert torch.equal(v_mean, ops.v_mean)
    # Default split is FP32-score V (plain order); the interleaved order above
    # is only for the opt-in BF16-score kernel.
    ops_plain = _or_skip(sageattn_quantize, q, k, v, fmt="mxfp8",
                         tensor_layout="HND")
    v_plain, v_scale_plain, v_mean_plain = _C.sageattn_mxfp8_quantize(
        v, 2, False, 2, h, skv, dim, False, rot_signs, rot_mask, True,
        interleave_keys=False)
    assert torch.equal(v_plain, ops_plain.v_data)
    assert torch.equal(v_scale_plain, ops_plain.v_scale)
    assert torch.equal(v_mean_plain, ops_plain.v_mean)
    # Only V smooths, so Q reports an empty mean and a fixed three-tensor arity.
    assert per_q_mean.numel() == 0


@requires_cri
@requires_v3_pure
def test_mxfp4_hmt_rejected_above_head_dim_128():
    """hmt exists only at D=128, so asking for it elsewhere must raise.

    The fused entry silently skips hmt when head_dim != 128. If the split
    accepted transform=1 anyway it would emit an untransformed payload while
    the caller believes the transform ran -- a silent numerics change rather
    than a loud failure.
    """
    from deepklox import _C

    h, seq, dim = 4, 128, 256
    torch.manual_seed(0)
    q = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="head_dim 128"):
        _C.sageattn_mxfp4_quantize(
            q, 0, False, 1, h, seq, dim, 1,
            partner=k, partner_seq_len=seq,
        )
    # transform=0 stays available at D=256.
    got = _C.sageattn_mxfp4_quantize(
        q, 0, False, 1, h, seq, dim, 0,
        partner=k, partner_seq_len=seq,
    )
    assert len(got) == 4


@requires_cri
@requires_v2
@pytest.mark.parametrize("gqa", [False, True])
@pytest.mark.parametrize("unequal", [False, True])
def test_v2_qk_fused_kind_matches_two_calls(gqa, unequal):
    """kind=3 quantizes Q and K in ONE launch and emits the same bytes.

    Fusing matters because the second launch pays full ramp-up for the second
    half of the work (~3.8% end to end). It must not change results, and it has
    to carry each operand's own heads and sequence length -- GQA and unequal
    Sq/Skv are exactly where a shared job array would go wrong.
    """
    from deepklox import _C
    from deepklox.sageattn_interface import _v2_rotation_tensors

    h, hkv = (8, 2) if gqa else (8, 8)
    sq, skv, dim = 256, 384 if unequal else 256, 128
    torch.manual_seed(0)
    q = torch.randn((1, sq, h, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((1, skv, hkv, dim), dtype=torch.bfloat16, device="xpu")
    signs, mask = _v2_rotation_tensors(q.device, dim, "auto", 42)

    args = (True, 1, h, sq, dim, True, signs, mask, True, 1)
    q_data, q_scale, _ = _C.sageattn_mxfp8_quantize(q, 0, *args)
    k_data, k_scale, _ = _C.sageattn_mxfp8_quantize(
        k, 1, True, 1, hkv, skv, dim, True, signs, mask, True, 1)
    fused = _C.sageattn_mxfp8_quantize(
        q, 3, *args, partner=k, partner_heads=hkv, partner_seq_len=skv)

    assert len(fused) == 4
    for got, want in zip(fused, (q_data, q_scale, k_data, k_scale)):
        assert torch.equal(got, want)


@requires_cri
@requires_v2
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_v2_nhd_rotated_pair_keeps_lane_head_and_tail_order(dtype):
    from deepklox import _C

    def impulses(seq, heads, offset):
        x = torch.zeros((1, seq, heads, 128), device="xpu", dtype=dtype)
        row = torch.arange(seq, device=x.device)[:, None]
        head = torch.arange(heads, device=x.device)[None, :]
        channel = (row + head + offset) % 128
        x.scatter_(3, channel[None, :, :, None], 11.3125)
        return x, channel.T

    q, qi = impulses(65, 8, 0)
    k, ki = impulses(67, 4, 64)
    words = torch.tensor([0xA173E205, 0x496B82FC, 0xD2BC0549, 0x7E10A6B3])
    bits = (words[:, None] >> torch.arange(32)) & 1
    signs = (1 - 2 * bits.flatten()).to(device=q.device, dtype=torch.float32)
    mask = words.to(device=q.device, dtype=torch.int32)
    qp, qs, kp, ks = _C.sageattn_mxfp8_quantize(
        q, 3, True, 1, 8, 65, 128, True, signs, mask, True, 1,
        partner=k, partner_heads=4, partner_seq_len=67,
    )
    # A signed impulse selects one Hadamard row. Both backend subprocesses
    # must match the same exact E4M3 values and UE8M0 scales (2^-8).
    hadamard = torch.ones((1, 1))
    for _ in range(7):
        top = torch.cat((hadamard, hadamard), dim=1)
        bottom = torch.cat((hadamard, -hadamard), dim=1)
        hadamard = torch.cat((top, bottom))
    hadamard = hadamard.to(q.device)
    for data, scales, index in ((qp, qs, qi), (kp, ks, ki)):
        heads, seq = index.shape
        expected = hadamard[index] * signs[index, None] * 256
        decoded = data.view(torch.float8_e4m3fn).float().view(heads, seq, 128)
        torch.testing.assert_close(decoded, expected, rtol=0, atol=0)
        assert (scales.view(heads, 4, -1)[:, :, :seq] == 119).all()


@requires_cri
@requires_v2
def test_v2_rotated_quantize_accepts_offset_and_wide_unused_batch_stride():
    from deepklox import _C
    from deepklox.sageattn_interface import _v2_rotation_tensors

    h, seq, dim = 2, 64, 128
    torch.manual_seed(0)
    q = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    offset = _offset_view(q, 4)
    view = torch.as_strided(offset, offset.shape,
                            (2**31 + 128, *offset.stride()[1:]))
    signs, mask = _v2_rotation_tensors(q.device, dim, "rh128", 42)
    args = (0, False, 1, h, seq, dim, True, signs, mask, True, 1)
    actual = _C.sageattn_mxfp8_quantize(view, *args)
    expected = _C.sageattn_mxfp8_quantize(q, *args)
    for got, want in zip(actual[:2], expected[:2]):
        assert torch.equal(got, want)


@requires_cri
@requires_v2
@pytest.mark.parametrize("batch", [1, 2, 3])
def test_v2_split_matches_fused_across_batch(batch):
    """Batch is carried on the operands, so attention cannot truncate it."""
    from deepklox import sageattn

    h, sq, skv, dim = 4, 128, 256, 128
    torch.manual_seed(0)
    q = torch.randn((batch, h, sq, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn((batch, h, skv, dim), dtype=torch.bfloat16, device="xpu")
    v = torch.randn((batch, h, skv, dim), dtype=torch.bfloat16, device="xpu")

    fused = _or_skip(sageattn, q, k, v, tensor_layout="HND",
                      precision="mxfp8")
    ops = _or_skip(sageattn_quantize, q, k, v, fmt="mxfp8",
                   tensor_layout="HND")
    actual = _or_skip(sageattn_attention, ops, tensor_layout="HND")
    assert ops.batch == batch
    assert actual.shape == fused.shape
    assert torch.equal(actual, fused)


@requires_cri
@requires_v3_hybrid
@pytest.mark.parametrize("pad_to", [1, 2, 16, 32, 64])
def test_mx_v_scale_grid_covers_every_block(pad_to):
    """The scale grid must cover ceil(S/32) blocks, not floor(S/32).

    ``pad_to`` accepts any power of two, so the padded sequence need not be a
    multiple of the 32-channel group: S=33 with pad_to=1 pads to 33 and the
    device quantizer writes two blocks per (head_dim, head) pair. Allocating
    floor(33/32) == 1 block gives a 128-byte scale buffer for 256 bytes of
    writes, i.e. an out-of-bounds write that only shows up as corruption later.

    The returned buffer's size is what pins the fix: it must equal exactly the
    bytes the grid addresses, so the shape and the head pitch are checked by
    construction rather than by comparing values that the overflow would have
    already trampled.
    """
    from deepklox import _C

    h, seq, dim = 1, 33, 128
    torch.manual_seed(0)
    v = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")

    payload, scale = _C.sageattn_mx_v_quantize(
        v, False, 1, h, seq, dim, pad_to)

    padded = seq if pad_to <= 1 else (seq + pad_to - 1) // pad_to * pad_to
    blocks = (padded + 31) // 32
    assert payload.numel() == h * padded * dim
    assert scale.numel() == h * blocks * dim


@requires_cri
@requires_v3_hybrid
def test_mx_v_rejects_mismatched_sequence_extent():
    """V is read through the supplied S, so S has to match the tensor.

    ``_C.sageattn_mx_v_quantize`` is exposed directly, so the Python wrapper's
    checks do not run for a caller that reaches the binding. A short V with a
    larger S makes the quantizer read rows past the allocation -- silently
    returning other memory rather than failing.
    """
    from deepklox import _C

    h, dim = 1, 128
    v = torch.randn((1, h, 64, dim), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="extent must match"):
        _C.sageattn_mx_v_quantize(v, False, 1, h, 128, dim, 64)
    # The matching extent is accepted, so the guard is not simply rejecting.
    payload, scale = _C.sageattn_mx_v_quantize(v, False, 1, h, 64, dim, 64)
    assert payload.numel() == h * 64 * dim
    assert scale.numel() == h * 2 * dim


@requires_cri
@requires_v3_hybrid
def test_mx_v_head_count_is_absolute_without_a_map():
    """Without a map, the packed head count is the source head count.

    This is the half the binding can observe: it always passes ``head_map =
    nullptr``, so a H=8 tensor with ``heads=7`` must be rejected rather than
    silently quantizing a 7-head view of an 8-head allocation.

    The mapped half -- where ``heads`` is the destination subset and the source
    has more heads -- is only reachable from C++. PHHYBRID relies on it with
    ``heads = h_main`` and a map over all H heads, and
    ``tests/test_sageattn_phhybrid.py`` covers those calls end to end for
    ``main_head_method="v3_hybrid"``.
    """
    from deepklox import _C

    h, dim = 8, 128
    v = torch.randn((1, h, 64, dim), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="v must have H="):
        _C.sageattn_mx_v_quantize(v, False, 1, 7, 64, dim, 64)
    payload, _ = _C.sageattn_mx_v_quantize(v, False, 1, h, 64, dim, 64)
    assert payload.numel() == h * 64 * dim


@requires_cri
@requires_v3_hybrid
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_mx_qk_rejects_operand_batch_mismatch(layout):
    """``batch`` is a scalar argument, so the tensors must be checked against it.

    ``_C.sageattn_mx_qk_quantize`` allocates its packed destination for exactly
    ``batch`` batches. Validating the scalar alone lets a zero-batch operand
    through to reads from empty storage, and lets a larger one silently
    quantize only batch zero -- both while reporting success.
    """
    from deepklox import _C

    h, dim = 2, 128
    seq = 64
    nhd = layout == "NHD"
    # Build the operand shape this layout expects, so only the batch mode is
    # wrong and the failure has to come from the new check.
    shape_q = (1, seq, h, dim) if nhd else (1, h, seq, dim)
    empty_q = torch.zeros((0, *shape_q[1:]), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="operand batch modes must equal"):
        _C.sageattn_mx_qk_quantize(empty_q, empty_q, nhd, 1, h, seq, seq, dim)
    # A matching batch is accepted, so the guard is not simply rejecting.
    q = torch.randn(shape_q, dtype=torch.bfloat16, device="xpu")
    q_data, q_scale, k_data, k_scale = _C.sageattn_mx_qk_quantize(
        q, q, nhd, 1, h, seq, seq, dim,
    )
    assert q_data.numel() == h * seq * dim // 2
    assert q_scale.numel() == seq * (dim // 32) * h


@requires_cri
@requires_v3_hybrid
def test_mx_v_rejects_operand_batch_mismatch():
    """The V entry has the same scalar-only ``batch`` hole as the Q/K pair."""
    from deepklox import _C

    h, dim = 2, 128
    v_empty = torch.zeros((0, h, 64, dim), dtype=torch.bfloat16, device="xpu")

    with pytest.raises(RuntimeError, match="operand batch mode must equal"):
        _C.sageattn_mx_v_quantize(v_empty, False, 1, h, 64, dim, 64)
    v = torch.randn((1, h, 64, dim), dtype=torch.bfloat16, device="xpu")
    payload, scale = _C.sageattn_mx_v_quantize(v, False, 1, h, 64, dim, 64)
    assert payload.numel() == h * 64 * dim
    assert scale.numel() == h * 2 * dim


@requires_cri
@requires_v3_hybrid
@pytest.mark.parametrize("nhd", [False, True])
@pytest.mark.parametrize(
    "sq,sk", [(65472, 65), (65473, 65), (65535, 65), (65535, 65536), (65536, 65537)]
)
def test_mx_qk_hmt_long_pair_boundary(nhd, sq, sk):
    from deepklox import _C

    hadamard = torch.ones((1, 1), dtype=torch.int8)
    for _ in range(7):
        hadamard = torch.cat((torch.cat((hadamard, hadamard), dim=1),
                              torch.cat((hadamard, -hadamard), dim=1)), dim=0)

    def impulse(seq, offset, sign):
        token = torch.arange(seq)
        channel = (token + offset) % 128
        exponent = token % 5 - 2
        head_sign = torch.tensor([sign, -sign]).view(2, 1, 1)
        x = torch.zeros((2, seq, 128), dtype=torch.bfloat16)
        x.scatter_(2, channel.view(1, seq, 1).expand(2, -1, -1),
                   (head_sign * (11.3125 * 2.0**exponent).view(1, seq, 1)).bfloat16())
        x = x.unsqueeze(0)
        if nhd:
            x = x.transpose(1, 2).contiguous()
        return x.xpu(), hadamard[channel].unsqueeze(0) * head_sign, exponent

    q, q_sign, q_exp = impulse(sq, 1, 1)
    k, k_sign, k_exp = impulse(sk, 37, -1)

    def quantize():
        return _C.sageattn_mx_qk_quantize(q, k, nhd, 1, 2, sq, sk, 128, True)

    def check(outputs, sign):
        for data, scales, seq, signs, exponent in (
            (*outputs[:2], sq, q_sign, q_exp),
            (*outputs[2:], sk, k_sign, k_exp),
        ):
            # Normalized impulse magnitude rounds to 2**exponent: E2M1
            # magnitude 4 (code 6) with E8M0 exponent (exponent - 2).
            nibbles = (6 + 8 * (sign * signs < 0)).to(torch.uint8)
            packed = nibbles[..., ::2] | (nibbles[..., 1::2] << 4)
            expected_scales = (125 + exponent).to(torch.uint8).expand(2, 4, -1)
            data = data.view(2, -1, 64).cpu()
            scales = scales.view(2, 4, -1).cpu()
            assert torch.equal(data[:, :seq], packed)
            assert torch.equal(scales[:, :, :seq], expected_scales)
            assert (data[:, seq:] == 0).all()
            assert (scales[:, :, seq:] == 127).all()

    check(quantize(), 1)

    if sq == 65536:
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            replayed = quantize()
        q.neg_()
        k.neg_()
        graph.replay()
        check(replayed, -1)


def _offset_view(tensor, elements):
    """A view of ``tensor`` whose base pointer is ``elements`` bf16 in.

    Keeps head_dim contiguous and the head/sequence pitches canonical, so the
    ONLY property that changes is the base alignment -- which is exactly what the
    plain 4-bit kernel's `alignas(16)` group load depends on.
    """
    n = tensor.numel()
    flat = torch.empty(n + elements, dtype=tensor.dtype, device=tensor.device)
    flat[elements:elements + n] = tensor.reshape(-1)
    return flat[elements:elements + n].view(tensor.shape)


@requires_cri
@requires_v3_hybrid
@pytest.mark.parametrize("stride_s", [8, 120])
def test_mx_qk_hmt_accepts_overlapping_token_stride(stride_s):
    from deepklox import _C

    torch.manual_seed(7)
    storage = torch.randn(10000, dtype=torch.bfloat16, device="xpu")
    view = torch.as_strided(storage, (1, 2, 65, 128), (10000, 1024, stride_s, 1))
    packed = view.contiguous()
    assert view.data_ptr() % 64 == 0
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.XPU]
    ) as profile:
        actual = _C.sageattn_mx_qk_quantize(view, view, False, 1, 2, 65, 65, 128, True)
        torch.xpu.synchronize()
    expected_staging = 2 if os.environ.get("DEEPKLOX_HMT_BACKEND", "gemm") == "gemm" else 0
    assert sum("StageHmtInput" in event.name for event in profile.events()) == expected_staging
    expected = _C.sageattn_mx_qk_quantize(packed, packed, False, 1, 2, 65, 65, 128, True)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@requires_cri
@requires_v3_pure
def test_mx_qk_plain_path_rejects_eight_byte_offset():
    """The plain 4-bit Q/K branch reads groups as `alignas(16)` words.

    Group starts are 16 B apart (32 bf16 elements) inside a row, so a base that
    is only 8-byte aligned makes every load in that branch a misaligned
    128-bit access. It happened to return correct bytes on the device tested,
    which is exactly why it needs an explicit guard rather than a comment.
    """
    from deepklox import _C

    h, dim, seq = 2, 128, 64
    base = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    # 4 bf16 elements = 8 bytes: aligned enough for the 64-bit loads, not for
    # the 16-byte group load.
    misaligned = _offset_view(base, 4)
    assert misaligned.data_ptr() % 16 == 8
    assert misaligned.stride() == base.stride()

    with pytest.raises(RuntimeError, match="16-byte-aligned base pointer"):
        _C.sageattn_mx_qk_quantize(misaligned, misaligned, False, 1, h, seq,
                                   seq, dim, False)

    # An 8-element (16 B) offset is accepted, so the guard rejects misalignment
    # rather than any offset at all.
    aligned = _offset_view(base, 8)
    assert aligned.data_ptr() % 16 == 0
    out = _C.sageattn_mx_qk_quantize(aligned, aligned, False, 1, h, seq, seq,
                                     dim, False)
    assert all(t.numel() > 0 for t in out)


@requires_cri
@requires_v3_pure
def test_mx_qk_rotated_path_keeps_eight_byte_contract():
    """The rotated (hmt) kernel reads `uint64_t`, so 8 B alignment is enough.

    Tightening every path to 16 B would make the split reject views the fused
    engines accept -- `validate_pure` / `validate_hybrid` both require only 8.
    The plain branch's stricter requirement must not leak into this one.
    """
    from deepklox import _C

    h, dim, seq = 2, 128, 64
    base = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    misaligned = _offset_view(base, 4)
    assert misaligned.data_ptr() % 16 == 8

    # hmt=True at D=128 selects the cooperative rotated kernel: accepted.
    out = _C.sageattn_mx_qk_quantize(misaligned, misaligned, False, 1, h, seq,
                                     seq, dim, True)
    aligned = _C.sageattn_mx_qk_quantize(base, base, False, 1, h, seq,
                                         seq, dim, True)
    for got, want in zip(out, aligned):
        assert torch.equal(got, want)


@requires_cri
@requires_v3_pure
def test_mx_qk_rotated_accepts_eight_byte_pitches():
    from deepklox import _C

    h, dim, seq = 2, 128, 65
    torch.manual_seed(0)
    q = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    k = torch.randn_like(q)
    q_view = torch.empty((1, h, seq, dim + 4), dtype=q.dtype, device=q.device)[..., :dim]
    k_view = torch.empty_like(q_view, memory_format=torch.preserve_format)
    q_view.copy_(q)
    k_view.copy_(k)
    assert q_view.stride(2) * q_view.element_size() % 16 == 8
    actual = _C.sageattn_mx_qk_quantize(q_view, k_view, False, 1, h, seq,
                                        seq, dim, True)
    expected = _C.sageattn_mx_qk_quantize(q, k, False, 1, h, seq, seq, dim, True)
    for got, want in zip(actual, expected):
        assert torch.equal(got, want)


@requires_cri
@requires_v3_pure
def test_mx_qk_rejects_a_length_that_overflows_the_work_index():
    """The device work index is a 32-bit `work_dim0 * blocks` product.

    For 4-bit Q/K `work_dim0` is the PADDED row count and `blocks` is
    ``head_dim // 32``, so at D=256 the product reaches 2^31 at a padded S of
    2^28. It wraps negative, the work item's early-out compares against a
    negative bound, and rows are left unwritten while the launch reports
    success -- so the length has to be rejected before allocation rather than
    left to the kernel.

    The tensors here are deliberately tiny: the point is that the guard fires on
    the *supplied* length, well before anything is allocated for it.
    """
    from deepklox import _C

    h, dim, seq = 1, 256, 64
    q = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")
    blocks = dim // 32
    max_rows = (2**31 - 1) // blocks

    # Exactly the first padded length past the bound, rounded to the 64-row
    # allocation grid so it is the product -- not the rounding -- that trips.
    too_long = (max_rows // 64 + 1) * 64
    with pytest.raises(RuntimeError, match="32-bit work index"):
        _C.sageattn_mx_qk_quantize(q, q, False, 1, h, too_long, too_long, dim)

    # A length that fits is still accepted, so the guard is not blanket-waving.
    ok = _C.sageattn_mx_qk_quantize(q, q, False, 1, h, seq, seq, dim)
    assert all(t.numel() > 0 for t in ok)


@requires_cri
@requires_v3_hybrid
def test_mx_v_rejects_oversized_padding():
    """``pad_to`` is caller-supplied and was unbounded.

    At ``pad_to=2**62`` the padding arithmetic itself overflows before any
    result is checked, and smaller-but-still-huge values overflow the
    allocation products. Both have to be rejected up front; the device
    quantizer's 32-bit padded extent is the tighter limit.
    """
    from deepklox import _C

    h, dim, seq = 1, 128, 64
    v = torch.randn((1, h, seq, dim), dtype=torch.bfloat16, device="xpu")

    # Overflowing the padding arithmetic.
    with pytest.raises(RuntimeError, match="pad_to must not exceed"):
        _C.sageattn_mx_v_quantize(v, False, 1, h, seq, dim, 2**62)

    # A power of two that fits the pad_to cap but whose padded extent is past
    # the quantizer's 32-bit work index: at D=128 that is INT_MAX/4 rows, so
    # 2**30 rows is already too many.
    with pytest.raises(RuntimeError, match="32-bit work index"):
        _C.sageattn_mx_v_quantize(v, False, 1, h, seq, dim, 2**30)

    # The padding this engine actually uses is still accepted, and so is the
    # unaligned pad_to=1 case the scale grid was once wrong for.
    for pad_to in (1, 64):
        payload, scale = _C.sageattn_mx_v_quantize(v, False, 1, h, seq, dim,
                                                   pad_to)
        assert payload.numel() > 0 and scale.numel() > 0


# ---------------------------------------------------------------------------
# V1 operand ABI validation
# ---------------------------------------------------------------------------


@requires_cri
@requires_v1
def test_v1_attend_rejects_hand_built_operands():
    """The attend entry is public, so its operands can arrive unquantized.

    ``sageattn_quantize`` returns ten callable-shaped tensors, but nothing stops
    a caller from reshaping or recombining them. Two of those cases used to slip
    through the shape checks: a zero KV head count divided by zero in the GQA
    check, and an unsupported head_dim fell through the D dispatch to the D=64
    launcher, which reads the wrong row stride and writes a partial result.
    """
    from deepklox import _C

    q, k, v = _mk(4, 128, 128, 128)
    ops = _or_skip(sageattn_quantize, q, k, v, fmt="int8_mxfp8",
                   tensor_layout="HND")
    qd, qs, kd, ks, vd, vs = (
        ops.q_data, ops.q_scale, ops.k_data, ops.k_scale, ops.v_data, ops.v_scale
    )
    o = torch.empty((1, 4, 128, 128), dtype=torch.bfloat16, device="xpu")
    lse = torch.empty(0, dtype=torch.float, device="xpu")

    def attend(qd, qs, kd, ks, vd, vs, o):
        return _C.sageattn_v1_attend(qd, qs, kd, ks, vd, vs, o, 0, False,
                                     1.0 / 128**0.5, 128, 128, lse)

    # Baseline: the untouched operands are accepted.
    attend(qd, qs, kd, ks, vd, vs, o)

    # A zero KV head count must not reach the modulo.
    zero_hkv = kd.new_empty((1, 0, kd.shape[2], kd.shape[3]))
    zero_ks = ks.new_empty((1, 0, ks.shape[2]))
    zero_vd = vd.new_empty((1, 0, vd.shape[2], vd.shape[3]))
    zero_vs = vs.new_empty((1, 0, vs.shape[2], vs.shape[3]))
    with pytest.raises(RuntimeError, match="head counts must be positive"):
        attend(qd, qs, zero_hkv, zero_ks, zero_vd, zero_vs, o)

    # An unsupported head_dim must be rejected instead of silently running the
    # D=64 geometry over a 96-wide row.
    bad_d, bad_sq, bad_blk = 96, 128, 128
    bad_q = qd.new_empty((1, 4, bad_sq, bad_d))
    bad_qs = qs.new_empty((1, 4, bad_blk // 64))
    bad_k = kd.new_empty((1, 4, bad_sq, bad_d))
    bad_ks = ks.new_empty((1, 4, bad_blk // 64))
    bad_v = vd.new_empty((1, 4, bad_sq, bad_d))
    bad_vs = vs.new_empty((1, 4, bad_blk // 32, bad_d))
    bad_o = torch.empty((1, 4, bad_sq, bad_d), dtype=torch.bfloat16,
                        device="xpu")
    with pytest.raises(RuntimeError, match="head_dim must be 64, 128 or 256"):
        _C.sageattn_v1_attend(bad_q, bad_qs, bad_k, bad_ks, bad_v, bad_vs,
                              bad_o, 0, False, 1.0 / bad_d**0.5, bad_sq,
                              bad_sq, lse)


# ---------------------------------------------------------------------------
# smooth_k: the per-channel K mean must follow the caller's pitches
# ---------------------------------------------------------------------------


@requires_cri
@requires_v1
@pytest.mark.parametrize("dim", [64, 256])
def test_v1_smooth_k_mean_honors_nhd_pitches(dim):
    """The D!=128 mean fallback once read NHD as if it were packed HND.

    With heads interleaved along the token stride, summing ``token * D`` walks
    into the neighbouring head, so each head's K mean mixes its neighbours'. The
    INT8 scale is built from that mean, so the error lands in the quantized K and
    only shows up when the per-head offsets differ -- which is why the inputs
    here are deliberately biased per head.
    """
    heads, seq = 4, 1024
    torch.manual_seed(0)
    q = torch.randn((1, seq, heads, dim), dtype=torch.bfloat16, device="xpu")
    # A per-head constant offset makes each head's mean distinct.
    offset = torch.arange(heads, device="xpu", dtype=torch.bfloat16) * 3.0
    k = torch.randn((1, seq, heads, dim), dtype=torch.bfloat16, device="xpu")
    k = k + offset.view(1, 1, heads, 1)
    v = torch.randn((1, seq, heads, dim), dtype=torch.bfloat16, device="xpu")

    nhd = _or_skip(sageattn, q, k, v, tensor_layout="NHD", precision="v1")
    hnd = _or_skip(
        sageattn,
        q.transpose(1, 2).contiguous(),
        k.transpose(1, 2).contiguous(),
        v.transpose(1, 2).contiguous(),
        tensor_layout="HND",
        precision="v1",
    ).transpose(1, 2)

    max_diff = (nhd.float() - hnd.float()).abs().max().item()
    assert max_diff < 2e-2, f"NHD/HND disagree by {max_diff} at D={dim}"

