# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""HMT: Hadamard rotation fused into the V3 Hybrid Q/K quantizer.

The rotation reshapes each 32-element MXFP4 group's dynamic range on purpose, so
bit-exactness against the unrotated path is NOT the contract. What must hold no
matter what:

1. it is OPT-IN -- omitting hmt or passing hmt=False runs the original path,
   unchanged, and each call selects its own mode;
2. when it is on the output really changes, i.e. the butterfly ran, and it stays
   close to the unrotated output rather than merely being different;
3. it does not lose accuracy against an fp32 reference, including on
   outlier-heavy activations, which is the regime it exists for. This is also
   what pins the rotation as CORRECT rather than merely active: rotating only one
   operand, or rotating by the wrong matrix, breaks the logits and fails here;
4. it is deterministic, so the cooperative kernel's masked tail cannot leak
   uninitialised lanes into the result;
5. it preserves the baseline's layout and padding guarantees: NHD and HND agree
   bitwise, and a non-64-aligned sequence length is padded internally.

Pass hmt=True to sageattn_v3_hybrid, sageattn_v3_hybrid_quantize, or
sageattn_phhybrid (with main_head_method="fp8", "v3_pure", or "v3_hybrid")
to enable HMT.
All three default to hmt=False.
FP8-specific accuracy and scale-margin regressions live in test_sageattn_phhybrid.py.

Usage:
  python -m pytest tests/test_sageattn_v3_hybrid_hmt.py -q
"""

from pathlib import Path
import sys

import pytest
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepklox import (
    sageattn_phhybrid,
    sageattn_v3_hybrid,
    sageattn_v3_hybrid_prequant_accumulate,
    sageattn_v3_hybrid_quantize,
)
from deepklox.phhybrid_interface import _HAS_PHYBRID
from deepklox.sageattn_interface import _HAS_V3_HYBRID, _is_cri

# Two different 4-bit quantizations of the same thing: a few 1e-3 is the noise
# floor of that comparison, not a fudge factor.
_ACCURACY_TOL = 5e-3


def _available():
    return torch.xpu.is_available() and _is_cri() and _HAS_V3_HYBRID


pytestmark = pytest.mark.skipif(
    not _available(),
    reason="SageAttention V3 Hybrid requires a CRI build with "
    "DEEPKLOX_SAGEATTN_V3_HYBRID=1",
)


def _inputs(heads=2, seq=128, seq_kv=None, head_dim=128):
    torch.manual_seed(0)
    if seq_kv is None:
        seq_kv = seq
    return tuple(
        torch.randn(1, heads, length, head_dim, dtype=torch.bfloat16, device="xpu")
        for length in (seq, seq_kv, seq_kv)
    )


def _nhd(tensor):
    """[B,H,S,D] -> packed [B,S,H,D]."""
    return tensor.transpose(1, 2).contiguous()


def _outlier_inputs(heads=2, seq=512, hot=(0, 37, 91), gain=30.0):
    """A few head_dim channels carrying most of the energy.

    This is the regime the rotation exists for: without it the per-group E8M0
    scale is set by the outlier channel and the rest of the group is crushed.
    """
    q, k, v = _inputs(heads, seq)
    q[..., list(hot)] *= gain
    k[..., list(hot)] *= gain
    return q, k, v


def _reference(q, k, v):
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / (q.shape[-1] ** 0.5)
    return torch.matmul(torch.softmax(scores, dim=-1), v.float())


def _cosine(a, b):
    return torch.nn.functional.cosine_similarity(
        a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)
    ).item()


def test_hmt_is_off_by_default():
    """Omitting hmt must run the original path, bit for bit."""
    q, k, v = _inputs()
    assert torch.equal(
        sageattn_v3_hybrid(q, k, v), sageattn_v3_hybrid(q, k, v, hmt=False)
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_hmt_quantize_is_off_by_default_and_isolated_per_call(layout):
    q, k, v = _inputs()
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    default = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout)
    enabled = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout, hmt=True)
    disabled = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout, hmt=False)
    default_after = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout)
    assert len(default) == len(enabled) == len(disabled) == len(default_after) == 6
    for before, after, omitted in zip(default, disabled, default_after):
        assert torch.equal(before, after)
        assert torch.equal(before, omitted)
    assert any(not torch.equal(a, b) for a, b in zip(default[:4], enabled[:4]))
    for before, after in zip(default[4:], enabled[4:]):
        assert torch.equal(before, after)


def test_hmt_on_changes_the_output_and_is_isolated_per_call():
    q, k, v = _inputs()
    base = sageattn_v3_hybrid(q, k, v, hmt=False)
    hmt = sageattn_v3_hybrid(q, k, v, hmt=True)
    assert torch.equal(base, sageattn_v3_hybrid(q, k, v, hmt=False))
    assert torch.equal(base, sageattn_v3_hybrid(q, k, v))
    # If the butterfly never ran the outputs would be identical, and a rotation
    # that is a no-op would satisfy every "is it close?" check.
    assert not torch.equal(base, hmt)
    # But a rotation is a change of BASIS, not a different function: the output
    # still has to track the unrotated one. This is the coarse half of the
    # contract; the fp32-reference tests below are the sharp half.
    assert _cosine(base, hmt) > 0.90


def test_hmt_reaches_the_sparse_path():
    """sparsity=... must forward hmt to the block-sparse kernel, not drop it."""
    q, k, v = _inputs(seq=1024)
    base = sageattn_v3_hybrid(q, k, v, hmt=False, sparsity=0.5)
    hmt = sageattn_v3_hybrid(q, k, v, hmt=True, sparsity=0.5)
    assert torch.equal(base, sageattn_v3_hybrid(q, k, v, sparsity=0.5))
    assert not torch.equal(base, hmt)
    assert _cosine(base, hmt) > 0.90


def test_hmt_is_rejected_by_non_hybrid_sparse_backends():
    from deepklox import block_sparse_attn, sparge_attn

    q, k, v = _inputs(seq=1024)
    with pytest.raises(ValueError, match="hmt"):
        sparge_attn(q, k, v, backend="sage_v3_pure", hmt=True)
    with pytest.raises(ValueError, match="hmt"):
        block_sparse_attn(q, k, v, backend="fa", hmt=True)


def test_hmt_is_deterministic():
    """Two identical calls must agree bitwise.

    The cooperative kernel masks its tail rather than branching out of it, so a
    work-item past the last group still takes part in the collectives. Were that
    wired wrong, the padded lanes could feed arbitrary bits into a live group and
    the result would stop being reproducible.
    """
    q, k, v = _inputs()
    assert torch.equal(
        sageattn_v3_hybrid(q, k, v, hmt=True),
        sageattn_v3_hybrid(q, k, v, hmt=True),
    )


@pytest.mark.parametrize("seq", [1, 63, 64, 65, 127])
def test_hmt_handles_non_aligned_sequence_lengths(seq):
    """Padding is folded into the quantizer, so the rotated path meets both a
    part-filled 32-element group and a row count that is not a multiple of the
    64-element alignment. Neither may cost accuracy."""
    q, k, v = _inputs(heads=2, seq=seq)
    ref = _reference(q, k, v).cpu()
    base = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=False).float().cpu())
    hmt = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=True).float().cpu())
    assert hmt >= base - _ACCURACY_TOL, (
        f"HMT lost accuracy at S={seq}: {hmt:.5f} < {base:.5f}"
    )


def test_hmt_does_not_lose_accuracy_on_random_inputs():
    q, k, v = _inputs(heads=4, seq=512)
    ref = _reference(q, k, v).cpu()
    base = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=False).float().cpu())
    hmt = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=True).float().cpu())
    assert hmt >= base - _ACCURACY_TOL, (
        f"HMT lost accuracy against the fp32 reference: {hmt:.5f} < {base:.5f}"
    )


def test_hmt_does_not_lose_accuracy_on_outliers():
    """On the outlier regime the rotation must not be worse than the baseline.

    This is also the sharpest check that the rotation is the RIGHT one rather
    than merely present: the outliers are what the rotation is for, so a wrong
    or half-applied matrix shows up here as a clear loss.
    """
    q, k, v = _outlier_inputs()
    ref = _reference(q, k, v).cpu()
    base = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=False).float().cpu())
    hmt = _cosine(ref, sageattn_v3_hybrid(q, k, v, hmt=True).float().cpu())
    assert hmt >= base - _ACCURACY_TOL, (
        f"HMT lost accuracy against the fp32 reference: {hmt:.5f} < {base:.5f}"
    )


def test_hmt_matches_between_hnd_and_nhd():
    """The rotation is defined on the head_dim row, which both layouts share.

    NHD only changes the SOURCE pitches -- the MX code and E8M0 scale grids stay
    HND-ordered -- so NHD is not allowed to disagree with HND. Enabling HMT must
    not break that, at the aligned or the padded row count.
    """
    for seq in (128, 200):
        q, k, v = _outlier_inputs(heads=2, seq=seq)
        hnd = sageattn_v3_hybrid(q, k, v, hmt=True)
        nhd = sageattn_v3_hybrid(
            _nhd(q), _nhd(k), _nhd(v), tensor_layout="NHD", hmt=True
        )
        torch.xpu.synchronize()
        assert nhd.shape == (1, seq, 2, 128)
        assert torch.isfinite(nhd).all()
        assert torch.equal(nhd.transpose(1, 2).contiguous(), hnd), (
            f"HMT made NHD disagree with HND at S={seq}"
        )


@pytest.mark.parametrize(
    "seq_q,seq_kv",
    [
        pytest.param(65, 127, id="same-padding-q-shorter"),
        pytest.param(127, 65, id="same-padding-q-longer"),
        pytest.param(33, 129, id="unequal-padding-q-shorter"),
        pytest.param(129, 33, id="unequal-padding-q-longer"),
    ],
)
def test_hmt_rectangular_matches_square_padding_and_layout(seq_q, seq_kv):
    """A square call with explicitly masked padding is the same attention."""
    q, k, v = _inputs(seq=seq_q, seq_kv=seq_kv)
    square_seq = max(seq_q, seq_kv)
    square = tuple(
        torch.nn.functional.pad(t, (0, 0, 0, square_seq - t.shape[2]))
        for t in (q, k, v)
    )
    expected, expected_lse = sageattn_v3_hybrid(
        *square, return_lse=True, valid_kv_len=seq_kv, hmt=True
    )
    hnd, lse_hnd = sageattn_v3_hybrid(q, k, v, return_lse=True, hmt=True)
    nhd, lse_nhd = sageattn_v3_hybrid(
        *(_nhd(t) for t in (q, k, v)),
        tensor_layout="NHD",
        return_lse=True,
        hmt=True,
    )
    assert hnd.shape == q.shape
    assert nhd.shape == (1, seq_q, 2, 128)
    assert hnd.dtype == torch.bfloat16
    assert lse_hnd.shape == (1, 2, seq_q)
    assert lse_hnd.dtype == torch.float32
    assert torch.isfinite(hnd).all() and torch.isfinite(lse_hnd).all()
    assert torch.equal(hnd, expected[..., :seq_q, :])
    assert torch.equal(lse_hnd, expected_lse[..., :seq_q])
    assert torch.equal(hnd, nhd.transpose(1, 2))
    assert torch.equal(lse_hnd, lse_nhd)
    assert torch.equal(hnd, sageattn_v3_hybrid(q, k, v, hmt=True))
    assert torch.equal(
        hnd, sageattn_v3_hybrid(q, k, v, valid_kv_len=seq_kv, hmt=True)
    )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_q,seq_kv", [(65, 127), (129, 65)])
def test_hmt_valid_kv_len_ignores_poisoned_tail(layout, seq_q, seq_kv):
    valid = 33
    q, k, v = _inputs(seq=seq_q, seq_kv=seq_kv)
    poisoned_k, poisoned_v = k.clone(), v.clone()
    poisoned_k[..., valid:, :] = float("nan")
    poisoned_v[..., valid:, :] = float("nan")
    compact = (q, k[..., :valid, :].contiguous(), v[..., :valid, :].contiguous())
    clean = (q, k, v)
    poisoned = (q, poisoned_k, poisoned_v)
    if layout == "NHD":
        compact, clean, poisoned = (
            tuple(_nhd(t) for t in inputs) for inputs in (compact, clean, poisoned)
        )
    expected, expected_lse = sageattn_v3_hybrid(
        *compact, tensor_layout=layout, return_lse=True, hmt=True
    )
    for inputs in (clean, poisoned):
        out, lse = sageattn_v3_hybrid(
            *inputs,
            tensor_layout=layout,
            return_lse=True,
            valid_kv_len=valid,
            hmt=True,
        )
        assert out.shape == inputs[0].shape
        assert lse.shape == (1, 2, seq_q)
        assert torch.isfinite(out).all() and torch.isfinite(lse).all()
        assert torch.equal(out, expected)
        assert torch.equal(lse, expected_lse)


@pytest.mark.skipif(not _HAS_PHYBRID, reason="phhybrid was not built")
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq", [128, 127])
def test_hmt_phhybrid_mapped_heads_match_independent_heads(layout, seq, monkeypatch):
    monkeypatch.delenv("SAGE_ATTN_PHHYBRID_OUTLIER_MODE", raising=False)
    q, k, v = _inputs(heads=6, seq=seq)
    outliers = [0, 3]
    main_heads = [1, 2, 4, 5]
    k[:, outliers] = 64.0
    inputs = tuple(_nhd(t) for t in (q, k, v)) if layout == "NHD" else (q, k, v)
    mapped = sageattn_phhybrid(
        *inputs,
        tensor_layout=layout,
        outlier_heads=len(outliers),
        main_head_method="v3_hybrid",
        hmt=True,
    )
    mapped_hnd = mapped.transpose(1, 2) if layout == "NHD" else mapped
    # Source heads [1,2,4,5] must land in compact MX slots [0,1,2,3],
    # then scatter back without overwriting the interleaved BF16 heads.
    compact = tuple(t[:, main_heads].contiguous() for t in (q, k, v))
    compact_out = sageattn_v3_hybrid(*compact, hmt=True)
    assert mapped.shape == inputs[0].shape
    assert torch.isfinite(mapped).all()
    assert torch.equal(mapped_hnd[:, main_heads], compact_out)
    for slot, head in enumerate(main_heads):
        independent = sageattn_v3_hybrid(
            *(t[:, head : head + 1].contiguous() for t in (q, k, v)), hmt=True
        )
        assert torch.equal(mapped_hnd[:, head : head + 1], independent)
        assert torch.equal(compact_out[:, slot : slot + 1], independent)
    baseline = sageattn_phhybrid(
        *inputs,
        tensor_layout=layout,
        outlier_heads=len(outliers),
        main_head_method="v3_hybrid",
        hmt=False,
    )
    baseline_hnd = baseline.transpose(1, 2) if layout == "NHD" else baseline
    assert torch.equal(mapped_hnd[:, outliers], baseline_hnd[:, outliers])
    assert not torch.equal(mapped_hnd[:, main_heads], baseline_hnd[:, main_heads])


@pytest.mark.skipif(not _HAS_PHYBRID, reason="phhybrid was not built")
@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("outlier_heads", [0, 1])
def test_hmt_phhybrid_is_off_by_default_and_isolated_per_call(
    layout, outlier_heads, monkeypatch
):
    monkeypatch.delenv("SAGE_ATTN_PHHYBRID_OUTLIER_MODE", raising=False)
    inputs = _inputs(heads=4, seq=127)
    inputs[1][:, 0] = 64.0
    if layout == "NHD":
        inputs = tuple(_nhd(t) for t in inputs)
    kwargs = dict(
        tensor_layout=layout,
        outlier_heads=outlier_heads,
        main_head_method="v3_hybrid",
    )
    default = sageattn_phhybrid(*inputs, **kwargs)
    enabled = sageattn_phhybrid(*inputs, **kwargs, hmt=True)
    disabled = sageattn_phhybrid(*inputs, **kwargs, hmt=False)
    assert torch.equal(default, disabled)
    assert torch.equal(default, sageattn_phhybrid(*inputs, **kwargs))
    assert not torch.equal(default, enabled)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("entrypoint", ["fused", "quantize"])
def test_hmt_native_is_off_by_default_and_isolated_per_call(layout, entrypoint):
    q, k, v = _inputs(seq=127)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    if entrypoint == "quantize":
        args = (q, k, v, layout == "NHD")
        default = torch.ops.deepklox.sageattn_v3_hybrid_quantize(*args)
        enabled = torch.ops.deepklox.sageattn_v3_hybrid_quantize(*args, True)
        disabled = torch.ops.deepklox.sageattn_v3_hybrid_quantize(*args, False)
        default_after = torch.ops.deepklox.sageattn_v3_hybrid_quantize(*args)
        assert len(default) == len(enabled) == len(disabled) == len(default_after) == 6
        for before, after, omitted in zip(default, disabled, default_after):
            assert torch.equal(before, after)
            assert torch.equal(before, omitted)
        assert any(not torch.equal(a, b) for a, b in zip(default[:4], enabled[:4]))
    else:
        outputs = [torch.empty_like(q) for _ in range(4)]
        lses = [
            torch.empty((1, 2, 127), dtype=torch.float32, device=q.device)
            for _ in outputs
        ]
        for out, lse, hmt_args in zip(outputs, lses, [(), (True,), (False,), ()]):
            torch.ops.deepklox.sageattn_v3_hybrid(
                q, k, v, out, layout == "NHD", lse, 127, *hmt_args
            )
        for index in (2, 3):
            assert torch.equal(outputs[0], outputs[index])
            assert torch.equal(lses[0], lses[index])
        assert not torch.equal(outputs[0], outputs[1])
        assert torch.equal(
            outputs[0], sageattn_v3_hybrid(q, k, v, tensor_layout=layout)
        )


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_q,seq_kv", [(65, 127), (33, 129), (129, 33)])
def test_hmt_rectangular_prequant_ring_matches_fused(layout, seq_q, seq_kv):
    q, k, v = _inputs(seq=seq_q, seq_kv=seq_kv)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    expected, expected_lse = sageattn_v3_hybrid(
        q, k, v, tensor_layout=layout, return_lse=True, hmt=True
    )
    packed = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout, hmt=True)
    acc = torch.full_like(q, float("nan"), dtype=torch.float32)
    lse = torch.full_like(expected_lse, float("nan"))
    out = torch.empty_like(q)
    sageattn_v3_hybrid_prequant_accumulate(
        *packed, acc, lse, True, tensor_layout=layout, kv_seq_len=seq_kv
    )
    torch.testing.assert_close(acc.to(torch.bfloat16), expected, rtol=0, atol=0.004)
    torch.testing.assert_close(lse, expected_lse, rtol=0, atol=1e-5)
    # Reusing an identical KV block preserves O and adds log2(2) to LSE.
    result = sageattn_v3_hybrid_prequant_accumulate(
        *packed, acc, lse, False, tensor_layout=layout, out=out, kv_seq_len=seq_kv
    )
    assert result is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0.004)
    torch.testing.assert_close(lse, expected_lse + 1, rtol=0, atol=1e-5)


@pytest.mark.parametrize("layout", ["HND", "NHD"])
@pytest.mark.parametrize("seq_kv", [63, 65])
def test_hmt_disables_automatically_for_unsupported_d256(layout, seq_kv):
    q, k, v = _inputs(seq=33, seq_kv=seq_kv, head_dim=256)
    if layout == "NHD":
        q, k, v = (_nhd(t) for t in (q, k, v))
    out, lse = sageattn_v3_hybrid(
        q, k, v, tensor_layout=layout, return_lse=True, hmt=False
    )
    out_hmt, lse_hmt = sageattn_v3_hybrid(
        q, k, v, tensor_layout=layout, return_lse=True, hmt=True
    )
    assert out.shape == q.shape and lse.shape == (1, 2, 33)
    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    assert torch.equal(out, out_hmt)
    assert torch.equal(lse, lse_hmt)
    assert torch.equal(out, sageattn_v3_hybrid(q, k, v, tensor_layout=layout))
    packed = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout, hmt=False)
    packed_hmt = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout, hmt=True)
    default_packed = sageattn_v3_hybrid_quantize(q, k, v, tensor_layout=layout)
    assert len(packed) == len(packed_hmt) == len(default_packed) == 6
    for explicit, enabled, default in zip(packed, packed_hmt, default_packed):
        assert torch.equal(explicit, enabled)
        assert torch.equal(explicit, default)
