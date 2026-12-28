# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""moe_gemm(activation="silu", out_scale=...): the gate/up GEMM writes gemm2's MX
quantized A (MXFP8 for an e4m3 A, MXFP4 for an e2m1 A) and its e8m0 scales in the
padded A-scale surface. Checked byte for byte against the bf16 gate/up output of the
same call quantized in torch, with the scales packed by moe_pack_a_scales."""

import functools

import pytest
import torch
from deepklox import moe_a_scale_desc, moe_pack_a_scales, swiglu_dynamic_quant
from deepklox.moe_gemm_interface import moe_gemm
from deepklox.moe_scales import pack_moe_scales_xe3, scale_a_max_elems
from deepklox.moe_weights import (
    prepack_moe_weights_xe3,
)

from .mha_test_utils import is_xe3
from .utils import get_scope_params

pytestmark = pytest.mark.skipif(
    not is_xe3(), reason="MX quantized gate/up output is Xe3-only."
)

_MXFP4_EPS = 1e-10


def _counts(counts):
    return torch.tensor(counts, dtype=torch.int32, device="xpu")


def _pow2_scale(shape):
    exps = torch.tensor([-2, -1, 1, 2])[torch.randint(0, 4, shape)]
    return (2.0 ** exps.float()).to("xpu").to(torch.float8_e8m0fnu)


def _ceil_pow2_exp(y):
    """ceil(log2(y)) of positive fp32 y."""
    mant, exp = torch.frexp(y)
    return torch.where(mant == 0.5, exp - 1, exp)


def _ref_mxfp8(x):
    """bf16 [M, N] -> (e4m3 [M, N], e8m0 exponent bytes [M, N / 32]), in fp32 as the kernel."""
    m, n = x.shape
    g = x.cpu().float().view(m, n // 32, 32)
    amax = g.abs().amax(dim=-1)
    exp = _ceil_pow2_exp(torch.clamp(amax / 448.0, min=1.0 / (448.0 * 512.0)))
    q = (g * torch.ldexp(torch.ones_like(amax), -exp).unsqueeze(-1)).to(
        torch.float8_e4m3fn
    )
    return q.view(m, n), (exp + 127).to(torch.uint8)


def _e2m1_codes(v):
    a = v.abs()
    code = (
        (a > 0.25).int()
        + (a >= 0.75).int()
        + (a > 1.25).int()
        + (a >= 1.75).int()
        + (a > 2.5).int()
        + (a >= 3.5).int()
        + (a > 5.0).int()
    )
    return code | (torch.signbit(v).int() << 3)  # -0.0 keeps its sign, as DNSCL


def _ref_mxfp4(x, ocp=False):
    """bf16 [M, N] -> (packed e2m1 uint8 [M, N / 2], low nibble the even column; e8m0 bytes).
    ocp: the OCP MX exponent floor(log2(amax)) - 2, values saturating at 6."""
    m, n = x.shape
    g = x.cpu().float().view(m, n // 32, 32)
    amax = g.abs().amax(dim=-1).clamp_min(_MXFP4_EPS)
    if ocp:
        exp = torch.frexp(amax).exponent - 3
    else:
        exp = _ceil_pow2_exp((amax / 6.0).clamp_min(_MXFP4_EPS))
    q = (g * torch.ldexp(torch.ones_like(amax), -exp).unsqueeze(-1)).clamp(-6.0, 6.0)
    codes = _e2m1_codes(q).view(m, n)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).to(torch.uint8), (exp + 127).to(
        torch.uint8
    )


def _operands(kind, counts, N, K, gate_up=True):
    """gate_up=False: the same operands for the plain GEMM ([gate | up] output columns)."""
    torch.manual_seed(0)
    e, total = len(counts), sum(counts)
    if kind == "mxfp4":
        a = torch.randint(0, 256, (total, K // 2), device="xpu", dtype=torch.uint8)
    else:
        a = (torch.randn(total, K, device="xpu") * 0.1).to(torch.float8_e4m3fn)
    prepack = functools.partial(prepack_moe_weights_xe3, gate_up=gate_up)
    if kind == "mxfp8":
        w = (torch.randn(e, N, K, device="xpu") * 0.1).to(torch.float8_e4m3fn)
        b = prepack(w)
    else:
        w = torch.randint(0, 256, (e, N, K // 2), device="xpu", dtype=torch.uint8)
        b = prepack(
            w, **({"activation_dtype": torch.float8_e4m3fn} if kind == "w4a8" else {})
        )
    a_scale, b_scale = pack_moe_scales_xe3(
        _pow2_scale((total, K // 32)),
        _pow2_scale((e, N, K // 32)),
        _counts(counts),
        N,
        K,
        e,
        is_tensor=False,
        gate_up=gate_up,
    )
    return a, b, a_scale, b_scale


def _surface(total, num_experts, half):
    n = scale_a_max_elems(total, num_experts, half // 32, 1)
    return torch.full((1, n), 0xAB, dtype=torch.uint8, device="xpu")


_PLANNED = [3, 0, 8, 1, 5, 2, 7, 4] * 2
_GREEDY = [512, 1, 0, 300]
_GREEDY_BANDS = [512, 20, 50, 100, 1]  # one expert in each greedy small-M band

# kind, counts, N, K. Up to 128 rows run the decode kernel (staged store), more the greedy
# tiles. Greedy stores 2D blocks when the output pitch is whole 64-byte lines, bytes otherwise.
CI_CASES = [
    ("mxfp8", _PLANNED, 512, 256),  # decode, planned, an empty expert
    ("mxfp8", [12, 0, 3, 1], 512, 256),  # decode, 32-row tile
    ("mxfp8", [1] * 32, 320, 256),  # decode, 128-wide N tile
    ("mxfp4", _PLANNED, 512, 256),
    ("w4a8", [1] * 32, 512, 256),  # decode, one row an expert (no plan)
    ("w4a8", _PLANNED, 576, 256),  # decode, partial last N tile
    ("mxfp8", _GREEDY, 1152, 256),  # greedy, block store
    ("mxfp8", _GREEDY, 576, 256),  # greedy, byte store
    ("mxfp4", _GREEDY, 1152, 256),  # greedy, byte store
    ("mxfp4", _GREEDY, 1024, 256),  # greedy, block store
    ("mxfp4", _GREEDY_BANDS, 1152, 256),
    ("mxfp4", _GREEDY_BANDS, 1024, 256),
    ("w4a8", _GREEDY, 1152, 256),
]
CASES = CI_CASES + [
    ("mxfp8", [17, 64, 5], 512, 256),
    ("mxfp8", [17, 64, 5], 256, 256),
    ("mxfp8", [8, 0, 32, 24], 256, 256),
    ("mxfp8", [17, 64, 5], 576, 256),
    ("mxfp8", [16], 512, 256),
    ("mxfp8", [9, 7], 512, 4096),
    ("mxfp8", [1] * 32, 512, 256),
    ("mxfp4", [17, 64, 5], 512, 256),
    ("mxfp4", [17, 64, 5], 256, 256),
    ("mxfp4", [8, 0, 32, 24], 256, 256),
    ("mxfp4", [12, 0, 3, 1], 512, 256),
    ("mxfp4", [1] * 32, 512, 256),
    ("w4a8", [17, 64, 5], 512, 256),
    ("w4a8", [0, 3, 0, 61], 512, 128),
    ("w4a8", [9, 7], 576, 256),
    ("w4a8", _PLANNED, 512, 256),
]


def _ids(cases):
    return [f"{c[0]}_m{'-'.join(map(str, c[1]))}_N{c[2]}_K{c[3]}" for c in cases]


# The benchmark's N x K shapes (benchmarks/benchmark_moe_gate_up_quant.py), decode and greedy.
_BENCH_NK = [
    (1536, 2048),
    (3072, 4096),
    (4096, 4096),
    (1536, 7168),
    (4096, 7168),
    (5760, 2880),
]
BENCH_CASES = [
    (kind, counts, n, k)
    for kind in ("mxfp8", "mxfp4", "w4a8")
    for counts in (_PLANNED, _GREEDY)
    for n, k in _BENCH_NK
]

_SCOPED = get_scope_params({"default": CASES + BENCH_CASES}, {"default": CI_CASES})


@pytest.mark.parametrize("kind,counts,N,K", _SCOPED, ids=_ids(_SCOPED))
def test_gate_up_quant_matches_bf16_then_quant(kind, counts, N, K):
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2

    bf16 = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, activation="silu")
    ref_q, ref_exp = (_ref_mxfp4 if kind == "mxfp4" else _ref_mxfp8)(bf16)
    ref_surface, ref_desc = moe_pack_a_scales(
        ref_exp.to("xpu").view(torch.float8_e8m0fnu), m_counts
    )

    desc = moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu)
    assert torch.equal(desc, ref_desc)
    out_scale = _surface(total, e, half)
    q = moe_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_counts=m_counts,
        activation="silu",
        out_scale=out_scale,
        out_scale_desc=desc,
    )

    assert q.dtype == (torch.uint8 if kind == "mxfp4" else torch.float8_e4m3fn)
    assert q.shape == (total, half // 2 if kind == "mxfp4" else half)
    q_bytes, ref_bytes = q.view(torch.uint8).cpu(), ref_q.view(torch.uint8)
    bad = (q_bytes != ref_bytes).sum().item()
    assert bad == 0, f"{bad} of {q_bytes.numel()} quantized bytes differ"
    used = int(desc[1, e])
    got = out_scale[0, :used]
    want = ref_surface.view(torch.uint8).view(-1)[:used]
    bad = (got != want).nonzero().flatten()
    assert bad.numel() == 0, f"scale surface differs at {bad[:8].tolist()} of {used}"


_MXFP4 = [c for c in CI_CASES if c[0] == "mxfp4"]


@pytest.mark.parametrize("kind,counts,N,K", _MXFP4, ids=_ids(_MXFP4))
def test_gate_up_quant_ocp_rule(kind, counts, N, K):
    """out_scale_rule="ocp" against the OCP reference; it picks other scales than "ceil"."""
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2

    bf16 = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, activation="silu")
    ref_q, ref_exp = _ref_mxfp4(bf16, ocp=True)
    ref_surface, ref_desc = moe_pack_a_scales(
        ref_exp.to("xpu").view(torch.float8_e8m0fnu), m_counts
    )
    ceil_exp = _ref_mxfp4(bf16)[1]
    assert (ceil_exp != ref_exp).any(), "the case does not tell the rules apart"

    out_scale = _surface(total, e, half)
    q = moe_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_counts=m_counts,
        activation="silu",
        out_scale=out_scale,
        out_scale_desc=moe_a_scale_desc(
            m_counts, total, half // 32, torch.float8_e8m0fnu
        ),
        out_scale_rule="ocp",
    )
    bad = (q.view(torch.uint8).cpu() != ref_q).sum().item()
    assert bad == 0, f"{bad} of {ref_q.numel()} quantized bytes differ"
    used = int(ref_desc[1, e])
    want = ref_surface.view(torch.uint8).view(-1)[:used]
    bad = (out_scale[0, :used] != want).nonzero().flatten()
    assert bad.numel() == 0, f"scale surface differs at {bad[:8].tolist()} of {used}"


def test_gate_up_quant_rule_name():
    with pytest.raises(ValueError, match="out_scale_rule must be"):
        _quant_call("bad_rule")


def test_gate_up_quant_out_dtype_conflict():
    with pytest.raises(ValueError, match="with out_scale the output is in a's format"):
        _quant_call("bf16_out_dtype")


_E4M3 = get_scope_params(
    {"default": [c for c in CASES if c[0] != "mxfp4"]},
    {"default": [("mxfp8", _PLANNED, 512, 256), ("w4a8", _GREEDY, 1152, 256)]},
)


@pytest.mark.parametrize("kind,counts,N,K", _E4M3, ids=_ids(_E4M3))
def test_gate_up_quant_matches_unfused(kind, counts, N, K):
    """Against the non-fused path: the plain GEMM's bf16 [gate | up], then swiglu_dynamic_quant."""
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2
    desc = moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu)

    a, b, a_scale, b_scale = _operands(kind, counts, N, K, gate_up=False)
    h = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts)
    expert_ids = torch.repeat_interleave(
        torch.arange(e, dtype=torch.int32, device="xpu"), m_counts.long()
    )
    want_scale = _surface(total, e, half)
    want_q, _ = swiglu_dynamic_quant(
        h,
        torch.ones(e, half, dtype=torch.float32, device="xpu"),
        expert_ids,
        quant_tokens=torch.empty(total, half, dtype=torch.float8_e4m3fn, device="xpu"),
        per_token_scale=want_scale.view(torch.float8_e8m0fnu),
        expert_scale_desc=desc,
        group_size=32,
    )

    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    out_scale = _surface(total, e, half)
    q = moe_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_counts=m_counts,
        activation="silu",
        out_scale=out_scale,
        out_scale_desc=desc,
    )

    used = int(desc[1, e])
    row, group, pad = _surface_index(m_counts, total, half // 32, used)
    got, want = out_scale[0, :used].long(), want_scale[0, :used].long()
    assert torch.equal(got[pad], want[pad]), "scale surface padding differs"
    # Fused rounds silu(gate) * up once to bf16, non-fused rounds gate and up: a group whose
    # amax sits at a power-of-two boundary may take the neighbouring exponent.
    differ = (got != want) & ~pad
    assert (got - want).abs().max() <= 1, "a scale differs by more than one exponent"
    real = int((~pad).sum())
    assert differ.sum() <= max(1, real // 50), f"{differ.sum()} of {real} scales differ"
    exp = torch.zeros(2, total, half // 32, dtype=torch.long, device="xpu")
    exp[0, row[~pad], group[~pad]] = got[~pad]
    exp[1, row[~pad], group[~pad]] = want[~pad]
    scale = torch.ldexp(torch.ones_like(exp, dtype=torch.float), exp - 127)
    scale = scale.repeat_interleave(32, dim=-1)
    deq, want_deq = q.float() * scale[0], want_q.float() * scale[1]
    # One e4m3 step at the coarser of the two scales.
    tol = 2**-3 * want_deq.abs() + 2**-9 * torch.maximum(scale[0], scale[1])
    bad = ((deq - want_deq).abs() > tol).sum().item()
    assert bad == 0, f"{bad} of {q.numel()} dequantized values differ"


def _surface_index(m_counts, total, groups, used):
    """Row and group of each of the first `used` surface entries, and the padding mask,
    from packing two index planes through moe_pack_a_scales."""
    assert total < 1024 and groups < 32
    r = torch.arange(total, device="xpu").unsqueeze(1).expand(total, groups)
    g = torch.arange(groups, device="xpu").expand(total, groups)

    def pack(plane):
        e8 = plane.to(torch.uint8).contiguous().view(torch.float8_e8m0fnu)
        return (
            moe_pack_a_scales(e8, m_counts)[0].view(torch.uint8).view(-1)[:used].long()
        )

    lo, hi = pack(r % 256), pack(1 + (r // 256) * 32 + g)
    pad = hi == 0
    return lo + ((hi - 1) // 32).clamp_min(0) * 256, (hi - 1) % 32, pad


def _quant_call(case):
    counts, N, K = [8], 256, 128
    a, b, a_scale, b_scale = _operands("mxfp8", counts, N, K)
    m_counts = _counts(counts)
    out_scale = _surface(8, 1, N // 2)
    desc = moe_a_scale_desc(m_counts, 8, N // 64, torch.float8_e8m0fnu)
    kw = dict(
        m_counts=m_counts, activation="silu", out_scale=out_scale, out_scale_desc=desc
    )
    if case == "desc_only":
        kw["out_scale"] = None
    elif case == "scale_only":
        kw["out_scale_desc"] = None
    elif case == "ocp_mxfp8":
        kw["out_scale_rule"] = "ocp"
    elif case == "ocp_bf16_out":
        a, b, a_scale, b_scale = _operands("mxfp4", counts, N, K)
        kw.update(out_scale=None, out_scale_desc=None, out_scale_rule="ocp")
    elif case == "bad_rule":
        kw["out_scale_rule"] = "floor"
    elif case == "bf16_out_dtype":
        kw["out_dtype"] = torch.bfloat16
    elif case == "no_activation":
        kw["activation"] = None
    elif case == "bf16":
        a = torch.randn(8, K, device="xpu", dtype=torch.bfloat16)
        b = prepack_moe_weights_xe3(
            torch.randn(1, N, K, device="xpu", dtype=torch.bfloat16),
            gate_up=True,
        )
        a_scale = b_scale = None
    elif case == "fp8_tensor":
        a_scale, b_scale = pack_moe_scales_xe3(
            _pow2_scale((8,)),
            _pow2_scale((1,)),
            m_counts,
            N,
            K,
            1,
            is_tensor=True,
            gate_up=True,
        )
    elif case == "bf16_out":
        kw["out"] = torch.empty(8, N // 2, device="xpu", dtype=torch.bfloat16)
    elif case == "small_surface":
        kw["out_scale"] = out_scale[:, :-1]
    elif case == "big_surface":
        kw["out_scale"] = torch.zeros(
            1, out_scale.numel() + 64, dtype=out_scale.dtype, device=out_scale.device
        )
    elif case == "out_aliases_a":
        kw["out"] = a
    elif case == "scale_aliases_out":
        kw["out"] = torch.empty(8, N // 2, device="xpu", dtype=torch.float8_e4m3fn)
        kw["out_scale"] = (
            kw["out"].view(torch.uint8).view(-1)[: out_scale.numel()].view(1, -1)
        )
    elif case == "flat_surface":
        kw["out_scale"] = out_scale.view(-1)
    elif case == "desc_shape":
        kw["out_scale_desc"] = desc[:, :1].contiguous()
    elif case == "f32_surface":
        kw["out_scale"] = out_scale.float()
    elif case == "strided_surface":
        kw["out_scale"] = _surface(8, 1, N // 2).repeat(1, 2)[:, ::2]
    elif case == "i64_desc":
        kw["out_scale_desc"] = desc.long()
    elif case == "odd_out":
        buf = torch.empty(8 * N // 2 + 1, device="xpu", dtype=torch.float8_e4m3fn)
        kw["out"] = buf[1:].view(8, N // 2)
    elif case == "mxfp4_out_width":
        a, b, a_scale, b_scale = _operands("mxfp4", counts, N, K)
        kw["out"] = torch.empty(8, N // 2, device="xpu", dtype=torch.uint8)
    elif case == "n_not_group":
        b = prepack_moe_weights_xe3(
            (torch.randn(1, 96, K, device="xpu") * 0.1).to(torch.float8_e4m3fn),
            gate_up=True,
        )
        a_scale, b_scale = pack_moe_scales_xe3(
            _pow2_scale((8, K // 32)),
            _pow2_scale((1, 96, K // 32)),
            m_counts,
            96,
            K,
            1,
            is_tensor=False,
            gate_up=True,
        )
    return moe_gemm(a, b, a_scale, b_scale, **kw)


@pytest.mark.parametrize(
    "case,match",
    [
        ("desc_only", "out_scale and out_scale_desc go together"),
        ("scale_only", "out_scale and out_scale_desc go together"),
        ("ocp_mxfp8", "out_scale_rule must be 0"),
        ("ocp_bf16_out", "out_scale_rule must be 0"),
        ("no_activation", "needs activation 1"),
        ("bf16", "needs activation 1"),
        ("fp8_tensor", "needs MX scales"),
        ("bf16_out", "MXFP8 output is float8_e4m3fn"),
        ("small_surface", "out_scale needs"),
        ("big_surface", "out_scale needs"),
        ("out_aliases_a", "refer to a single memory location"),
        ("scale_aliases_out", "refer to a single memory location"),
        ("flat_surface", r"out_scale must be \[1, N\]"),
        ("desc_shape", "out_scale_desc must be"),
        ("n_not_group", "multiple of the 32-column MX group"),
        ("f32_surface", "out_scale must be a contiguous float8_e8m0fnu"),
        ("strided_surface", "out_scale must be a contiguous float8_e8m0fnu"),
        ("i64_desc", "out_scale_desc must be a contiguous int32"),
        ("odd_out", "MXFP8 output must start on a 2-byte boundary"),
        ("mxfp4_out_width", r"output.size\(1\) must match N / 4"),
    ],
)
def test_gate_up_quant_rejects(case, match):
    with pytest.raises(RuntimeError, match=match):
        _quant_call(case)


def test_gate_up_quant_uniform_m():
    """The uniform_m hint (the greedy uniform path) writes the same bytes as without it."""
    kind, counts, N, K = "mxfp8", [160] * 4, 512, 256
    test_gate_up_quant_matches_bf16_then_quant(kind, counts, N, K)
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2
    desc = moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu)
    outs = []
    for hint in (None, counts[0]):
        out_scale = _surface(total, e, half)
        q = moe_gemm(
            a,
            b,
            a_scale,
            b_scale,
            m_counts=m_counts,
            activation="silu",
            out_scale=out_scale,
            out_scale_desc=desc,
            uniform_m=hint,
        )
        outs.append((q.view(torch.uint8), out_scale))
    assert torch.equal(outs[0][0], outs[1][0]), "quantized bytes differ with uniform_m"
    assert torch.equal(outs[0][1], outs[1][1]), "scale surface differs with uniform_m"


def test_gate_up_quant_mxfp4_odd_out():
    """MXFP4 is stored a byte at a time: an output at an odd address is accepted and gets the same bytes."""
    counts, N, K = _PLANNED, 512, 256
    a, b, a_scale, b_scale = _operands("mxfp4", counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2
    desc = moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu)
    buf = torch.empty(total * half // 2 + 1, device="xpu", dtype=torch.uint8)
    outs = []
    for out in (None, buf[1:].view(total, half // 2)):
        out_scale = _surface(total, e, half)
        kw = {} if out is None else {"out": out}
        q = moe_gemm(
            a,
            b,
            a_scale,
            b_scale,
            m_counts=m_counts,
            activation="silu",
            out_scale=out_scale,
            out_scale_desc=desc,
            **kw,
        )
        outs.append((q.clone(), out_scale))
    assert torch.equal(outs[0][0], outs[1][0]), (
        "quantized bytes differ at an odd address"
    )
    assert torch.equal(outs[0][1], outs[1][1]), (
        "scale surface differs at an odd address"
    )


_ROUND_TRIP = get_scope_params(
    {"default": CASES},
    {
        "default": [
            ("mxfp8", _PLANNED, 512, 256),
            ("mxfp4", _GREEDY, 1024, 256),
            ("w4a8", _PLANNED, 576, 256),
        ]
    },
)


@pytest.mark.parametrize("kind,counts,N,K", _ROUND_TRIP, ids=_ids(_ROUND_TRIP))
def test_gate_up_quant_feeds_gemm2(kind, counts, N, K):
    """gemm1's q and out_scale go straight into gemm2 and give the same output as the
    torch-quantized bf16 gate/up packed by moe_pack_a_scales."""
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2
    bf16 = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, activation="silu")
    ref_q, ref_exp = (_ref_mxfp4 if kind == "mxfp4" else _ref_mxfp8)(bf16)
    ref_surface, _ = moe_pack_a_scales(
        ref_exp.to("xpu").view(torch.float8_e8m0fnu), m_counts
    )

    out_scale = _surface(total, e, half)
    q = moe_gemm(
        a,
        b,
        a_scale,
        b_scale,
        m_counts=m_counts,
        activation="silu",
        out_scale=out_scale,
        out_scale_desc=moe_a_scale_desc(
            m_counts, total, half // 32, torch.float8_e8m0fnu
        ),
    )

    _, b2, _, b2_scale = _operands(kind, counts, 256, half, gate_up=False)
    got = moe_gemm(
        q, b2, out_scale.view(torch.float8_e8m0fnu), b2_scale, m_counts=m_counts
    )
    want = moe_gemm(ref_q.to("xpu"), b2, ref_surface, b2_scale, m_counts=m_counts)
    assert torch.equal(got, want), "gemm2 on the fused output differs"


# kind, counts, N, K: decode and greedy.
_GRAPH = [
    ("mxfp8", _PLANNED, 512, 256),
    ("mxfp4", _PLANNED, 512, 256),
    ("mxfp8", _GREEDY, 1152, 256),
    ("mxfp4", _GREEDY, 1024, 256),
]


@pytest.mark.skipif(not hasattr(torch.xpu, "XPUGraph"), reason="no XPU graph capture")
@pytest.mark.parametrize(
    "kind,counts,N,K",
    _GRAPH,
    ids=_ids(_GRAPH),
)
def test_gate_up_quant_graph_replay(kind, counts, N, K):
    """One captured fused call, replayed after m_counts (a permutation, same total), A and
    the desc are rewritten in place: q and the scale surface match a fresh eager call."""
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    total, e, half = sum(counts), len(counts), N // 2
    out_scale = _surface(total, e, half)
    desc = moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu)
    kw = dict(activation="silu", out_scale=out_scale, out_scale_desc=desc)

    def run():
        return moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, **kw)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        for _ in range(3):
            run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_q = run()

    for step, perm in enumerate([counts, counts[::-1], counts[1:] + counts[:1]]):
        _, _, a2_scale, _ = _operands(kind, perm, N, K)
        assert a2_scale.shape == a_scale.shape
        torch.manual_seed(step + 1)
        if kind == "mxfp4":
            a2 = torch.randint_like(a, 0, 256)
        else:
            a2 = (torch.randn(a.shape, device="xpu") * 0.1).to(a.dtype)
        a.copy_(a2)
        a_scale.copy_(a2_scale)
        m_counts.copy_(_counts(perm))
        desc.copy_(moe_a_scale_desc(m_counts, total, half // 32, torch.float8_e8m0fnu))
        out_scale.fill_(0xAB)
        graph.replay()
        torch.xpu.synchronize()
        got_q, got_scale = static_q.view(torch.uint8).clone(), out_scale.clone()

        want_scale = _surface(total, e, half)
        want_q = moe_gemm(
            a,
            b,
            a_scale,
            b_scale,
            m_counts=m_counts,
            **(kw | {"out_scale": want_scale}),
        )
        assert torch.equal(got_q, want_q.view(torch.uint8)), f"replay {step}: q differs"
        assert torch.equal(got_scale, want_scale), (
            f"replay {step}: scale surface differs"
        )


@pytest.mark.parametrize("kind", ["mxfp8", "mxfp4"])
def test_gate_up_quant_zero_rows(kind):
    """No rows routed to the rank: an empty q, no launch error."""
    counts, N, K = [0, 0], 512, 256
    a, b, a_scale, b_scale = _operands(kind, counts, N, K)
    m_counts = _counts(counts)
    kw = dict(
        activation="silu",
        out_scale=_surface(0, 2, N // 2),
        out_scale_desc=moe_a_scale_desc(m_counts, 0, N // 64, torch.float8_e8m0fnu),
    )
    q = moe_gemm(a, b, a_scale, b_scale, m_counts=m_counts, **kw)
    assert q.shape == (0, N // 4 if kind == "mxfp4" else N // 2)


@pytest.mark.parametrize("kind,N", [("mxfp8", 512), ("mxfp4", 2048)])
def test_gate_up_quant_many_experts(kind, N):
    """Decode with 1024 experts, most empty: the planned grid's per-expert SLM next to the
    staged tile still fits."""
    test_gate_up_quant_matches_bf16_then_quant(kind, [1] * 8 + [0] * 1016, N, 256)
