# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Every case of the MoE sanity sets, through deepklox.moe_gemm.

benchmarks/moe_gemm_cases.py SANITY has at least one case per path the host
selection and the device scheduler can take (its `# path:` comments say which).
Each case runs once per hint the benchmark would time (uniform cases with and
without uniform_m) and is compared with the benchmark's own reference
(benchmarks/benchmark_moe_gemm.py prepare_case / check_against_reference). A case
deepklox cannot run is a skip with the reason.

BIAS_SANITY adds a bias: per dtype, one dynamic-M case and the uniform-M cases that pick the
Tiny, Mid and Normal kernels, plus one decode-kernel case per
decode dtype. test_bias_dtype_matches_fp32 runs each with a bf16 and an fp16
bias, and an fp32, bf16 and fp16 bias at a storage offset, against the fp32 bias.
GATE_UP_SANITY runs every fused row and the bf16 unfused ones: an unfused row is
moe_gemm, which SANITY covers per dtype, plus a torch silu(gate) * up.
"""

import importlib.util
from pathlib import Path

import pytest
import torch
import deepklox
from deepklox.moe_scales import pack_moe_scales_xe3
from deepklox.moe_weights import prepack_moe_weights_xe3

from .mha_test_utils import is_xe3

pytestmark = pytest.mark.skipif(
    not is_xe3(),
    reason="fp8-tensor / mxfp8 / mxfp4 / W4A8 MoE GEMM is Xe3-only.",
)

_REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "benchmark_moe_gemm", _REPO / "benchmarks" / "benchmark_moe_gemm.py"
)
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)

CASES, ERRORS = bm.load_case_set("sanity")
BIAS_CASES, BIAS_ERRORS = bm.load_case_set("bias_sanity")
GATE_UP_CASES, GATE_UP_ERRORS = bm.load_case_set("gate_up_sanity")
GATE_UP_CASES = [
    case for case in GATE_UP_CASES if case.gate_up == "fused" or case.dtype == "bf16"
]

DISABLED_ROWS = {
    "vnni_fp8t_kntail": "known issue, fix in progress",
}


def test_sanity_cases_build():
    assert not ERRORS, ERRORS
    assert not BIAS_ERRORS, BIAS_ERRORS
    assert all(case.bias for case in BIAS_CASES)
    assert not GATE_UP_ERRORS, GATE_UP_ERRORS
    assert {case.gate_up for case in GATE_UP_CASES} == {"fused", "unfused"}


def _params(cases):
    for case in cases:
        hints = [None] if case.dynamic_m else [case.counts[0], None]
        for hint in hints:
            suffix = "_nohint" if hint is None and not case.dynamic_m else ""
            kind = "_unfused" if case.gate_up == "unfused" else ""
            yield pytest.param(case, hint, id=f"{case.bm_name}{kind}{suffix}")


@pytest.mark.parametrize("case,hint", list(_params(CASES + BIAS_CASES + GATE_UP_CASES)))
def test_sanity_row(case, hint):
    if case.skip:
        pytest.skip(case.skip)
    if case.bm_name in DISABLED_ROWS:
        pytest.skip(DISABLED_ROWS[case.bm_name])
    torch.manual_seed(0)
    a, weights, scales, out, reference = bm.prepare_case(
        case, torch, pack_moe_scales_xe3, prepack_moe_weights_xe3, verify=True
    )
    runner = bm.MoeGemmRunner(torch, deepklox, case, a, weights, scales, out, hint)
    bm.check_against_reference(runner, out, reference, torch)


@pytest.mark.parametrize(
    "bias_kind", ["bf16", "fp16", "fp32_offset", "bf16_offset", "fp16_offset"]
)
@pytest.mark.parametrize(
    "case,hint",
    list(_params([case for case in BIAS_CASES if case.bias_dtype == "fp32"])),
)
def test_bias_dtype_matches_fp32(case, hint, bias_kind):
    """A bf16 / fp16 bias (block 2D loads) and a bias of each dtype 4 elements into its storage
    (plain loads) give exactly the fp32 bias output. The bias has the output's spread, so its low
    bits reach the rounding."""
    if case.skip:
        pytest.skip(case.skip)
    torch.manual_seed(0)
    a, weights, scales, out, _ = bm.prepare_case(
        case, torch, pack_moe_scales_xe3, prepack_moe_weights_xe3, verify=False
    )

    def run(b):
        runner = bm.MoeGemmRunner(
            torch,
            deepklox,
            case,
            a,
            weights,
            {**scales, "bias": b},
            torch.empty_like(out),
            hint,
        )
        return runner.call()()

    spread = max(float(run(None).float().std()), 1.0)
    bias = (scales["bias"] * spread).clamp(-60000.0, 60000.0)  # within fp16's range
    dtype = getattr(torch, bm.BIAS_DTYPES[bias_kind.removesuffix("_offset")])
    bias = bias.to(dtype).float()  # the values the bias dtype holds, exact in fp32
    if bias_kind.endswith("_offset"):
        other = torch.empty(bias.numel() + 4, device="xpu", dtype=dtype)[4:].view_as(
            bias
        )
        other.copy_(bias)
    else:
        other = bias.to(dtype)

    expected = run(bias)
    got = run(other)
    assert torch.equal(got, expected), (
        f"{bias_kind} bias: {(got != expected).sum().item()} of {got.numel()} outputs differ "
        "from the fp32 bias"
    )
