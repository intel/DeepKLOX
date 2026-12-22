# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""deepklox.moe_gemm on the MoE layer shapes of served models.

The rows are benchmarks/moe_model_shapes.py TEST_KEYS (CI_KEYS at ci scope): real
per-expert row counts and num_tokens, compared with benchmarks/benchmark_moe_gemm.py's
reference. benchmarks/benchmark_moe_shapes.py times the same rows.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
import deepklox
from deepklox.moe_scales import pack_moe_scales_xe3
from deepklox.moe_weights import prepack_moe_weights_xe3

from .utils import get_scope_params

_BENCHMARKS = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(_BENCHMARKS))
import moe_model_shapes as shapes  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    "benchmark_moe_gemm", _BENCHMARKS / "benchmark_moe_gemm.py"
)
bm = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bm)

pytestmark = pytest.mark.skipif(
    not (torch.xpu.is_available() and deepklox._C.is_xe3p()),
    reason="Xe3-only: the MoE grouped GEMM runs on CRI (Xe3P)",
)

_ROWS = {row.key: row for row in shapes.rows()}
FULL_SCOPE_PARAMS = {"default": [_ROWS[key] for key in shapes.TEST_KEYS]}
CI_SCOPE_PARAMS = {
    "default": [_ROWS[key] for key in shapes.TEST_KEYS if key in shapes.CI_KEYS]
}


def make_case(row):
    """The benchmark_moe_gemm Case of one row."""
    params = {
        "dtype": row.dtype,
        "bm_name": row.name,
        "m": row.workload.tokens,
        "n": row.n,
        "k": row.k,
        "m_per_expert": row.counts(),
        "verify": "device",
    }
    return bm.make_case(params)


def test_keys_exist():
    assert set(shapes.TEST_KEYS) <= set(_ROWS)
    assert shapes.CI_KEYS <= set(shapes.TEST_KEYS)


@pytest.mark.parametrize(
    "row",
    get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS),
    ids=lambda row: row.name,
)
def test_model_shape_row(row):
    case = make_case(row)
    assert not case.skip, case.skip
    torch.manual_seed(0)
    a, weights, scales, out, reference = bm.prepare_case(
        case, torch, pack_moe_scales_xe3, prepack_moe_weights_xe3, verify=True
    )
    runner = bm.MoeGemmRunner(
        torch, deepklox, case, a, weights, scales, out, num_tokens=row.workload.tokens
    )
    bm.check_against_reference(runner, out, reference, torch)


def test_counts_are_a_real_routing():
    """Every row's counts sum to its routed rows and give no expert more rows
    than tokens (a token routes to an expert once: num_tokens bounds them)."""
    for row in shapes.rows():
        counts = row.counts()
        assert sum(counts) == row.rows, row.key
        assert max(counts) <= row.workload.tokens, row.key
