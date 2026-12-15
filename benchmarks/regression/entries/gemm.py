# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GEMM family: MoE grouped GEMM, router GEMM, gated MLA GEMM."""

from ... import moe_gemm_cases
from ..entry import Entry

# --- moe_gemm: the regression_* case sets of benchmarks/moe_gemm_cases.py ----
_MOE = "benchmarks.benchmark_moe_gemm"


def _moe(name, dtypes):
    return Entry(
        name=f"moe_gemm.{name}",
        group="moe_gemm",
        module=_MOE,
        tiers={
            "smoke": [["--case-set", moe_gemm_cases.regression_smoke_set(name)]],
            "full": [["--case-set", "regression_full", "--dtype", d] for d in dtypes],
        },
        timeout_s=1200,
    )


def _moe_gate_up():
    """The up projection's w13 with SiLU: a fused and an unfused row per case."""
    return Entry(
        name="moe_gemm.gate_up",
        group="moe_gemm",
        module=_MOE,
        tiers={
            "smoke": [["--case-set", "regression_smoke_gate_up"]],
            "full": [
                ["--case-set", "regression_full_gate_up", "--dtype", d]
                for d in moe_gemm_cases.GATE_UP_DTYPES
            ],
        },
        timeout_s=1200,
    )


# fmt: off
# --- router_gemm / gated_mla_gemm: direct scripts --------------------------
# Router: Hunyuan-V4 experts N=192, hidden K=4096. Gated MLA: TP8 (N=2048), K=6144.
_ROUTER = ["--n", "192", "--k", "4096", "--check"]
_GATED = ["--tp", "8", "--check"]

# --- benchmark_gemm.py rows (router_gemm and gated_mla_gemm) ---------------


def _row(kernel, m, n, k):
    return ["--case", f"{kernel} --bm_name=cfg --m={m} --n={n} --k={k} "
                      "--iterations=100 --verify=false"]


_CFG_M = (1, 16, 256, 4096)

ENTRIES = [
    *(_moe(name, dtypes) for name, (dtypes, _) in moe_gemm_cases.REGRESSION_GROUPS.items()),
    _moe_gate_up(),
    Entry(
        name="router_gemm.bf16x2",
        group="router_gemm",
        module="benchmarks.benchmark_router_gemm",
        tiers={
            "smoke": [[*_ROUTER, "--m", "8,64,2048"]],
            # The script's N x K x M grid, one process per N.
            "full": [["--n", n, "--check"] for n in ("128", "192", "256")],
        },
        timeout_s=1200,
    ),
    Entry(
        name="router_gemm.gemm_cfg",
        group="router_gemm",
        module="benchmarks.benchmark_gemm",
        tiers={
            "smoke": [[*_row("router_gemm", 8, 192, 4096),
                       *_row("router_gemm", 2048, 192, 4096)]],
            "full": [[a for m in _CFG_M for a in _row("router_gemm", m, 192, k)]
                     for k in (3072, 4096, 6144)],
        },
    ),
    Entry(
        name="gated_mla_gemm.mla",
        group="gated_mla_gemm",
        module="benchmarks.benchmark_gated_mla_gemm",
        tiers={
            "smoke": [[*_GATED, "--m", "8,256,2048"]],
            # The script's TP x M grid, one process per TP.
            "full": [["--tp", tp] for tp in ("1", "2", "4", "8")],
        },
        timeout_s=1200,
    ),
    Entry(
        name="gated_mla_gemm.gemm_cfg",
        group="gated_mla_gemm",
        module="benchmarks.benchmark_gemm",
        tiers={
            "smoke": [[*_row("gated_mla_gemm", 8, 2048, 6144),
                       *_row("gated_mla_gemm", 2048, 2048, 6144)]],
            "full": [[a for m in _CFG_M for a in _row("gated_mla_gemm", m, n, 6144)]
                     for n in (2048, 4096, 8192, 16384)],
        },
    ),
]
# fmt: on
