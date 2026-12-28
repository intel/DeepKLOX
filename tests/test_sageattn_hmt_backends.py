# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Run HMT regression cases with each process-cached backend."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from deepklox import _C


@pytest.mark.skipif(
    not torch.xpu.is_available() or not hasattr(_C, "is_xe3p") or not _C.is_xe3p(),
    reason="HMT backend tests require CRI (Xe3P)",
)
@pytest.mark.skipif(
    not all(hasattr(_C, name) for name in (
        "sageattn_v2", "sageattn_v3_hybrid", "sageattn_phhybrid"
    )),
    reason="HMT backend tests require Sage V2, V3 hybrid, and PhHybrid",
)
@pytest.mark.parametrize("backend", [None, "fwht", "gemm"], ids=["default", "fwht", "gemm"])
def test_hmt_backend_in_fresh_process(backend):
    tests = Path(__file__).resolve().parent
    cases = [
        "test_sageattn_quant_split.py::test_v2_nhd_rotated_pair_keeps_lane_head_and_tail_order",
        "test_sageattn_quant_split.py::test_v2_rotated_quantize_accepts_offset_and_wide_unused_batch_stride",
        "test_sageattn_quant_split.py::test_mx_qk_hmt_long_pair_boundary",
        "test_sageattn_quant_split.py::test_mx_qk_hmt_accepts_overlapping_token_stride",
        "test_sageattn_quant_split.py::test_mx_qk_rotated_accepts_eight_byte_pitches",
        "test_sageattn_v2_split_smooth_rotation.py::test_rotated_mxfp8_gqa_batch_matches_fp32_reference",
        "test_sageattn_phhybrid.py::test_phhybrid_mxfp8_mapped_original_head_ids",
        "test_sageattn_phhybrid.py::test_phhybrid_fp8_hmt_reference_accuracy",
        "test_sageattn_phhybrid.py::test_phhybrid_fp8_hmt_coherent_rows_do_not_clip",
        "test_sageattn_v3.py::test_pure_long_kv_hmt_selective_matches_reference",
        "test_sageattn_v3.py::test_pure_long_kv_hmt_long_pair_boundary",
        "test_sageattn_v3.py::test_pure_long_kv_hmt_random_matches_reference",
    ]
    env = os.environ.copy()
    if backend is None:
        env.pop("DEEPKLOX_HMT_BACKEND", None)
    else:
        env["DEEPKLOX_HMT_BACKEND"] = backend
    safe_path_args = ["-P"] if sys.version_info >= (3, 11) else []
    subprocess.run(
        [
            sys.executable,
            *safe_path_args,
            "-m",
            "pytest",
            "--import-mode=append",
            "-q",
            *(str(tests / case) for case in cases),
        ],
        # Before Python 3.11, -m always adds the working directory to sys.path.
        cwd=None if safe_path_args else tests,
        env=env,
        check=True,
    )
