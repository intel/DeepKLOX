# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""benchmarks/gdn_shapes.py's "fused" set is benchmark_op_gdn.py's --sweep grid,
which the op benchmark still keeps as its own _SWEEP_* constants until it reads
gdn_shapes.py: a change to one of the two that misses the other fails here. The
op benchmark is read as source, so this needs no GPU and no triton."""

import ast
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _op_sweep():
    tree = ast.parse((REPO_ROOT / "benchmarks" / "benchmark_op_gdn.py").read_text())
    return {
        t.id: ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name) and t.id.startswith("_SWEEP_")
    }


def _shape_sets():
    name = "gdn_shapes_under_test"
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "benchmarks" / "gdn_shapes.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # the dataclass looks its module up
    try:
        spec.loader.exec_module(mod)
    finally:
        del sys.modules[name]
    return mod.SHAPE_SETS


def test_the_fused_set_is_the_op_benchmarks_sweep_grid():
    op, s = _op_sweep(), _shape_sets()["fused"]
    assert {
        "_SWEEP_NUM_K_HEADS": s.num_k_heads,
        "_SWEEP_HEAD_K_DIM": s.head_k_dim,
        "_SWEEP_HEAD_V_DIM": s.head_v_dim,
        "_SWEEP_D_CONV": s.d_conv,
        "_SWEEP_NUM_V_HEADS": list(s.num_v_heads),
        "_SWEEP_PREFILL_BATCH_SIZES": list(s.prefill_batch_sizes),
        "_SWEEP_PREFILL_SEQ_LENS": list(s.prefill_seq_lens),
        "_SWEEP_DECODE_BATCH_SIZES": list(s.decode_batch_sizes),
    } == op


def test_the_qwen38_sets_are_the_model_profile_batches():
    sets = _shape_sets()
    for name, tokens in (("qwen38", (1,)), ("qwen38-mtp", (4,))):
        s = sets[name]
        assert (s.num_k_heads, s.num_v_heads, s.head_k_dim, s.head_v_dim, s.d_conv) == (
            8,
            (24,),
            128,
            128,
            4,
        )
        assert s.decode_tokens == tokens and s.gating == "fused"
    assert sets["qwen38"].decode_batch_sizes == (2, 3, 8, 13, 14, 16, 20)
    assert sets["qwen38-mtp"].decode_batch_sizes == (
        2,
        4,
        5,
        12,
        16,
        19,
        20,
        22,
        24,
        28,
        30,
        32,
    )
