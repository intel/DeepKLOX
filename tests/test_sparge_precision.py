# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparge attention accuracy against an exact FP32 reference (CRI).

Every variant is scored on sampled query rows, splitting the error into
  * routing error: exact attention over the selected blocks vs. full attention;
  * kernel error:  the kernel vs. that masked exact attention.
The BF16 ``fa`` backend is the control for the MXFP4 ``sage_v3_hybrid`` and
``sage_v3_pure`` (when built).

Real model inputs: point ``DEEPKLOX_SPARGE_QKV_DIR`` at ``*.pt`` dumps holding
``{"q", "k", "v"}`` NHD ``[1, S, H, D]`` bf16 tensors; ``-s`` prints the tables.

    ZE_FLAT_DEVICE_HIERARCHY=FLAT ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
        DEEPKLOX_SPARGE_QKV_DIR=/path/to/dumps pytest -s tests/test_sparge_precision.py
    python tests/test_sparge_precision.py /path/to/qkv.pt   # one table

DEEPKLOX_KERNEL_TEST_SCOPE=ci (set by ci/ci_env.sh) shrinks the synthetic case
for CI; the default full scope runs H=8 S=8192.
"""

import glob
import math
import os
import sys

import pytest
import torch

from deepklox import sparge_interface as sp
from tests.test_sparge import _clustered, requires_fa, requires_hybrid
from tests.utils import get_scope_params, get_test_scope

TOPKS = (1.0, 0.5, 0.3)
# CI keeps two Q blocks of the D=128 hybrid (BLK_Q=512) and eight K blocks.
SYNTHETIC = get_scope_params(
    {"default": {"H": 8, "S": 8192, "num_rows": 1024, "topks": TOPKS}},
    {"default": {"H": 1, "S": 1024, "num_rows": 256, "topks": (1.0, 0.3)}},
)

K_BLOCK = 128
NUM_ROWS = 1024
# BF16 FlashAttention vs. exact FP32: anything lower is a kernel bug.
FA_MIN_COS = 0.9995
# Floor for the MXFP4 QK / MXFP8 PV hybrid vs. exact FP32 attention.
HYBRID_MIN_COS = float(os.getenv("DEEPKLOX_SPARGE_HYBRID_MIN_COS", "0.99"))
HYBRID_MIN_HEAD_COS = float(os.getenv("DEEPKLOX_SPARGE_HYBRID_MIN_HEAD_COS", "0.98"))

BACKENDS = ("fa", "sage_v3_hybrid") + (("sage_v3_pure",) if sp._HAS_PURE_SPARSE else ())
# Sparse SageAttention backend -> the results key of its dense kernel.
_DENSE_OF = {"sage_v3_hybrid": "dense_hybrid", "sage_v3_pure": "dense_pure"}


def _exact_rows(q, k, v, rows, keep=None, blk_q=None):
    """FP32 attention for query ``rows`` of NHD ``[1, S, H, D]`` inputs,
    restricted to the block map ``keep`` ``[1, H, Nq, Nk]`` when given."""
    _, S, H, D = q.shape
    out = torch.empty(H, rows.numel(), D, dtype=torch.float32, device=q.device)
    for h in range(H):
        s = (q[0, rows, h].float() @ k[0, :, h].float().T) * D ** -0.5
        if keep is not None:
            cols = keep[0, h, rows // blk_q].repeat_interleave(K_BLOCK, -1)[:, :S]
            s = s.masked_fill(~cols, -math.inf)
        out[h] = torch.softmax(s, -1) @ v[0, :, h].float()
    return out


def _score(out, ref):
    """Cosine (global and worst head) and relative L2 of ``[H, n, D]`` rows."""
    o, r = out.double().flatten(1), ref.double().flatten(1)
    head_cos = torch.nn.functional.cosine_similarity(o, r, dim=-1)
    return {
        "cos": float(torch.nn.functional.cosine_similarity(o.flatten(), r.flatten(), dim=0)),
        "head_cos": float(head_cos.min()),
        "head": int(head_cos.argmin()),
        "rel_l2": float((o - r).norm() / r.norm()),
    }


def evaluate(q, k, v, backends=BACKENDS, topks=TOPKS, num_rows=NUM_ROWS, seed=0):
    """Score sparge on NHD ``[1, S, H, D]`` bf16 XPU inputs.

    Returns ``{(backend, topk): {"exact": score, "kernel": score,
    "route": score, "sparsity": float}}``; ``"dense_hybrid"`` /
    ``"dense_pure"`` hold the dense V3 kernels at ``topk=1.0``.
    """
    from deepklox import sageattn_v3, sageattn_v3_hybrid

    _, S, H, D = q.shape
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows = torch.randperm(S, generator=g)[:min(num_rows, S)].sort().values.to(q.device)
    exact = _exact_rows(q, k, v, rows)
    taken = lambda o: o[0, rows].permute(1, 0, 2).float()  # NHD -> [H, n, D]

    results = {}
    dense_fns = {"sage_v3_hybrid": sageattn_v3_hybrid, "sage_v3_pure": sageattn_v3}
    for backend, fn in dense_fns.items():
        if backend in backends:
            s = _score(taken(fn(q, k, v, tensor_layout="NHD", sparsity=0.0)), exact)
            results[(_DENSE_OF[backend], 1.0)] = {"exact": s, "kernel": s, "route": None, "sparsity": 0.0}
    for backend in backends:
        blk_q, _ = sp.block_shape(backend, D)
        for topk in topks:
            index, count, bm = sp.sparge_route(
                q, k, q_block=blk_q, k_block=K_BLOCK, tensor_layout="NHD", topk=topk,
                return_block_map=True)
            oracle = exact if bool(bm.all()) else _exact_rows(q, k, v, rows, bm, blk_q)
            out = sp.block_sparse_attn(q, k, v, index, count, k_block_size=K_BLOCK,
                                       tensor_layout="NHD", backend=backend, validate=False)
            results[(backend, topk)] = {
                "exact": _score(taken(out), exact),
                "kernel": _score(taken(out), oracle),
                "route": _score(oracle, exact),
                "sparsity": 1.0 - float(bm.float().mean()),
            }
    return results


def format_table(results, title=""):
    lines = [title,
             f"{'variant':<24}{'sparsity':>9}{'cos':>10}{'min head':>15}{'rel_l2':>9}"
             f"{'kernel cos':>12}{'route cos':>11}"]
    for (backend, topk), r in results.items():
        e = r["exact"]
        route = f"{r['route']['cos']:.6f}" if r["route"] else "-"
        lines.append(
            f"{backend + ' topk=' + format(topk, '.2f'):<24}{r['sparsity']:>9.3f}{e['cos']:>10.6f}"
            f"{e['head_cos']:>10.6f} h{e['head']:<3}{e['rel_l2']:>9.4f}"
            f"{r['kernel']['cos']:>12.6f}{route:>11}")
    return "\n".join(lines)


def check_kernels(results):
    """Block skipping must add no error beyond each kernel's own arithmetic.
    Routing error is reported, not gated: it is the topk/cdf trade-off."""
    for (backend, topk), r in results.items():
        if backend == "fa":
            assert r["kernel"]["cos"] >= FA_MIN_COS, \
                f"fa topk={topk}: BF16 kernel vs masked exact {r['kernel']}"
    for sparse_backend, dense_key in _DENSE_OF.items():
        if (dense_key, 1.0) not in results:
            continue
        dense = results[(dense_key, 1.0)]
        assert results[(sparse_backend, 1.0)]["exact"] == dense["exact"], \
            f"{sparse_backend}: all-selected must equal dense"
        for (backend, topk), r in results.items():
            if backend == sparse_backend:
                assert r["kernel"]["cos"] >= dense["exact"]["cos"] - 0.005, \
                    f"{backend} topk={topk}: kernel {r['kernel']} vs dense {dense['exact']}"


def check_hybrid_floor(results):
    dense = results[("dense_hybrid", 1.0)]["exact"]
    assert dense["cos"] >= HYBRID_MIN_COS, f"dense sage_v3_hybrid vs exact FP32 {dense} < {HYBRID_MIN_COS}"
    assert dense["head_cos"] >= HYBRID_MIN_HEAD_COS, \
        f"dense sage_v3_hybrid worst head {dense} < {HYBRID_MIN_HEAD_COS}"


# MXFP4 Q/K loses ~0.06 cosine on Wan2.2 layer-0 self-attention (worst head
# 0.74), where per-tensor FP8 Q/K (phhybrid) keeps 0.994. Wan runs blocks
# 0,33,34,38 dense (SAGE_ATTN_FORCE_SDPA_BLOCKS) for this reason.
_KNOWN_MXFP4_LOSS = pytest.mark.xfail(
    reason="sage_v3_hybrid MXFP4 Q/K is below the accuracy floor on DiT inputs", strict=False)


# ---------------------------------------------------------------------------
# Synthetic DiT-like inputs: clustered tokens, per-head channel outliers and
# a few sharp heads -- the structure that stresses per-block MXFP4 scales.
# ---------------------------------------------------------------------------
def _dit_like(H, S, D, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = []
    for i in range(3):
        x = _clustered(1, H, S, D, 64, seed * 3 + i, "cpu", torch.float32)
        bias = torch.zeros(1, H, 1, D)
        ch = torch.randint(0, D, (H, 4), generator=g)
        bias[0, torch.arange(H).unsqueeze(1), 0, ch] = 8.0 * torch.randn(H, 4, generator=g)
        x = x + bias
        if i == 0:  # sharp heads: larger logits concentrate the softmax
            x[:, : max(1, H // 4)] *= 3.0
        out.append(x.transpose(1, 2).contiguous().to(torch.bfloat16).to("xpu"))
    return out


_CACHE = {}


def _synthetic_results():
    if "synthetic" not in _CACHE:
        H, S = SYNTHETIC["H"], SYNTHETIC["S"]
        q, k, v = _dit_like(H, S, 128, seed=3)
        _CACHE["synthetic"] = evaluate(q, k, v, topks=SYNTHETIC["topks"],
                                        num_rows=SYNTHETIC["num_rows"])
        print("\n" + format_table(_CACHE["synthetic"], f"synthetic DiT-like H={H} S={S} D=128"))
    return _CACHE["synthetic"]


@requires_fa
@requires_hybrid
def test_sparse_kernels_add_no_error_synthetic():
    check_kernels(_synthetic_results())


@requires_fa
@requires_hybrid
@pytest.mark.skipif(get_test_scope() == "ci", reason="known-xfail accuracy floor; full scope only")
@_KNOWN_MXFP4_LOSS
def test_hybrid_accuracy_floor_synthetic():
    check_hybrid_floor(_synthetic_results())


def _dumps():
    root = os.getenv("DEEPKLOX_SPARGE_QKV_DIR")
    return sorted(glob.glob(os.path.join(root, "*.pt"))) if root else []


def _load(path):
    t = torch.load(path, map_location="cpu", weights_only=True)  # dumps are plain tensors
    return (t[n].to("xpu").contiguous() for n in ("q", "k", "v"))


def _real_results(path):
    if path not in _CACHE:
        q, k, v = _load(path)
        _CACHE[path] = evaluate(q, k, v)
        print("\n" + format_table(_CACHE[path], f"{os.path.basename(path)} {tuple(q.shape)}"))
    return _CACHE[path]


requires_dumps = pytest.mark.skipif(not _dumps(), reason="set DEEPKLOX_SPARGE_QKV_DIR to Q/K/V dumps")


@requires_fa
@requires_hybrid
@requires_dumps
@pytest.mark.parametrize("path", _dumps(), ids=os.path.basename)
def test_sparse_kernels_add_no_error_real(path):
    check_kernels(_real_results(path))


@requires_fa
@requires_hybrid
@requires_dumps
@_KNOWN_MXFP4_LOSS
@pytest.mark.parametrize("path", _dumps(), ids=os.path.basename)
def test_hybrid_accuracy_floor_real(path):
    check_hybrid_floor(_real_results(path))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        q, k, v = _load(p)
        print(format_table(evaluate(q, k, v), f"{os.path.basename(p)} {tuple(q.shape)}"))
