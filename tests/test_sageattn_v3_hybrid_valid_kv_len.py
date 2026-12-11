# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""sageattn_v3_hybrid(valid_kv_len=...) key-padding mask check (CRI only).

Compares against bf16 torch SDPA with the key mask ``arange(S) < valid`` and
against the unmasked path. Q rows past valid_kv_len are still computed and
compared. The padded K/V tail is filled with large garbage so a leak through
the softmax or the MX block scales shows up as a big error.

  python tests/test_sageattn_v3_hybrid_valid_kv_len.py
  python -m pytest tests/test_sageattn_v3_hybrid_valid_kv_len.py -v -s
"""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deepklox import sageattn_v3_hybrid
from deepklox.sageattn_interface import _HAS_V3_HYBRID, _is_cri


def _available():
    return torch.xpu.is_available() and _is_cri() and _HAS_V3_HYBRID


pytestmark = pytest.mark.skipif(
    not _available(), reason="needs a CRI build with SageAttention V3 Hybrid")

H, D = 8, 128
CASES = [(2048, 1500), (4096, 4000), (4160, 4100)]
# Loose floors; MX4 Q/K + MX8 P/V on gaussian data sits around cos ~0.98.
COS_MIN = 0.97


def _metrics(out, ref):
    o = out.float().flatten()
    r = ref.float().flatten()
    cos = F.cosine_similarity(o, r, dim=0).item()
    rel = ((o - r).norm() / r.norm().clamp_min(1e-12)).item()
    return cos, rel


def _make(S, valid, seed=0, garbage=True):
    g = torch.Generator(device="xpu").manual_seed(seed)
    shape = (1, H, S, D)
    q = torch.randn(shape, generator=g, device="xpu", dtype=torch.bfloat16)
    k = torch.randn(shape, generator=g, device="xpu", dtype=torch.bfloat16)
    v = torch.randn(shape, generator=g, device="xpu", dtype=torch.bfloat16)
    if garbage and valid < S:
        # Huge padded rows: would dominate the softmax and every V block scale
        # they share if they leaked.
        k[:, :, valid:] = 300.0
        v[:, :, valid:] = -5000.0
    return q, k, v


def _ref(q, k, v, valid):
    S = q.shape[2]
    mask = None
    if valid is not None:
        mask = (torch.arange(S, device=q.device) < valid).view(1, 1, 1, S)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def _ref_lse_log2(q, k, valid):
    s = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
    if valid is not None:
        s[..., valid:] = -float("inf")
    return torch.logsumexp(s, dim=-1) / math.log(2.0)


def _run_case(S, valid, layout="HND"):
    q, k, v = _make(S, valid)
    ref = _ref(q, k, v, valid)
    if layout == "NHD":
        qn, kn, vn = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        out = sageattn_v3_hybrid(qn, kn, vn, tensor_layout="NHD",
                                 valid_kv_len=valid).transpose(1, 2)
    else:
        out = sageattn_v3_hybrid(q, k, v, valid_kv_len=valid)
    torch.xpu.synchronize()
    cos, rel = _metrics(out, ref)
    # Rows past valid (padding queries) are computed too; report them apart.
    cos_tail = rel_tail = float("nan")
    if valid < S:
        cos_tail, rel_tail = _metrics(out[:, :, valid:], ref[:, :, valid:])
    return cos, rel, cos_tail, rel_tail


@pytest.mark.parametrize("S,valid", CASES)
@pytest.mark.parametrize("layout", ["HND", "NHD"])
def test_valid_kv_len_vs_sdpa(S, valid, layout):
    cos, rel, cos_tail, rel_tail = _run_case(S, valid, layout)
    print(f"\n{layout} S={S} valid={valid}: cos={cos:.5f} rel={rel:.4f} "
          f"| q-rows>=valid cos={cos_tail:.5f} rel={rel_tail:.4f}")
    assert math.isfinite(cos) and cos >= COS_MIN
    assert cos_tail >= COS_MIN


@pytest.mark.parametrize("S", [2048, 4096, 4160])
def test_no_mask_path_unchanged(S):
    q, k, v = _make(S, S, garbage=False)
    ref = _ref(q, k, v, None)
    out_none = sageattn_v3_hybrid(q, k, v)
    out_full = sageattn_v3_hybrid(q, k, v, valid_kv_len=S)
    out_pos = sageattn_v3_hybrid(q, k, v, "HND", False)  # old positional call
    torch.xpu.synchronize()
    cos, rel = _metrics(out_none, ref)
    print(f"\nno-mask S={S}: cos={cos:.5f} rel={rel:.4f}")
    assert torch.equal(out_none, out_full)
    assert torch.equal(out_none, out_pos)
    assert cos >= COS_MIN


@pytest.mark.parametrize("S,valid", CASES)
def test_lse_masked(S, valid):
    q, k, v = _make(S, valid)
    _, lse = sageattn_v3_hybrid(q, k, v, return_lse=True, valid_kv_len=valid)
    torch.xpu.synchronize()
    ref = _ref_lse_log2(q, k, valid)
    err = (lse - ref).abs().max().item()
    print(f"\nlse S={S} valid={valid}: max|dlse|={err:.4f} (log2 units)")
    # Unmasked garbage (k=300) would push the LSE up by thousands.
    assert err < 1.0


def test_garbage_tail_does_not_matter():
    S, valid = 4160, 4100
    q, k, v = _make(S, valid, garbage=False)
    a = sageattn_v3_hybrid(q, k, v, valid_kv_len=valid)
    k2, v2 = k.clone(), v.clone()
    k2[:, :, valid:] = 300.0
    v2[:, :, valid:] = float("nan")
    b = sageattn_v3_hybrid(q, k2, v2, valid_kv_len=valid)
    torch.xpu.synchronize()
    assert torch.equal(a, b)


def test_bad_valid_kv_len():
    q, k, v = _make(128, 128, garbage=False)
    for bad in (0, -1, 129):
        with pytest.raises(ValueError):
            sageattn_v3_hybrid(q, k, v, valid_kv_len=bad)


def main():
    print(f"H={H} D={D} bf16 HND, reference = SDPA with key mask")
    print(f"{'case':>22} | {'cos':>8} {'rel':>8} | {'cos q>=v':>8} {'rel q>=v':>8}")
    for S in (2048, 4096, 4160):
        q, k, v = _make(S, S, garbage=False)
        out = sageattn_v3_hybrid(q, k, v)
        cos, rel = _metrics(out, _ref(q, k, v, None))
        print(f"{'no-mask S=' + str(S):>22} | {cos:8.5f} {rel:8.4f} |")
    for layout in ("HND", "NHD"):
        for S, valid in CASES:
            cos, rel, ct, rt = _run_case(S, valid, layout)
            tag = f"{layout} {S}/{valid}"
            print(f"{tag:>22} | {cos:8.5f} {rel:8.4f} | {ct:8.5f} {rt:8.4f}")
    for S, valid in CASES:
        q, k, v = _make(S, valid)
        _, lse = sageattn_v3_hybrid(q, k, v, return_lse=True, valid_kv_len=valid)
        err = (lse - _ref_lse_log2(q, k, valid)).abs().max().item()
        print(f"{'lse ' + str(S) + '/' + str(valid):>22} | max|dlse| {err:.4f} (log2)")


if __name__ == "__main__":
    if not _available():
        sys.exit("needs a CRI build with SageAttention V3 Hybrid")
    main()
