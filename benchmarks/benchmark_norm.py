# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the fused normalization kernels of deepklox/norm_interface.py.

  op                     kernel                                     reference
  add_rms_norm_quant     add_rms_norm_dynamic_quant_forward         torch (this file)
  layer_norm_quant       fused_add_layer_norm_quant (Xe3P)          tests/test_fused_add_layer_norm_quant.py
  rope_quant             fused_norm_rope_quant (Xe3P)               tests/test_fused_norm_rope_quant.py
  head_rms_norm          head_rms_norm_forward (in place)           torch (this file)
  head_rms_norm_quant    head_rms_norm_dynamic_quant_forward        torch (this file)
  qk_rms_norm            qk_rms_norm_forward (in place)             torch (this file)
  grouped_rmsnorm        grouped_gemma_rmsnorm                      tests/test_hc_ple.py
  dsv4_qrope_kv_insert   fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert
                         (apply_q_norm=False, MXFP8 KV)             tests/test_fused_deepseek_v4_qrope_kv_insert.py

Hidden sizes: DeepSeek V3 7168, Qwen3 4096, GLM 5120 / 6144, Wan 5120 (40 x 128).
Head ops use Qwen3 attention heads (64 q, 4 kv, head_dim 128).

  python benchmarks/benchmark_norm.py
  python benchmarks/benchmark_norm.py --op add_rms_norm_quant --tokens 1,128,4096 --hidden 7168
  python -m benchmarks.benchmark_norm --op rope_quant --tokens 7176 --heads 40 --precision bf16,mxfp4
  python benchmarks/benchmark_norm.py --op dsv4_qrope_kv_insert --tokens 8,2048 --heads 16,64
"""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

try:
    from benchmarks import kernel_bench_common as kb
except ModuleNotFoundError:
    import kernel_bench_common as kb

DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32,
          "fp8": torch.float8_e4m3fn, "int8": torch.int8}
QUANT_MAX = {torch.float8_e4m3fn: 448.0, torch.int8: 127.0}
EPS = 1e-6
HEAD_DIM = 128


def _n(dtype):
    return next(k for k, v in DTYPES.items() if v == dtype)


def _bytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def _rms(x, w, eps=EPS):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * w.float()


# --- add_rms_norm_quant ------------------------------------------------------
def add_rms_norm_quant(tokens, hidden, dt, qt, a):
    def build():
        from deepklox import add_rms_norm_dynamic_quant_forward as op

        torch.manual_seed(0)
        h = torch.randn(tokens, hidden, dtype=dt, device="xpu")
        r = torch.randn(tokens, hidden, dtype=dt, device="xpu")
        w = torch.rand(hidden, dtype=torch.float32, device="xpu") + 0.5
        smooth = torch.rand(hidden, dtype=torch.float32, device="xpu") + 0.5

        def outs():
            return (torch.empty(tokens, hidden, dtype=qt, device="xpu"),
                    torch.empty(tokens, dtype=torch.float32, device="xpu"),
                    torch.empty_like(h), torch.empty_like(h))

        o = outs()
        fn = lambda: op(h, r, w, smooth, *o, EPS)

        def check():
            q, s, res, nrm = outs()
            op(h, r, w, smooth, q, s, res, nrm, EPS)
            ref_res = (h.float() + r.float()).to(dt)
            ref_norm = _rms(ref_res, w).to(dt)
            torch.testing.assert_close(res, ref_res, rtol=2 ** -7, atol=1e-3, msg=lambda m: f"after_res: {m}")
            torch.testing.assert_close(nrm, ref_norm, rtol=2 ** -6, atol=1e-2,
                                       msg=lambda m: f"after_norm: {m}")
            smoothed = ref_norm.float() * smooth
            kb.dequant_check(q, s, smoothed, smoothed.abs().amax(-1) / QUANT_MAX[qt],
                             "add_rms_norm_quant")

        return fn, check, _bytes(h, r, *o)

    return kb.Case(f"add_rms_norm_quant/{_n(dt)}-{_n(qt)}/T{tokens}_H{hidden}", build)


# --- layer_norm_quant --------------------------------------------------------
def _mxfp8_reference(x):
    """Group-32 MXFP8 of finite BF16 [M, K]: e4m3 payload and e8m0 exponent bytes."""
    m, k = x.shape
    groups = x.float().reshape(m, k // 32, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-10)
    unrounded = (amax / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    bits = unrounded.contiguous().view(torch.int32)
    exponent = (bits >> 23) + ((bits & 0x007FFFFF) != 0).to(torch.int32)
    inv_scale = ((254 - exponent) << 23).contiguous().view(torch.float32)
    scaled = (groups * inv_scale.unsqueeze(-1)).clamp(-448.0, 448.0)
    return scaled.to(torch.float16).to(torch.float8_e4m3fn).reshape(m, k), exponent


def layer_norm_quant(tokens, hidden, dt, a):
    def build():
        from deepklox import fused_add_layer_norm_quant as op

        torch.manual_seed(0)
        rand = lambda *s: torch.randn(s, device="xpu", dtype=dt)
        x, y, gate = rand(tokens, hidden), rand(tokens, hidden), rand(1, 1, hidden)
        w = (rand(hidden) * 0.2 + 1).contiguous()
        b = rand(hidden) * 0.1
        # x is the in-place residual: it accumulates y * gate across calls.
        fn = lambda: op(x, y, gate, w, b, EPS)

        def check():
            xc = x.clone()
            q, scale, residual = op(xc, y, gate, w, b, EPS)
            ref_res = x.clone()
            ref_res.add_(y * gate.squeeze())
            assert torch.equal(residual.view(torch.uint8), ref_res.view(torch.uint8)), \
                "residual differs from x + y * gate"
            ref_q, ref_exp = _mxfp8_reference(
                F.layer_norm(ref_res, (hidden,), w, b, EPS).to(torch.bfloat16))
            # Tolerate the one-exponent steps a different reduction order causes.
            diff = (scale.view(torch.uint8).int() - ref_exp.int()).abs()
            assert diff.max().item() <= 1, "scale exponent differs by more than 1"
            deq = lambda qq, e: (qq.float().reshape(tokens, hidden // 32, 32)
                                 * torch.exp2(e.float() - 127).unsqueeze(-1)).reshape(tokens, hidden)
            kb.cosine_check(deq(q, scale.view(torch.uint8).int()), deq(ref_q, ref_exp),
                            "layer_norm_quant")

        return fn, check, _bytes(x, y) * 1.5 + tokens * hidden

    return kb.Case(f"layer_norm_quant/{_n(dt)}/T{tokens}_H{hidden}", build, needs_xe3p=True)


# --- rope_quant --------------------------------------------------------------
def _norm_rope_reference(x, weight, cos, sin):
    tokens, heads, _ = x.shape
    flat = x.reshape(tokens, -1)
    normalized = (flat.float() * torch.rsqrt(flat.float().square().mean(-1, keepdim=True) + EPS)
                  ).to(torch.bfloat16)
    pairs = (normalized * weight).reshape(tokens, heads, HEAD_DIM // 2, 2).float()
    first, second = pairs.unbind(-1)
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.stack((first * c - second * s, first * s + second * c),
                       dim=-1).flatten(-2).to(torch.bfloat16)


def rope_quant(tokens, heads, precision, a):
    def build():
        from deepklox import fused_norm_rope_quant as op

        torch.manual_seed(0)
        qkv = torch.randn(tokens, 3, heads, HEAD_DIM, dtype=torch.bfloat16, device="xpu")
        width = heads * HEAD_DIM
        qw = torch.randn(width, dtype=torch.bfloat16, device="xpu") * 0.1 + 1
        kw = torch.randn(width, dtype=torch.bfloat16, device="xpu") * 0.1 + 1
        angles = torch.randn(tokens, HEAD_DIM // 2, device="xpu")
        cos_sin = torch.cat((angles.cos(), angles.sin()), dim=-1).float().contiguous()
        fn = lambda: op(qkv, qw, kw, cos_sin, EPS, None, precision)
        padded = -(-tokens // 64) * 64

        def check():
            outs = op(qkv, qw, kw, cos_sin, EPS, None, precision)
            assert len(outs) == 6, "expected [q, k, v, q_scale, k_scale, v_scale]"
            if precision == "bf16":
                q, k, v = qkv.unbind(1)
                cos, sin = cos_sin.chunk(2, dim=-1)
                kb.cosine_check(outs[0], _norm_rope_reference(q, qw, cos, sin), "q")
                kb.cosine_check(outs[1], _norm_rope_reference(k, kw, cos, sin), "k")
                kb.cosine_check(outs[2], v, "v")
            else:
                # Quantized layouts have no cheap oracle here (the test's MXFP4
                # decoder is ~300 lines): check the documented layout and scales.
                qk_bytes = HEAD_DIM if precision == "mxfp8" else HEAD_DIM // 2
                assert all(t.dtype == torch.uint8 for t in outs), "quantized outputs must be uint8"
                assert outs[0].shape == (heads, padded, qk_bytes), tuple(outs[0].shape)
                assert outs[3].shape == (heads, HEAD_DIM // 32, padded), tuple(outs[3].shape)
                assert outs[5].shape == (heads, padded // 32, HEAD_DIM), tuple(outs[5].shape)
                assert outs[3].amax().item() > 0, "all-zero Q scales"

        nbytes = _bytes(qkv) + tokens * 3 * heads * HEAD_DIM  # quantized output ~1 B/elem
        return fn, check, nbytes

    return kb.Case(f"rope_quant/{precision}/T{tokens}_Hd{heads}", build, needs_xe3p=True)


# --- head_rms_norm -----------------------------------------------------------
def head_rms_norm(tokens, q_heads, kv_heads, dt, a):
    total, normed = q_heads + 2 * kv_heads, q_heads + kv_heads

    def build():
        from deepklox import head_rms_norm_forward as op

        torch.manual_seed(0)
        x = torch.randn(tokens, total, HEAD_DIM, dtype=dt, device="xpu")
        gamma = (torch.rand(HEAD_DIM, device="xpu") + 0.5).to(dt)
        fn = lambda: op(x, gamma, 0, normed, EPS)  # in place: re-normalizes each call

        def check():
            xc = x.clone()
            op(xc, gamma, 0, normed, EPS)
            ref = x.clone()
            ref[:, :normed] = _rms(x[:, :normed], gamma).to(dt)
            torch.testing.assert_close(xc, ref, rtol=2 ** -6, atol=1e-2)

        return fn, check, 2 * tokens * normed * HEAD_DIM * x.element_size()

    return kb.Case(f"head_rms_norm/{_n(dt)}/T{tokens}_Q{q_heads}_KV{kv_heads}", build)


# --- head_rms_norm_quant -----------------------------------------------------
def head_rms_norm_quant(tokens, heads, head_dim, dt, qt, a):
    def build():
        from deepklox import head_rms_norm_dynamic_quant_forward as op

        torch.manual_seed(0)
        x = torch.randn(tokens, heads, head_dim, dtype=dt, device="xpu")
        w = torch.rand(head_dim, dtype=torch.float32, device="xpu") + 0.5
        smooth = torch.rand(heads * head_dim, dtype=torch.float32, device="xpu") + 0.5
        fn = lambda: op(x, w, smooth, EPS, qt)

        def check():
            q, s = op(x, w, smooth, EPS, qt)
            smoothed = (_rms(x, w) * smooth.view(heads, head_dim)).reshape(tokens, -1)
            kb.dequant_check(q, s, smoothed, smoothed.abs().amax(-1) / QUANT_MAX[qt],
                             "head_rms_norm_quant")

        return fn, check, _bytes(x) + tokens * heads * head_dim

    return kb.Case(f"head_rms_norm_quant/{_n(dt)}-{_n(qt)}/T{tokens}_N{heads}_D{head_dim}", build)


# --- qk_rms_norm -------------------------------------------------------------
def qk_rms_norm(tokens, q_heads, kv_heads, a):
    total = (q_heads + 2 * kv_heads) * HEAD_DIM

    def build():
        from deepklox import qk_rms_norm_forward as op

        torch.manual_seed(0)
        x = torch.randn(tokens, total, dtype=torch.bfloat16, device="xpu")
        qw = torch.rand(HEAD_DIM, dtype=torch.float32, device="xpu") + 0.5
        kw = torch.rand(HEAD_DIM, dtype=torch.float32, device="xpu") + 0.5
        call = lambda t: op(t, qw, kw, q_heads, kv_heads, HEAD_DIM, HEAD_DIM, EPS)
        fn = lambda: call(x)  # in place: re-normalizes each call

        def check():
            xc = x.clone()
            call(xc)
            ref = x.clone()
            qn, kn = q_heads * HEAD_DIM, kv_heads * HEAD_DIM
            ref[:, :qn] = _rms(x[:, :qn].reshape(tokens, q_heads, HEAD_DIM), qw
                               ).reshape(tokens, qn).to(torch.bfloat16)
            ref[:, qn:qn + kn] = _rms(x[:, qn:qn + kn].reshape(tokens, kv_heads, HEAD_DIM), kw
                                      ).reshape(tokens, kn).to(torch.bfloat16)
            torch.testing.assert_close(xc, ref, rtol=2 ** -6, atol=1e-2)

        return fn, check, 2 * tokens * (q_heads + kv_heads) * HEAD_DIM * 2

    return kb.Case(f"qk_rms_norm/bf16/T{tokens}_Q{q_heads}_KV{kv_heads}", build)


# --- grouped_rmsnorm ---------------------------------------------------------
def grouped_rmsnorm(tokens, dim, groups, shared, a):
    def build():
        from deepklox import grouped_gemma_rmsnorm as op

        torch.manual_seed(0)
        x = torch.randn(tokens, groups * dim, dtype=torch.bfloat16, device="xpu")
        w = torch.randn(dim if shared else groups * dim, dtype=torch.bfloat16, device="xpu")
        fn = lambda: op(x, w, EPS, groups)

        def check():
            g = x.float().unflatten(-1, (groups, dim))
            n = g * torch.rsqrt(g.square().mean(-1, keepdim=True) + EPS)
            wf = w.repeat(groups) if shared else w
            ref = (n.flatten(-2) * (1.0 + wf.float())).to(torch.bfloat16)
            torch.testing.assert_close(op(x, w, EPS, groups), ref)

        return fn, check, 2 * _bytes(x)

    return kb.Case(f"grouped_rmsnorm/bf16/T{tokens}_G{groups}_D{dim}_{'shared' if shared else 'full'}w",
                   build)


# --- dsv4_qrope_kv_insert ----------------------------------------------------
def dsv4_qrope_kv_insert(tokens, heads, a):
    """DeepSeek-V4.1 decode: Q RoPE copy + KV RoPE + MXFP8 insert into the
    32-token SWA cache (512 data + 16 scale bytes per token)."""
    head_dim, block, max_pos = 512, 32, 1 << 20

    def build():
        from deepklox import fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert as op

        torch.manual_seed(0)
        q = torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16, device="xpu")
        kv = torch.randn(tokens, head_dim, dtype=torch.bfloat16, device="xpu")
        cos_sin = torch.randn(max_pos, 64, device="xpu")
        pos = torch.randint(0, max_pos, (tokens,), device="xpu")
        nblk = max(64, -(-tokens // block) * 4)
        slots = torch.randperm(nblk * block, device="xpu")[:tokens]
        cache = torch.zeros(nblk, block * (head_dim + 16), dtype=torch.uint8, device="xpu")
        fn = lambda: op(q, kv, cache, slots, pos, cos_sin, heads, EPS, block,
                        False, True, True, False)

        def check():
            q_out = fn()
            torch.testing.assert_close(q_out[..., :448], q[..., :448], rtol=0, atol=0)
            blk, off = divmod(int(slots[0]), block)
            rec = off * (head_dim + 16)
            scales = cache[blk, rec + head_dim:rec + head_dim + 16]
            assert bool((scales > 0).all()), "missing MXFP8 scales"

        nbytes = 2 * _bytes(q) + _bytes(kv) + tokens * (head_dim + 16 + 8 + 8 + 256)
        return fn, check, nbytes

    return kb.Case(f"dsv4_qrope_kv_insert/mxfp8/T{tokens}_H{heads}", build, needs_xe3p=True)


# --- CLI ---------------------------------------------------------------------
OPS = ["add_rms_norm_quant", "layer_norm_quant", "rope_quant", "head_rms_norm",
       "head_rms_norm_quant", "qk_rms_norm", "grouped_rmsnorm", "dsv4_qrope_kv_insert"]
# Per-op default tokens when --tokens is absent (the served smoke set).
DEFAULT_TOKENS = {"add_rms_norm_quant": [1, 128, 4096], "layer_norm_quant": [1, 7176],
                  "rope_quant": [7176], "head_rms_norm": [1, 128, 4096],
                  "head_rms_norm_quant": [1, 128, 4096], "qk_rms_norm": [1, 128, 4096],
                  "grouped_rmsnorm": [1, 64, 1024], "dsv4_qrope_kv_insert": [8, 64, 2048]}
# Per-op default hidden (norm width / per-group width) when --hidden is absent.
DEFAULT_HIDDEN = {"add_rms_norm_quant": [7168], "layer_norm_quant": [5120],
                  "grouped_rmsnorm": [4096]}


def build_cases(a):
    cases = []
    ops = OPS if a.op == "all" else [a.op]
    dt, qt = DTYPES[a.dtype], DTYPES[a.out_dtype]
    for op in ops:
        for t in a.tokens or DEFAULT_TOKENS[op]:
            if op == "add_rms_norm_quant":
                cases += [add_rms_norm_quant(t, h, dt, qt, a) for h in a.hidden or DEFAULT_HIDDEN[op]]
            elif op == "layer_norm_quant":
                cases += [layer_norm_quant(t, h, dt, a) for h in a.hidden or DEFAULT_HIDDEN[op]]
            elif op == "rope_quant":
                cases += [rope_quant(t, h, p, a) for h in a.heads or [40]
                          for p in a.precision.split(",")]
            elif op == "head_rms_norm":
                cases.append(head_rms_norm(t, a.q_heads, a.kv_heads, dt, a))
            elif op == "head_rms_norm_quant":
                cases.append(head_rms_norm_quant(t, a.head_num, a.head_dim, dt, qt, a))
            elif op == "qk_rms_norm":
                cases.append(qk_rms_norm(t, a.q_heads, a.kv_heads, a))
            elif op == "dsv4_qrope_kv_insert":
                cases += [dsv4_qrope_kv_insert(t, h, a) for h in a.heads or [16]]
            else:
                cases += [grouped_rmsnorm(t, h, a.groups, a.shared_weight, a)
                          for h in a.hidden or DEFAULT_HIDDEN[op]]
    return cases


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--op", choices=OPS + ["all"], default="all")
    p.add_argument("--tokens", type=kb.int_list, help="comma list; default is per-op served set")
    p.add_argument("--hidden", type=kb.int_list,
                   help="norm width (add_rms_norm_quant, layer_norm_quant) or per-group width (grouped_rmsnorm)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--out-dtype", choices=["fp8", "int8"], default="fp8")
    p.add_argument("--heads", type=kb.int_list, help="rope_quant heads (Wan: 40); dsv4_qrope_kv_insert Q heads (16)")
    p.add_argument("--precision", default="mxfp4", help="rope_quant: comma list of bf16,mxfp4,fp8_mixed")
    p.add_argument("--q-heads", type=int, default=64, help="head_rms_norm / qk_rms_norm")
    p.add_argument("--kv-heads", type=int, default=4, help="head_rms_norm / qk_rms_norm")
    p.add_argument("--head-num", type=int, default=128, help="head_rms_norm_quant")
    p.add_argument("--head-dim", type=int, default=96, help="head_rms_norm_quant (8 or 96)")
    p.add_argument("--groups", type=int, default=4, help="grouped_rmsnorm groups (HC count)")
    p.add_argument("--shared-weight", action="store_true", help="grouped_rmsnorm: [dim] weight")
    kb.add_args(p)
    a = p.parse_args()
    kb.run_all(build_cases(a), a)  # CHECK_FAIL is a recorded status, not a crash


if __name__ == "__main__":
    sys.exit(main())
