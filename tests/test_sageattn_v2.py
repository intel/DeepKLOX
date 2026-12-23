# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""SageAttention V2 (MXFP8 / FP8) accuracy tests.

Checks the V2 kernels against a float32 manual attention reference (causal /
non-causal, HND / NHD, GQA, fp16 / bf16, head_dim 64 / 128 / 256).

Usage:
    python -m pytest tests/test_sageattn_v2.py -v
    python tests/test_sageattn_v2.py -v          # same, runs pytest in-process
    DEEPKLOX_KERNEL_TEST_SCOPE=ci python -m pytest tests/test_sageattn_v2.py -v
        # simulation CI: tiny 16/32-length shapes, bf16 only
"""

import math

import pytest
import torch

import deepklox.sageattn_interface as sai
from deepklox import sageattn

try:
    from .utils import get_scope_params
except ImportError:
    from utils import get_scope_params


def ref_attention_hnd(q, k, v, causal, scale):
    """Manual float32 attention on HND [B,H,S,D] tensors."""
    qf, kf, vf = q.float(), k.float(), v.float()
    n_rep = qf.shape[1] // kf.shape[1]
    if n_rep > 1:
        kf = kf.repeat_interleave(n_rep, dim=1)
        vf = vf.repeat_interleave(n_rep, dim=1)
    s = torch.matmul(qf, kf.transpose(-1, -2)) * scale
    Sq, Skv = s.shape[-2], s.shape[-1]
    if causal:
        if Sq <= Skv:
            mask = torch.tril(
                torch.ones(Sq, Skv, dtype=torch.bool, device=s.device),
                diagonal=Skv - Sq,
            )
        else:
            mask = torch.zeros(Sq, Skv, dtype=torch.bool, device=s.device)
            for i in range(Sq - Skv, Sq):
                mask[i, : i - (Sq - Skv) + 1] = True
        s = s.masked_fill(~mask, float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.matmul(p, vf)


def report(out_sage, out_ref, label):
    a = out_sage.flatten().float()
    b = out_ref.flatten().float()
    cos = torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()
    mae = (a - b).abs().max().item()
    rel = ((a - b).abs() / (b.abs() + 1e-6)).max().item()
    ok = cos > 0.98
    print(f"    {label:<46} cos={cos: .6f}  max_abs={mae:.4f}  max_rel={rel:.4f}  {'OK' if ok else 'FAIL'}")
    return cos, ok


def _mk_tensors(batch, Hq, Hkv, Sq, Skv, D, layout, dtype):
    if layout == "HND":
        q = torch.randn(batch, Hq, Sq, D, dtype=dtype, device="xpu")
        k = torch.randn(batch, Hkv, Skv, D, dtype=dtype, device="xpu")
        v = torch.randn(batch, Hkv, Skv, D, dtype=dtype, device="xpu")
    else:
        q = torch.randn(batch, Sq, Hq, D, dtype=dtype, device="xpu")
        k = torch.randn(batch, Skv, Hkv, D, dtype=dtype, device="xpu")
        v = torch.randn(batch, Skv, Hkv, D, dtype=dtype, device="xpu")
    return q, k, v


def _to_hnd(q, k, v, layout):
    if layout == "HND":
        return q, k, v
    return (
        q.permute(0, 2, 1, 3).contiguous(),
        k.permute(0, 2, 1, 3).contiguous(),
        v.permute(0, 2, 1, 3).contiguous(),
    )


def _reference(q, k, v, layout, causal, head_dim):
    qh, kh, vh = _to_hnd(q, k, v, layout)
    ref = ref_attention_hnd(qh, kh, vh, causal, 1.0 / (head_dim ** 0.5))
    if layout == "NHD":
        ref = ref.permute(0, 2, 1, 3).contiguous()
    return ref


def _skip_unless_xpu():
    if not torch.xpu.is_available():
        pytest.skip("XPU not available")


# The V2 instantiation generator emits a stub per config it did not compile,
# and the stub raises this sentence when that config is actually called.
_NOT_COMPILED_MARKER = "was not compiled"


def _sageattn_or_skip(*args, **kwargs):
    """Call ``sageattn``, skipping when this build stubbed the config out.

    A build narrowed with ``DEEPKLOX_SAGEATTN_(V2_)HEAD_DIMS`` / ``..._DTYPES``
    / ``..._V2_BACKENDS`` only contains the selected V2 kernels; every other
    combination is a generated stub that raises "... was not compiled ...".
    The build scope is therefore only observable by trying, so skip on exactly
    that error and let every other failure through: the suite stays valid for
    any build scope (PR CI builds, developer narrow builds, ...), only the
    coverage narrows.
    """
    try:
        return sageattn(*args, **kwargs)
    except RuntimeError as err:
        if _NOT_COMPILED_MARKER not in str(err):
            raise
        pytest.skip(
            "not compiled into this build (set DEEPKLOX_SAGEATTN_HEAD_DIMS / "
            "DEEPKLOX_SAGEATTN_V2_HEAD_DIMS, DEEPKLOX_SAGEATTN_DTYPES and "
            f"DEEPKLOX_SAGEATTN_V2_BACKENDS to include it): {err}"
        )


FULL_SCOPE_PARAMS = {
    "default": {
        "configs": [
            (2, 8, 8, 128, 128, 64, "HND", False),
            (2, 8, 8, 128, 128, 128, "HND", True),
            (2, 8, 4, 256, 256, 128, "HND", False),
            (2, 8, 2, 256, 256, 64, "HND", True),
            (1, 8, 8, 256, 512, 128, "HND", True),
            (2, 8, 8, 128, 128, 64, "NHD", False),
            (1, 4, 4, 256, 256, 256, "HND", False),
            (1, 4, 2, 512, 512, 256, "HND", True),
        ],
        "dtypes": [torch.float16, torch.bfloat16],
    }
}

# CI: functionality only. Sequence lengths stay at 16/32 so every
# case is a handful of tiles, while the coverage axes are still exercised:
# head_dim 64/128/256, HND/NHD and MHA/GQA. bf16 is the only dtype and every
# case is non-causal (both the fp16 paths and the causal masking are covered by
# the full scope), so CI pays only for the cheapest invocation per config. The
# single head_dim=256 case keeps the CI build honest about the D256
# instantiations (ci/ci_env.sh sets DEEPKLOX_SAGEATTN_V2_HEAD_DIMS=64,128,256).
CI_SCOPE_PARAMS = {
    "default": {
        "configs": [
            (1, 2, 2, 16, 16, 64, "HND", False),
            (1, 2, 2, 16, 32, 64, "HND", False),
            (1, 2, 1, 32, 32, 128, "HND", False),
            (1, 2, 2, 32, 32, 128, "NHD", False),
            (1, 2, 2, 32, 32, 256, "HND", False),
        ],
        "dtypes": [torch.bfloat16],
    }
}

ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

CONFIGS = ACTIVE_SCOPE_PARAMS["configs"]
DTYPES = ACTIVE_SCOPE_PARAMS["dtypes"]
FP8_CONFIGS = CONFIGS[:4] + [cfg for cfg in CONFIGS[4:] if cfg[5] == 256]


def _config_id(cfg):
    B, Hq, Hkv, Sq, Skv, D, layout, causal = cfg
    return (f"B{B}-Hq{Hq}-Hkv{Hkv}-Sq{Sq}-Skv{Skv}-D{D}-{layout}-"
            f"{'causal' if causal else 'full'}")


def _dtype_id(dtype):
    return str(dtype).replace("torch.", "")


class TestSageAttnV2Correctness:

    @pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
    @pytest.mark.parametrize("cfg", CONFIGS, ids=_config_id)
    def test_v2_mxfp8_vs_reference(self, cfg, dtype):
        _skip_unless_xpu()
        B, Hq, Hkv, Sq, Skv, D, layout, causal = cfg
        q, k, v = _mk_tensors(B, Hq, Hkv, Sq, Skv, D, layout, dtype)
        out = _sageattn_or_skip(q, k, v, tensor_layout=layout,
                                is_causal=causal, precision="mxfp8")
        ref = _reference(q, k, v, layout, causal, D)
        cos, ok = report(out, ref, f"mxfp8 {dtype} {cfg}")
        assert ok, f"cos={cos:.6f} for mxfp8 {cfg} {dtype}"

    @pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
    @pytest.mark.parametrize("cfg", FP8_CONFIGS, ids=_config_id)
    def test_v2_fp8_vs_reference(self, cfg, dtype):
        _skip_unless_xpu()
        B, Hq, Hkv, Sq, Skv, D, layout, causal = cfg
        q, k, v = _mk_tensors(B, Hq, Hkv, Sq, Skv, D, layout, dtype)
        out = _sageattn_or_skip(q, k, v, tensor_layout=layout,
                                is_causal=causal, precision="fp8")
        ref = _reference(q, k, v, layout, causal, D)
        cos, ok = report(out, ref, f"fp8   {dtype} {cfg}")
        assert ok, f"cos={cos:.6f} for fp8 {cfg} {dtype}"

    @pytest.mark.parametrize("bf16_scores", [False, True], ids=["fp32", "bf16"])
    def test_v2_mxfp8_bf16_scores_opt_in(self, bf16_scores):
        """The BF16-score kernel is opt-in; both variants must run finite."""
        _skip_unless_xpu()
        q, k, v = _mk_tensors(1, 2, 2, 128, 128, 128, "HND",
                              torch.bfloat16)
        out = _sageattn_or_skip(q, k, v, tensor_layout="HND", precision="mxfp8",
                                bf16_scores=bf16_scores)
        assert torch.isfinite(out).all()

    def test_v2_bf16_scores_rejects_fp8(self):
        _skip_unless_xpu()
        q, k, v = _mk_tensors(1, 2, 2, 128, 128, 128, "HND",
                              torch.bfloat16)
        with pytest.raises(ValueError, match="only supported"):
            sageattn(q, k, v, tensor_layout="HND", precision="fp8",
                     bf16_scores=True)

    def test_v2_mxfp8_large_logits_default_fp32_scores(self):
        """The default FP32-score path must stay finite on large logits."""
        _skip_unless_xpu()
        S = 512
        q = torch.zeros((1, S, 1, 128), dtype=torch.bfloat16, device="xpu")
        k = torch.zeros_like(q)
        v = torch.randn_like(q)
        q[..., 0] = 120.0
        k[0, 0, 0, 0] = 180.0
        out = _sageattn_or_skip(q, k, v, tensor_layout="NHD",
                                precision="mxfp8")
        assert torch.isfinite(out).all()


class TestSageAttnV2ScalePadding:
    """Partial Q/K scale tiles must not read beyond their physical storage."""

    @pytest.mark.parametrize("layout", ["HND", "NHD"])
    @pytest.mark.parametrize("rotation", ["none", "auto"])
    @pytest.mark.parametrize("smooth_v", [False, True])
    @pytest.mark.parametrize("unequal_lengths", [False, True])
    @pytest.mark.parametrize(
        "batch,heads,kv_heads,sequence,dim",
        [
            pytest.param(1, 1, 1, 17, 128, id="B1-H1-S17-D128"),
            pytest.param(1, 4, 4, 17, 128, id="B1-H4-S17-D128"),
            pytest.param(1, 1, 1, 33, 128, id="B1-H1-S33-D128"),
            pytest.param(1, 4, 4, 33, 128, id="B1-H4-S33-D128"),
            pytest.param(1, 1, 1, 513, 128, id="B1-H1-S513-D128"),
            pytest.param(1, 4, 4, 513, 128, id="B1-H4-S513-D128"),
            pytest.param(1, 8, 8, 17, 128, id="B1-H8-S17-D128"),
            pytest.param(1, 8, 8, 33, 128, id="B1-H8-S33-D128"),
            pytest.param(2, 8, 8, 513, 128, id="B2-H8-S513-D128"),
            pytest.param(1, 4, 4, 20, 128, id="B1-H4-S20-D128"),
            pytest.param(2, 4, 4, 17, 128, id="B2-H4-S17-D128"),
            pytest.param(1, 4, 2, 17, 128, id="B1-Hq4-Hkv2-S17-D128"),
            pytest.param(1, 4, 4, 17, 64, id="B1-H4-S17-D64"),
            pytest.param(1, 4, 4, 33, 64, id="B1-H4-S33-D64"),
            pytest.param(1, 4, 4, 513, 64, id="B1-H4-S513-D64"),
            pytest.param(1, 4, 4, 17, 256, id="B1-H4-S17-D256"),
            pytest.param(1, 4, 4, 33, 256, id="B1-H4-S33-D256"),
            pytest.param(1, 4, 4, 513, 256, id="B1-H4-S513-D256"),
        ],
    )
    def test_mxfp8_partial_qk_scale_tiles(
        self,
        batch,
        heads,
        kv_heads,
        sequence,
        dim,
        layout,
        rotation,
        smooth_v,
        unequal_lengths,
    ):
        _skip_unless_xpu()
        if not sai._HAS_V2 or not sai._is_cri():
            pytest.skip("MXFP8 scale padding requires SageAttention V2 on CRI")
        torch.manual_seed(2032)
        kv_sequence = (33 if sequence == 17 else 17) if unequal_lengths else sequence
        q, k, v = _mk_tensors(
            batch, heads, kv_heads, sequence, kv_sequence, dim, layout, torch.bfloat16
        )
        reference = _reference(q.cpu(), k.cpu(), v.cpu(), layout, False, dim)
        out = _sageattn_or_skip(
            q,
            k,
            v,
            tensor_layout=layout,
            precision="mxfp8",
            qk_rotation=rotation,
            rotation_seed=42,
            smooth_v=smooth_v,
        )
        assert out.shape == q.shape and out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        for _ in range(2):
            repeated = _sageattn_or_skip(
                q,
                k,
                v,
                tensor_layout=layout,
                precision="mxfp8",
                qk_rotation=rotation,
                rotation_seed=42,
                smooth_v=smooth_v,
            )
            assert torch.isfinite(repeated).all()
            assert torch.equal(out, repeated)
        output = out.cpu().float()
        if layout == "NHD":
            output = output.transpose(1, 2)
            reference = reference.transpose(1, 2)
        output, reference = output.flatten(2), reference.flatten(2)
        relative_l2 = (output - reference).norm(dim=-1) / reference.norm(
            dim=-1
        ).clamp_min(1e-8)
        cosine = torch.nn.functional.cosine_similarity(output, reference, dim=-1)
        assert relative_l2.max().item() < 0.15
        assert cosine.min().item() > 0.98


class TestSageAttnV2NativeNHD:
    """NHD must be consumed in place: same bits as HND, no layout copies."""

    @pytest.mark.parametrize("precision", ["mxfp8", "fp8"])
    @pytest.mark.parametrize("dtype", DTYPES, ids=_dtype_id)
    def test_nhd_bit_exact_with_hnd(self, dtype, precision):
        _skip_unless_xpu()
        B, Hq, Hkv, Sq, Skv, D = 1, 4, 2, 192, 256, 128
        g = torch.Generator(device="cpu").manual_seed(7)
        qh = torch.randn(B, Hq, Sq, D, generator=g).to(dtype).xpu()
        kh = torch.randn(B, Hkv, Skv, D, generator=g).to(dtype).xpu()
        vh = torch.randn(B, Hkv, Skv, D, generator=g).to(dtype).xpu()

        out_h = _sageattn_or_skip(qh, kh, vh, tensor_layout="HND",
                                  precision=precision)
        out_n = _sageattn_or_skip(
            qh.permute(0, 2, 1, 3).contiguous(),
            kh.permute(0, 2, 1, 3).contiguous(),
            vh.permute(0, 2, 1, 3).contiguous(),
            tensor_layout="NHD",
            precision=precision,
        )
        assert out_n.shape == (B, Sq, Hq, D)
        assert out_n.is_contiguous()
        ref = out_h.permute(0, 2, 1, 3).contiguous()
        assert torch.equal(out_n, ref), "native NHD diverges from the HND path"

    @pytest.mark.parametrize("precision", ["mxfp8", "fp8"])
    def test_nhd_returns_lse(self, precision):
        _skip_unless_xpu()
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")
        B, Hq, Hkv, Sq, Skv, D = 1, 4, 4, 192, 192, 128
        q = torch.randn(B, Sq, Hq, D, dtype=torch.bfloat16, device="xpu")
        k = torch.randn(B, Skv, Hkv, D, dtype=torch.bfloat16, device="xpu")
        v = torch.randn(B, Skv, Hkv, D, dtype=torch.bfloat16, device="xpu")
        out, lse = _sageattn_or_skip(q, k, v, tensor_layout="NHD",
                                     precision=precision, return_lse=True)
        assert out.shape == (B, Sq, Hq, D)
        assert lse.shape == (B, Hq, Sq)

    @pytest.mark.parametrize("precision", ["mxfp8", "fp8"])
    def test_lse_is_per_row_and_matches_reference(self, precision):
        # The epilogue used to write every row of a subgroup's
        # 16-row Q range from one fragment element, so all rows of a group
        # held the race winner's LSE. Check per-row values against the fp32
        # log2-domain reference.
        _skip_unless_xpu()
        if not torch.xpu.is_available():
            pytest.skip("XPU not available")
        B, Hq, Hkv, Sq, Skv, D = 1, 4, 4, 192, 192, 128
        g = torch.Generator(device="cpu").manual_seed(11)
        q = torch.randn(B, Hq, Sq, D, generator=g).to(torch.bfloat16).xpu()
        k = torch.randn(B, Hkv, Skv, D, generator=g).to(torch.bfloat16).xpu()
        v = torch.randn(B, Hkv, Skv, D, generator=g).to(torch.bfloat16).xpu()
        _out, lse = _sageattn_or_skip(q, k, v, tensor_layout="HND",
                                      precision=precision, return_lse=True)
        torch.xpu.synchronize()
        assert lse.shape == (B, Hq, Sq)
        l = lse.float().cpu()
        # With random data, adjacent rows sharing an exactly-equal fp32 LSE
        # is effectively impossible; the group duplication made ~15/16 equal.
        eq_frac = (l[:, :, 1:] == l[:, :, :-1]).float().mean().item()
        assert eq_frac < 0.5, (
            f"LSE rows collapsed into per-group duplicates (eq_frac={eq_frac:.2f})"
        )
        scale = 1.0 / math.sqrt(D)
        kf = k.float().cpu()
        n_rep = Hq // Hkv
        if n_rep > 1:
            kf = kf.repeat_interleave(n_rep, dim=1)
        scores = torch.matmul(q.float().cpu(), kf.transpose(-1, -2)) * scale
        ref = torch.logsumexp(scores, dim=-1) / math.log(2)
        max_err = (l - ref).abs().max().item()
        assert max_err < 1.0, f"LSE far from fp32 reference (max_err={max_err:.3f})"


class TestSageAttnV2DefaultDevice:

    def test_mxfp8_with_xpu_default_device(self):
        _skip_unless_xpu()
        previous = torch.get_default_device()
        sai._ROT_SIGNS.clear()
        sai._ROT_MASKS.clear()
        try:
            torch.set_default_device("xpu")
            B, Hq, Hkv, Sq, Skv, D = 1, 4, 4, 128, 128, 128
            q = torch.randn(B, Sq, Hq, D, dtype=torch.bfloat16)
            k = torch.randn(B, Skv, Hkv, D, dtype=torch.bfloat16)
            v = torch.randn(B, Skv, Hkv, D, dtype=torch.bfloat16)
            out = sageattn(
                q, k, v, tensor_layout="NHD", precision="mxfp8",
                smooth_k=None, smooth_v=True,
            )
            assert out.shape == (B, Sq, Hq, D)
            assert torch.isfinite(out).all()
        finally:
            torch.set_default_device(previous)
            sai._ROT_SIGNS.clear()
            sai._ROT_MASKS.clear()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--capture=no"])
