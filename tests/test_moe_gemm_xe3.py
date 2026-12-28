# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Xe3.5 (CRI) only MoE grouped GEMM tests.

The moe_gemm op (fp8-tensor, mxfp8, fp8-block, mxfp4, W4A8 and INT4 x INT8 paths) only exists on
the Xe3.5/CRI grouped-GEMM application layer. The whole module is skipped off Xe3.

Every test prepacks B with deepklox.prepack_moe_weights_xe3: the kernel reads
the packed DPAS register image, the plain [E, N, K] tensor feeds the
reference. TestMoeGemmPrepackedB is the canary for a host/kernel layout mismatch.
"""

import pytest
import torch
from deepklox import _C
from deepklox.moe_gemm_interface import moe_gemm
from deepklox.moe_probe import MemoryConfig, MidTiling, _moe_gemm_probe
from deepklox.moe_weights import prepack_moe_weights_xe3

from .mha_test_utils import is_xe3
from .utils import get_scope_params

pytestmark = pytest.mark.skipif(
    not is_xe3(),
    reason="fp8-tensor / mxfp8 / mxfp4 / W4A8 / INT4 x INT8 MoE GEMM is Xe3-only.",
)


def _validate_output(out, ref, name):
    """|out - ref| <= eps * (|ref| + the row's largest |ref|), eps of out's dtype (2^-7 for
    bf16; eps * |x| is one to two ulps at x). The first term covers rounding to out's dtype,
    the second the fp32 sum's error, which scales with the row's magnitude, not the element's."""
    assert out.shape == ref.shape, f"{name}: shape mismatch {out.shape} vs {ref.shape}"
    assert out.dtype == ref.dtype, f"{name}: dtype mismatch {out.dtype} vs {ref.dtype}"
    out_f, ref_f = out.float(), ref.float().to(out.device)
    eps = torch.finfo(out.dtype).eps
    tol = eps * (ref_f.abs() + ref_f.abs().amax(dim=-1, keepdim=True))
    excess = ((out_f - ref_f).abs() - tol).flatten()
    i = int(excess.argmax())
    assert excess[i] <= 0, (
        f"{name}: |out - ref| > {tol.flatten()[i].item():.4g} at flat index {i}: "
        f"out={out_f.flatten()[i].item():.6g} ref={ref_f.flatten()[i].item():.6g}"
    )


def _ref_gemm_loop(a, b, offsets, scales=None, bias=None):
    num_experts = offsets.size(0) - 1
    d = a.float()
    out_list = []
    for e in range(num_experts):
        start = offsets[e].item()
        end = offsets[e + 1].item()
        if start == end:
            continue
        chunk = d[start:end] @ b[e].float().T
        if scales is not None and scales.dim() == 1:
            chunk *= scales[e].float()
        if bias is not None:
            chunk += bias[e].float()
        out_list.append(chunk)
    return torch.cat(out_list, dim=0).to(a.dtype)


# Each case is (per-expert token counts, N, K). The counts drive the paths the
# xe3 host selector (moe_kernel_flavor_select.hpp's select_flavor) and the greedy kernel pick:
#   * uniform vs dynamic M: the counts stay on the device, so M is dynamic unless
#     the caller passes uniform_m. Every uniform case therefore runs twice: once
#     without the hint (dynamic-M greedy) and once with it ("_hint": the
#     single-kind uniform-M greedy kernel, as the benchmark).
#   * per-expert bucket: tiny (M < 128), mid (M up to the host's mid_max_m;
#     see moe_kernel_flavor_select.hpp mid_max_m), normal.
#   * N in {1536, 3072} -> the *_mid384 tile TU, else the *_n512 TU.
#   * mxfp4 with K > 1536 -> the mxfp4_bigk_* TUs.
#   * mxfp4 (E=24, M=683, N=2560, K=3584): a large uniform shape; heavy, so
#     full scope only.
#   * fp8_block, W4A8 and INT4 x INT8 have no mid384 tile, so N in {1536, 3072}
#     falls back to their 256-wide mid tile.
#   * K tails (K not whole DPAS atom groups): the down-projection K of
#     sycl-tla's k_tail_stress.in (80, 160, 288; K % 16 == 0), with tiny, mid
#     and normal experts, odd counts (unaligned per-expert A bases) and an
#     empty expert.
def _uniform_cases(num_experts_list, nk_list, tokens=64):
    return [([tokens] * e, n, k) for e in num_experts_list for (n, k) in nk_list]


_DYNAMIC_TINY = ([17, 64, 5], 256, 256)
_K_TAILS = [
    ([0, 1, 33, 200, 520], 2560, 80),
    ([3, 129, 683], 2560, 160),
    ([256] * 4, 512, 288),
]
_MID384_N1536 = ([64, 192], 1536, 256)
# Scale-A rows are padded per expert to 4 (kScaleAlignA), each expert's block 64-byte
# aligned: counts of every residue mod 4 and empty experts, and many padded experts.
_SCALE_ROW_STRESS = [
    ([1, 2, 3, 5, 0, 7, 63, 65, 64, 4, 129], 256, 2880),
    ([3] * 128, 128, 320),
]
# Decode (at most 128 rows, moe_kernel_flavor_select.hpp): the half-width tile over a long K,
# the plan-free packed and direct grids (N 320 / 640: the narrow-tile rules), the planned
# full-width grid, the 128-row tile (an expert over 64 rows).
_DECODE = [
    ([3, 0, 8, 1], 512, 4096),
    ([1] * 16, 256, 4096),
    ([2] * 64, 640, 1024),
    ([2] * 64, 320, 512),
    ([64, 64], 4096, 2048),
    ([100, 28], 512, 4096),
    # Plan-free over 128 rows on a long K.
    ([3, 5] * 32, 512, 4096),
]
_MID384_N3072 = ([64], 3072, 256)
# The decode plan (moe_kernel_flavor_select.hpp want_decode_plan) needs >= 32 experts:
#   * decode (at most 128 rows in all): the plan with the grid stride;
#   * small-N prefill (N <= 1024, K <= 4096, ~74 tiles, K > 1536; empty, tiny, mid
#     and normal experts): the scaled kernels steal with the plan, bf16 without it.
_DECODE_PLAN_CASES = [
    ([1 + e % 4 for e in range(32)], 512, 2048),
    ([0, 1, 129, 512] * 8, 512, 2048),
]

# Rows that reach a kernel path (flavor, kind and switches) no other row of the
# list reaches, on SKU4 or SKU1 in either memory configuration: full scope only.
_PATH_ROWS = {
    "test_bf16": [
        ([320], 320, 8192),
        ([32] * 8, 1536, 2048),
        ([160] * 8, 384, 2048),
        ([160] * 16, 256, 2304),
        ([320] * 4, 1536, 4096),
        ([383] * 161, 384, 128),
        ([384] * 32, 2048, 128),
    ],
    "test_fp8_tensor_e4m3": [
        ([767], 256, 704),
        ([769], 320, 2560),
        ([320], 320, 8192),
        ([32] * 8, 1536, 2048),
        ([160] * 4, 384, 4096),
        ([160] * 16, 256, 2304),
        ([320], 640, 8192),
        ([320] * 4, 1536, 4096),
        ([320] * 8, 384, 2048),
    ],
    "test_mxfp8_e4m3": [
        ([160] * 8, 384, 2048),
        ([32] * 8, 1536, 2048),
        ([320], 320, 8192),
        ([160] * 16, 256, 2304),
        ([160], 1280, 8192),
        ([320] * 4, 1536, 4096),
        ([160] * 32, 2048, 768),
    ],
    "test_mxfp4_e2m1": [
        ([1] * 8, 1536, 2048),
        ([16] * 32, 512, 2048),
        ([160], 320, 8192),
        ([64], 320, 8192),
        ([16] * 16, 1536, 2048),
        ([16] * 16, 768, 2048),
        ([16] * 32, 384, 2048),
        ([16] * 16, 1024, 2304),
        ([127] * 63, 256, 512),
        ([64] * 4, 1536, 4096),
        ([96] * 8, 1536, 2048),
        ([96] * 16, 768, 2048),
        ([1024], 320, 8192),
        ([640], 5120, 8192),
        ([384], 8192, 1280),
        ([160], 5120, 8192),
        ([1024] * 16, 256, 2304),
        ([1024], 8192, 2560),
        ([4096] * 8, 384, 2048),
        ([1024], 5120, 8192),
        ([4096] * 8, 768, 2048),
    ],
    "test_fp8_block_e4m3": [
        ([640], 8192, 160),
        ([64] * 4, 4096, 192),
        ([160], 320, 8192),
    ],
    "test_w4a8": [
        ([384], 8192, 160),
    ],
}

FULL_SCOPE_PARAMS = {
    "test_bf16": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            ([768] * 19, 8192, 1056),  # SKU1: work stealing above the small-K range
            ([769] * 19, 8192, 1056),  # SKU1: one row an expert over its cap
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 256),  # tiny + mid + normal (bf16 mid: K-gate 0)
            ([256, 256], 256, 256),  # uniform mid
            _MID384_N1536,
            ([64, 192, 800], 1536, 1536),  # mid384 + (N,K) mid-window override
            _MID384_N3072,
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _DECODE
        + _PATH_ROWS["test_bf16"],
    },
    "test_fp8_tensor_e4m3": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 2048),  # tiny + mid + normal (lowp mid K-gate 2048)
            _MID384_N1536,
            _MID384_N3072,
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE
        + _PATH_ROWS["test_fp8_tensor_e4m3"],
    },
    "test_mxfp8_e4m3": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 2048),  # tiny + mid + normal (lowp mid K-gate 2048)
            _MID384_N1536,
            _MID384_N3072,
            ([200, 300], 1024, 512),      # dynamic M, whole small-K blocks, > BLK_M rows per expert: family
            ([100, 60], 1024, 32),        # dynamic M, K <= BLK_K / 4: family
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE
        + [
            # The chunked short-K grid: an expert over three 32-row chunks, 128 experts,
            # and 16 rows at K 768.
            ([100, 0, 20, 8], 512, 256),
            ([1, 0] * 64, 768, 192),
            ([2, 1] * 5, 512, 768),
        ]
        + _PATH_ROWS["test_mxfp8_e4m3"],
    },
    "test_mxfp4_e2m1": {
        "counts,N,K": _uniform_cases([1, 2], [(128, 256), (256, 512)])
        + [
            ([3969] * 4, 8192, 1056),  # SKU1: work stealing above the small-K range
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 1280),  # tiny + mid + normal (mxfp4 mid K-gate 1280)
            _MID384_N1536,
            _MID384_N3072,
            ([200, 300], 1024, 512),  # dynamic M, whole small-K blocks, > BLK_M rows per expert: family
            ([100, 60], 1024, 64),  # dynamic M, K <= BLK_K / 4: family
            ([64, 32], 256, 2048),  # BigK (K > 1536), dynamic M
            ([64, 192], 1536, 2048),  # BigK + mid384
            ([683] * 24, 2560, 3584),  # large uniform shape (ex double-buffer)
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE
        + [
            # 256 experts, a short K and weights over the LLC: the half-width decode tile.
            ([1, 0] * 128, 2048, 512),
            # The 512-wide short-K grid: at most 32 rows, 64+ tiles; 8-, 16- and 32-row tiles.
            ([1, 3, 0, 2, 4, 1, 1, 2, 5, 1, 12], 4096, 512),
            ([24, 1, 1, 1, 1, 1, 1, 1], 4096, 384),
            # 128+ rows an expert, N not a multiple of 256, K > 1024: the 128-wide half-width flavor.
            ([300, 0, 180, 40], 640, 2048),
            # 32-191 rows an expert, K > 1024: the 128-wide half-width flavor at any N.
            ([64, 0, 40, 40], 1024, 2048),
        ]
        + _PATH_ROWS["test_mxfp4_e2m1"],
    },
    "test_fp8_block_e4m3": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 2048),  # tiny + mid + normal (lowp mid K-gate 2048)
            _MID384_N1536,  # no mid384 tile: 256-wide mid fallback
            ([1], 256, 128),  # one row, K <= 128: a one-element a_scale, still block-scaled
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE
        + _PATH_ROWS["test_fp8_block_e4m3"],
    },
    "test_w4a8": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            ([1153, 1152, 513], 256, 512),  # SKU1: Mid up to 1152 rows
            ([1152] * 2, 512, 256),  # SKU1: tallest uniform Mid
            ([1153] * 2, 512, 256),  # SKU1: one row over, uniform Normal
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 2048),  # tiny + mid + normal (mxfp8 mid K-gate)
            _MID384_N1536,  # no mid384 tile: 256-wide mid fallback
            ([24, 300, 640, 1100], 2560, 8192),  # sycl-tla sanity moe_w4a8_bigk_dynamic
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE
        + _PATH_ROWS["test_w4a8"],
    },
    "test_int4_int8": {
        "counts,N,K": _uniform_cases([1, 2, 4], [(128, 256), (256, 512)])
        + [
            _DYNAMIC_TINY,
            ([48, 200, 400], 256, 2048),  # tiny + mid + normal (mxfp8 mid K-gate)
            _MID384_N1536,  # no mid384 tile: 256-wide mid fallback
            (
                [200, 512, 683, 1024],
                1536,
                512,
            ),  # sycl-tla sanity moe_int4_int8_dynamic_m
        ]
        + _K_TAILS
        + _DECODE_PLAN_CASES
        + _SCALE_ROW_STRESS
        + _DECODE,
    },
    "test_exact_bias": {
        "counts,N,K": _DECODE + [([20, 0, 100, 8], 512, 4096)],  # 32- and 128-row tiles
    },
}

# CI keeps per dtype one tiny uniform-M and one tiny
# dynamic-M launch at a whole-atom K, and one dynamic-M K tail (K = 80: 1.25
# 4-bit atom groups, 2.5 8-bit ones). mid / mid384 / BigK variants stay full
# scope only.
_CI_CASES = [([8], 128, 128), ([8, 3], 128, 128), ([8, 3], 128, 80)]

CI_SCOPE_PARAMS = {
    "test_bf16": {"counts,N,K": _CI_CASES},
    "test_fp8_tensor_e4m3": {"counts,N,K": _CI_CASES},
    "test_mxfp8_e4m3": {"counts,N,K": _CI_CASES},
    "test_mxfp4_e2m1": {"counts,N,K": _CI_CASES},
    "test_fp8_block_e4m3": {"counts,N,K": _CI_CASES},
    "test_w4a8": {"counts,N,K": _CI_CASES},
    "test_int4_int8": {"counts,N,K": _CI_CASES},
    "test_exact_bias": {"counts,N,K": [([2] * 64, 320, 512)]},  # partial last N tile
}


def _case_params(cases):
    """(counts, N, K, uniform_m) params; uniform cases also run with the hint."""
    params = []
    for counts, n, k in cases:
        uniform = len(set(counts)) == 1
        if uniform:
            m = f"m{counts[0]}x{len(counts)}"
        else:
            m = "m" + "-".join(str(c) for c in counts)
        params.append(pytest.param(counts, n, k, None, id=f"{m}_N{n}_K{k}"))
        if uniform:
            params.append(
                pytest.param(counts, n, k, counts[0], id=f"{m}_N{n}_K{k}_hint")
            )
    return params


def _log_accuracy(name, out, ref, samples=4):
    """Print one accuracy line and a few expected / actual pairs: the worst
    element and `samples` random ones (seeded, so reruns print the same rows).
    Shown with pytest -s (or -rP); a failing test shows it either way."""
    out_f, ref_f = out.float().cpu(), ref.float().cpu()
    diff = (out_f - ref_f).abs()
    big = ref_f.abs() > 1.0
    max_rel = (diff[big] / ref_f.abs()[big]).max().item() if big.any() else 0.0
    print(
        f"[deepklox moe_gemm accuracy] {name}: max_abs={diff.max().item():.4g} "
        f"mean_abs={diff.mean().item():.4g} max_rel(|ref|>1)={max_rel:.4g} "
        f"ref_absmax={ref_f.abs().max().item():.4g} elems={ref_f.numel()}"
    )
    rows, cols = ref_f.shape
    worst = int(diff.argmax())
    picks = [worst] + torch.randint(
        0, rows * cols, (samples,), generator=torch.Generator().manual_seed(1)
    ).tolist()
    for i, flat in enumerate(picks):
        r, c = divmod(flat, cols)
        print(
            f"    {'worst ' if i == 0 else 'sample'} [{r:>5},{c:>5}] "
            f"expected={ref_f[r, c].item():>12.5f} actual={out_f[r, c].item():>12.5f} "
            f"diff={diff[r, c].item():.3g}"
        )


def _counts_tensor(counts):
    return torch.tensor(counts, dtype=torch.int32, device="xpu")


def _ref_gemm_loop_fp64(a, b, offsets):
    """Like _ref_gemm_loop, but on the CPU in float64 end to end (a and b
    already dequantized), returned float64: an independent reference path from
    the kernel's fp32 K-loop accumulation, for the mxfp8 gate/up test."""
    num_experts = offsets.size(0) - 1
    a_cpu = a.cpu().double()
    b_cpu = b.cpu().double()
    out_list = []
    for e in range(num_experts):
        start = offsets[e].item()
        end = offsets[e + 1].item()
        if start == end:
            continue
        out_list.append(a_cpu[start:end] @ b_cpu[e].T)
    return torch.cat(out_list, dim=0)


def _offsets_from_counts(counts):
    """Cumulative offsets, only for the shared _ref_gemm_loop reference."""
    offsets = [0]
    for c in counts:
        offsets.append(offsets[-1] + c)
    return torch.tensor(offsets, dtype=torch.int64, device="xpu")


# E8M0 store type is power-of-two, so scaling fp8-dequantized values by these is
# exact and keeps the reference exact. Exponents are drawn from a NON-ZERO set so
# every scale differs from 1: a bug that dropped any scale factor changes the
# result well beyond the tolerance and is always caught (a scale of exactly 1
# would silently pass a scale-ignoring kernel, which is the trap for a per-expert
# B scale when num_experts == 1). Tests seed the RNG so runs are reproducible.
_SCALE_EXP_CHOICES = torch.tensor([-2, -1, 1, 2])


def _pow2_scale(shape):
    """Random power-of-two scale (never 1) as float, one value per `shape` slot."""
    idx = torch.randint(0, _SCALE_EXP_CHOICES.numel(), shape)
    return 2.0 ** _SCALE_EXP_CHOICES[idx].float()


def _fp32_scale(n):
    """n fp32 scales 2**(i % 2) * U(1.25, 1.35): each is >= 20% from the nearest
    power of two and neighbours differ 2x, so a dropped, E8M0-rounded or
    wrong-expert scale misses the reference."""
    return 2.0 ** (torch.arange(n) % 2).float() * torch.empty(n).uniform_(1.25, 1.35)


def _k_groups(K, group=32):
    """Scale columns of a K-grouped grid: ceil(K / group) (a K tail has a partial
    last group)."""
    return -(-K // group)


def _expand_k(scale, K, group=32):
    """[..., ceil(K/group)] scales -> [..., K], one per K element."""
    return scale.repeat_interleave(group, dim=-1)[..., :K]


# Xe3 scale-surface packing lives in the library (deepklox/moe_scales.py); the
# underscore names are kept for existing importers.
from deepklox.moe_scales import (  # noqa: E402
    XE3_FP8_BLOCK_GROUP as _XE3_FP8_BLOCK_GROUP,
    XE3_INT4_INT8_GROUP_K as _XE3_INT4_INT8_GROUP_K,
    pack_moe_scales_xe3 as _pack_moe_scales_xe3,
)


def _scope_params(test_name: str):
    return get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, test_name)


BF16_SCOPE_PARAMS = _scope_params("test_bf16")
FP8_TENSOR_SCOPE_PARAMS = _scope_params("test_fp8_tensor_e4m3")
MXFP8_SCOPE_PARAMS = _scope_params("test_mxfp8_e4m3")
MXFP4_SCOPE_PARAMS = _scope_params("test_mxfp4_e2m1")
FP8_BLOCK_SCOPE_PARAMS = _scope_params("test_fp8_block_e4m3")
W4A8_SCOPE_PARAMS = _scope_params("test_w4a8")
INT4_INT8_SCOPE_PARAMS = _scope_params("test_int4_int8")


class TestMoeGemmBf16:
    """bf16 plain (xe3 path): A [T, K] and B [E, N, K] bf16, no scales, output
    bf16. Exact fp32 reference over the same bf16 operands."""

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(BF16_SCOPE_PARAMS["counts,N,K"])
    )
    def test_bf16(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)

        a = torch.randn(total, K, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(num_experts, N, K, device="xpu", dtype=torch.bfloat16) * 0.1

        out = moe_gemm(
            a, prepack_moe_weights_xe3(b), m_counts=m_counts, uniform_m=uniform_m
        )
        assert out.dtype == torch.bfloat16, "bf16 path must output bf16"

        ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))
        _log_accuracy(f"bf16 counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref)
        _validate_output(out, ref, "bf16")

    @pytest.mark.parametrize("K", [256, 1024])
    def test_bf16_short_k_decode_hint(self, K):
        """Short K over 128 experts, over 128 rows (T=32 top-8): num_tokens=T
        and decode=True pick the decode kernel, same results as no hint."""
        torch.manual_seed(K)
        num_experts, N, t, topk = 128, 256, 32, 8
        ids = torch.rand(t, num_experts).topk(topk, dim=1).indices
        counts = torch.bincount(ids.flatten(), minlength=num_experts).tolist()
        m_counts = _counts_tensor(counts)
        a = torch.randn(sum(counts), K, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(num_experts, N, K, device="xpu", dtype=torch.bfloat16) * 0.1
        bp = prepack_moe_weights_xe3(b)
        ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))
        base = moe_gemm(a, bp, m_counts=m_counts)
        for h in [dict(num_tokens=t), dict(decode=True)]:
            out = moe_gemm(a, bp, m_counts=m_counts, **h)
            _validate_output(out, ref, f"bf16 short-K {h}")
            assert torch.equal(out, base), h


class TestMoeGemmNumTokens:
    """num_tokens bounds every expert's row count; with dynamic M over 128 rows and
    num_tokens <= 128 the decode kernel runs the launch. Results never depend on it."""

    @pytest.mark.parametrize(
        "counts,N,K,num_tokens",
        [
            (
                [16, 128, 40, 0, 100, 64, 1, 77] * 4,
                512,
                768,
                128,
            ),  # every count <= num_tokens
            ([128] * 16, 256, 2048, 128),
            ([3, 90, 128, 17] * 8, 1024, 4096, 128),
            ([200, 10, 30, 64], 256, 512, 128),  # one count over num_tokens
        ],
        ids=["e32_K768", "e16_m128_K2048", "e32_K4096", "count_over_num_tokens"],
    )
    def test_bf16_matches_reference(self, counts, N, K, num_tokens):
        torch.manual_seed(0)
        a = torch.randn(sum(counts), K, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(len(counts), N, K, device="xpu", dtype=torch.bfloat16) * 0.1
        out = moe_gemm(
            a,
            prepack_moe_weights_xe3(b),
            m_counts=_counts_tensor(counts),
            num_tokens=num_tokens,
        )
        ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))
        _validate_output(out, ref, f"bf16 num_tokens={num_tokens}")

    def test_rejects_num_tokens_below_minus_1(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(1, 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="num_tokens must be >= 0, or -1"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                m_counts=_counts_tensor([8]),
                num_tokens=-2,
            )


class TestMoeGemmGateUp:
    """Fused gate/up GEMM (moe_gemm activation="silu"): out = silu(gate) * up from one
    GEMM over the packed [gate | up] weight. Checked against moe_gemm's plain
    output (gate, up unfused) run through torch's silu(gate) * up, and against
    an fp32 reference, both in the activation's own math (fp32, then bf16)."""

    # The kernels a gate/up case reaches beyond the production defaults: a uniform-M Mid
    # expert (FORCE_MID), and the small / large memory tunings (the mxfp4 small-memory
    # small-M ladder and the large-memory no-k-loop-barrier kernel). None = deepklox.moe_gemm
    # itself.
    FORCE_MID = (MidTiling.FORCE_ON, MemoryConfig.AUTO)
    SMALL_MEMORY = (MidTiling.AUTO, MemoryConfig.SMALL)
    LARGE_MEMORY = (MidTiling.AUTO, MemoryConfig.LARGE)

    @staticmethod
    def _gate_up(a, b, a_scale, b_scale, m_counts, uniform_m, probe):
        if probe is None:
            return moe_gemm(
                a,
                b,
                a_scale,
                b_scale,
                m_counts=m_counts,
                uniform_m=uniform_m,
                activation="silu",
            )
        mid_tiling, memory_config = probe
        return _moe_gemm_probe(
            a,
            b,
            a_scale,
            b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
            mid_tiling=mid_tiling,
            memory_config=memory_config,
            out_dtype=torch.bfloat16,
            activation=1,
        )

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m,probe",
        [
            ([8, 0, 32, 24], 256, 256, None, None),
            ([64, 64, 64, 64], 1024, 512, None, None),
            ([512, 512], 1280, 256, 512, None),  # Normal, narrow256, 5 whole tiles
            ([512, 512], 1152, 256, 512, None),  # Normal, n512, partial last N tile
            (
                [17, 64, 5],
                576,
                256,
                None,
                None,
            ),  # dynamic M, narrow256, partial last N tile
            (
                [200, 120, 0, 90],
                512,
                2048,
                None,
                None,
            ),  # dynamic M, underfilled: narrow256
            ([256, 256], 512, 256, 256, FORCE_MID),  # Mid
            ([63] * 2, 256, 128, 63, None),
            ([761], 128, 128, 761, None),
            ([1] * 15 + [0] * 8, 192, 6144, None, None),
            ([384], 320, 8192, 384, None),
        ],
        ids=[
            "e4_m8-0-32-24_N256_K256",
            "e4_m64x4_N1024_K512",
            "uniform_m512x2_N1280_K256",
            "uniform_m512x2_N1152_K256",
            "dynamic_N576_K256",
            "dynamic_underfilled_N512_K2048",
            "uniform_m256x2_N512_K256_mid",
            "uniform_m63x2_N256_K128",
            "uniform_m761x1_N128_K128",
            "dynamic_e23_rows15_N192_K6144",
            "uniform_m384x1_N320_K8192",
        ],
    )
    def test_gate_up(self, counts, N, K, uniform_m, probe):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a = torch.randn(total, K, device="xpu", dtype=torch.bfloat16) * 0.1
        w13 = torch.randn(num_experts, N, K, device="xpu", dtype=torch.bfloat16) * 0.1

        out = self._gate_up(
            a,
            prepack_moe_weights_xe3(w13, gate_up=True),
            None,
            None,
            m_counts,
            uniform_m,
            probe,
        )
        assert out.dtype == torch.bfloat16, "gate/up path must output bf16"
        assert out.shape == (total, half)

        # (a) vs moe_gemm's unfused gate/up, with torch's silu(gate) * up.
        unfused = moe_gemm(a, prepack_moe_weights_xe3(w13), m_counts=m_counts)
        gate, up = unfused[:, :half].float(), unfused[:, half:].float()
        ref_unfused = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
        _validate_output(out, ref_unfused, "gate_up vs unfused")

        # (b) vs an fp32 torch reference over the same operands.
        # fp32 operands: _ref_gemm_loop returns a's dtype, so gate and up stay fp32 here.
        ref_fp32 = _ref_gemm_loop(a.float(), w13, _offsets_from_counts(counts))
        gate_f, up_f = ref_fp32[:, :half], ref_fp32[:, half:]
        ref = (torch.nn.functional.silu(gate_f) * up_f).to(torch.bfloat16)
        _validate_output(out, ref, "gate_up vs fp32 ref")

    def test_gate_up_rejects_n_not_multiple_of_64(self):
        # N=96 passes prepack's N % 32 == 0, but N / 2 = 48 is not a whole 64-byte
        # bf16 output line.
        a = torch.randn(8, 64, device="xpu", dtype=torch.bfloat16)
        w13 = torch.randn(1, 96, 64, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="multiple of"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(w13, gate_up=True),
                m_counts=_counts_tensor([8]),
                activation="silu",
            )

    def test_gate_up_rejects_unknown_activation(self):
        a = torch.randn(8, 64, device="xpu", dtype=torch.bfloat16)
        w13 = torch.randn(1, 128, 64, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match='activation must be None or "silu"'):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(w13, gate_up=True),
                m_counts=_counts_tensor([8]),
                activation="gelu",
            )

    @pytest.mark.parametrize(
        "a_dtype,b_dtype",
        [
            (torch.float32, torch.bfloat16),
            (torch.bfloat16, torch.float32),
        ],
    )
    def test_gate_up_rejects_unsupported_dtypes(self, a_dtype, b_dtype):
        a = torch.randn(8, 64, device="xpu", dtype=a_dtype)
        b = torch.randn(1, 256, 64, device="xpu", dtype=b_dtype)
        with pytest.raises(RuntimeError, match=r"activation 1 \(gate/up\) needs bf16"):
            moe_gemm(a, b, m_counts=_counts_tensor([8]), activation="silu")

    # Each host check of the gate/up launch, pinned to its own message.
    @pytest.mark.parametrize("case,match", [
        ("activation_2", "activation must be 0"),
        ("activation_minus_1", "activation must be 0"),
        ("bias", r"\(gate/up\) takes no bias"),
        ("odd_n", "needs N even"),
        ("output_width_n", r"output.size\(1\) must match N / 2"),
        ("bf16_with_scales", "bf16 takes no scales"),
        ("fp8_without_scales", "require a_scale and b_scale"),
        ("fp8_block", "not fp8_block"),
        ("fp8_tensor_fp32", "not fp32 tensor scales"),
    ])
    def test_gate_up_rejects_bad_input(self, case, match):
        m_counts = _counts_tensor([8])
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = prepack_moe_weights_xe3(
            torch.randn(1, 256, 128, device="xpu", dtype=torch.bfloat16), gate_up=True
        )
        a_scale = b_scale = bias = out = None
        activation = 1
        if case == "activation_2":
            activation = 2
        elif case == "activation_minus_1":
            activation = -1
        elif case == "bias":
            bias = torch.zeros(1, 256, device="xpu", dtype=torch.float32)
        elif case == "odd_n":
            b = torch.randn(1, 255, 128, device="xpu", dtype=torch.bfloat16)
        elif case == "output_width_n":
            out = torch.empty(8, 256, device="xpu", dtype=torch.bfloat16)
        elif case == "bf16_with_scales":
            a_scale = torch.ones(8, device="xpu", dtype=torch.float32)
            b_scale = torch.ones(1, device="xpu", dtype=torch.float32)
        else:
            a = a.to(torch.float8_e4m3fn)
            b = torch.randn(1, 256, 128, device="xpu").to(torch.float8_e4m3fn)
            if case == "fp8_block":  # fp32 scales select the 128x128 block-scaled kind
                a_scale = torch.ones(8, 1, device="xpu", dtype=torch.float32)
                b_scale = torch.ones(1, 2, 1, device="xpu", dtype=torch.float32)
            elif case == "fp8_tensor_fp32":   # one-element fp32 a_scale + fp32 [E] b_scale
                a_scale = torch.ones(1, device="xpu", dtype=torch.float32)
                b_scale = torch.ones(1, device="xpu", dtype=torch.float32)
        with pytest.raises(RuntimeError, match=match):
            _moe_gemm_probe(
                a,
                b,
                a_scale,
                b_scale,
                m_counts=m_counts,
                bias=bias,
                out=out,
                out_dtype=torch.bfloat16,
                activation=activation,
            )

    @staticmethod
    def _quantize_e4m3(x_f32):
        x_fp8 = x_f32.to(torch.float8_e4m3fn)
        return x_fp8.to("xpu"), x_fp8.float().to("xpu")

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m,probe",
        [
            ([17, 64, 5], 512, 256, None, None),  # dynamic M, n512 tile
            ([17, 64, 5], 256, 256, None, None),  # dynamic M, narrow256 tile
            ([64, 64, 64, 64], 256, 128, 64, None),  # uniform Tiny, n512 tile
            ([512, 512], 768, 256, 512, None),  # uniform Normal, narrow256 tile
            ([512, 512], 1280, 256, 512, None),  # Normal, narrow256, 5 whole tiles
            ([512, 512], 1152, 256, 512, None),  # Normal, n512, partial last N tile
            (
                [17, 64, 5],
                576,
                256,
                None,
                None,
            ),  # dynamic M, narrow256, partial last N tile
            (
                [200, 120, 0, 90],
                512,
                2048,
                None,
                None,
            ),  # dynamic M, underfilled: narrow256
            ([256, 256], 512, 256, 256, FORCE_MID),  # Mid
        ],
        ids=[
            "dynamic_N512_K256",
            "dynamic_N256_K256",
            "uniform_m64x4_N256_K128",
            "uniform_m512x2_N768_K256",
            "uniform_m512x2_N1280_K256",
            "uniform_m512x2_N1152_K256",
            "dynamic_N576_K256",
            "dynamic_underfilled_N512_K2048",
            "uniform_m256x2_N512_K256_mid",
        ],
    )
    def test_gate_up_mxfp8_e4m3(self, counts, N, K, uniform_m, probe):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a_f32 = torch.randn(total, K, dtype=torch.float32) * 0.1
        w13_f32 = torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1
        a_xpu, a_ref = self._quantize_e4m3(a_f32)
        w13_xpu, w13_ref = self._quantize_e4m3(w13_f32)

        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale = a_scale_f.to(torch.float8_e8m0fnu)
        b_scale = b_scale_f.to(torch.float8_e8m0fnu)

        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale,
            b_scale,
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            gate_up=True,
        )

        out = self._gate_up(
            a_xpu,
            prepack_moe_weights_xe3(w13_xpu, gate_up=True),
            a_scale,
            b_scale,
            m_counts,
            uniform_m,
            probe,
        )
        assert out.dtype == torch.bfloat16, "mxfp8 gate/up must output bf16"
        assert out.shape == (total, half)

        # Dequantize each MX 32-K block by its E8M0 scale on the CPU in float64,
        # run the fp64 reference GEMM there too, then apply silu(gate) * up in
        # fp64 before the one rounding to bf16 -- an independent path from the
        # kernel's fp32 math, entirely off the device.
        a_deq = a_ref.cpu().double() * _expand_k(a_scale_f, K).cpu().double()
        w13_deq = w13_ref.cpu().double() * _expand_k(b_scale_f, K).cpu().double()
        ref_fp64 = _ref_gemm_loop_fp64(a_deq, w13_deq, _offsets_from_counts(counts))
        gate, up = ref_fp64[:, :half], ref_fp64[:, half:]
        ref = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).to(out.device)
        _log_accuracy(
            f"gate_up_mxfp8_e4m3 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        _validate_output(out, ref, "gate_up_mxfp8_e4m3")

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m,probe",
        [
            ([17, 64, 5], 512, 256, None, None),  # dynamic M, n512 tile
            ([17, 64, 5], 256, 256, None, None),  # dynamic M, narrow256 tile
            ([64, 64, 64, 64], 256, 128, 64, None),  # uniform Tiny, n512 tile
            ([64, 64, 64, 64], 512, 256, 64, SMALL_MEMORY),  # the small memory small-M ladder
            ([1024, 1024], 512, 2048, 1024, LARGE_MEMORY),  # Normal, no k-loop barrier
            ([256, 256], 512, 256, 256, FORCE_MID),  # Mid
            ([300, 0, 180, 40], 384, 2048, None, None),  # dynamic M, 128-wide half-width
            ([511], 320, 128, 511, None),
            ([1152], 192, 640, 1152, None),
            ([32] * 7 + [31], 448, 3072, None, SMALL_MEMORY),
            ([1024], 640, 8192, 1024, None),
        ],
        ids=[
            "dynamic_N512_K256",
            "dynamic_N256_K256",
            "uniform_m64x4_N256_K128",
            "uniform_m64x4_N512_K256_small_memory",
            "uniform_m1024x2_N512_K2048_large_memory",
            "uniform_m256x2_N512_K256_mid",
            "dynamic_half128_N384_K2048",
            "uniform_m511x1_N320_K128",
            "uniform_m1152x1_N192_K640",
            "dynamic_e8_rows255_N448_K3072_small_memory",
            "uniform_m1024x1_N640_K8192",
        ],
    )
    def test_gate_up_mxfp4_e2m1(self, counts, N, K, uniform_m, probe):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a_packed = torch.randint(
            0, 256, (total, K // 2), device="xpu", dtype=torch.uint8
        )
        w13_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )

        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu),
            b_scale_f.to(torch.float8_e8m0fnu),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            gate_up=True,
        )

        out = self._gate_up(
            a_packed,
            prepack_moe_weights_xe3(w13_packed, gate_up=True),
            a_scale,
            b_scale,
            m_counts,
            uniform_m,
            probe,
        )
        assert out.dtype == torch.bfloat16, "mxfp4 gate/up must output bf16"
        assert out.shape == (total, half)

        a_deq = (
            _dequantize_e2m1(a_packed).cpu().double()
            * _expand_k(a_scale_f, K).cpu().double()
        )
        w13_deq = (
            _dequantize_e2m1(w13_packed).cpu().double()
            * _expand_k(b_scale_f, K).cpu().double()
        )
        ref_fp64 = _ref_gemm_loop_fp64(a_deq, w13_deq, _offsets_from_counts(counts))
        gate, up = ref_fp64[:, :half], ref_fp64[:, half:]
        ref = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).to(out.device)
        _log_accuracy(
            f"gate_up_mxfp4_e2m1 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        _validate_output(out, ref, "gate_up_mxfp4_e2m1")

    # W4A8 gate/up: mxfp4_mxfp8_n512.cpp registers the n512 flavor only (no
    # narrow256 counterpart), so both cases stay in the n512 bucket.
    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [
            ([17, 64, 5], 512, 256, None),  # dynamic M
            ([64, 64, 64, 64], 512, 128, 64),  # uniform M
            ([513] * 9, 512, 256, 513),
            ([192] * 16 + [191], 1536, 2048, None),
        ],
        ids=[
            "dynamic_N512_K256",
            "uniform_m64x4_N512_K128",
            "uniform_m513x9_N512_K256",
            "dynamic_e17_rows3263_N1536_K2048",
        ],
    )
    def test_gate_up_w4a8(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a_fp8 = (torch.randn(total, K, dtype=torch.float32) * 0.1).to(
            torch.float8_e4m3fn
        )
        a_xpu, a_ref = a_fp8.to("xpu"), a_fp8.float().to("xpu")
        w13_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )

        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu),
            b_scale_f.to(torch.float8_e8m0fnu),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            gate_up=True,
        )

        w13_w4a8 = prepack_moe_weights_xe3(
            w13_packed, activation_dtype=torch.float8_e4m3fn, gate_up=True
        )
        out = moe_gemm(
            a_xpu,
            w13_w4a8,
            a_scale,
            b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
            activation="silu",
        )
        assert out.dtype == torch.bfloat16, "W4A8 gate/up must output bf16"
        assert out.shape == (total, half)

        a_deq = a_ref.cpu().double() * _expand_k(a_scale_f, K).cpu().double()
        w13_deq = (
            _dequantize_e2m1(w13_packed).cpu().double()
            * _expand_k(b_scale_f, K).cpu().double()
        )
        ref_fp64 = _ref_gemm_loop_fp64(a_deq, w13_deq, _offsets_from_counts(counts))
        gate, up = ref_fp64[:, :half], ref_fp64[:, half:]
        ref = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).to(out.device)
        _log_accuracy(
            f"gate_up_w4a8 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        _validate_output(out, ref, "gate_up_w4a8")

    # fp8 tensor-scaled gate/up: one scale per token (A) and per expert (B), no
    # N-row interleave needed on the B scale (pack_moe_scales_xe3's is_tensor
    # path).
    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [
            ([17, 64, 5], 512, 256, None),  # dynamic M, n512 tile
            ([17, 64, 5], 256, 256, None),  # dynamic M, narrow256 tile
            ([64, 64, 64, 64], 256, 128, 64),  # uniform Tiny, n512 tile
            ([200, 120, 0, 90], 512, 2048, None),  # dynamic M, underfilled: narrow256
            ([255], 448, 1536, 255),
            ([130] * 31, 640, 320, 130),
        ],
        ids=[
            "dynamic_N512_K256",
            "dynamic_N256_K256",
            "uniform_m64x4_N256_K128",
            "dynamic_underfilled_N512_K2048",
            "uniform_m255x1_N448_K1536",
            "uniform_m130x31_N640_K320",
        ],
    )
    def test_gate_up_fp8_tensor_e4m3(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a_f32 = torch.randn(total, K, dtype=torch.float32) * 0.1
        w13_f32 = torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1
        a_xpu, a_ref = self._quantize_e4m3(a_f32)
        w13_xpu, w13_ref = self._quantize_e4m3(w13_f32)

        a_scale_f = _pow2_scale((total,)).to("xpu")
        b_scale_f = _pow2_scale((num_experts,)).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu),
            b_scale_f.to(torch.float8_e8m0fnu),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=True,
            gate_up=True,
        )

        out = moe_gemm(
            a_xpu,
            prepack_moe_weights_xe3(w13_xpu, gate_up=True),
            a_scale,
            b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
            activation="silu",
        )
        assert out.dtype == torch.bfloat16, "fp8 tensor-scaled gate/up must output bf16"
        assert out.shape == (total, half)

        a_deq = a_ref.cpu().double() * a_scale_f[:, None].cpu().double()
        w13_deq = w13_ref.cpu().double() * b_scale_f[:, None, None].cpu().double()
        ref_fp64 = _ref_gemm_loop_fp64(a_deq, w13_deq, _offsets_from_counts(counts))
        gate, up = ref_fp64[:, :half], ref_fp64[:, half:]
        ref = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).to(out.device)
        _log_accuracy(
            f"gate_up_fp8_tensor_e4m3 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        _validate_output(out, ref, "gate_up_fp8_tensor_e4m3")

    # INT4 x INT8 gate/up: int4_int8_n512.cpp registers the n512 flavor only
    # (no narrow256 counterpart), so both cases stay in the n512 bucket. The
    # per-channel B scale's N rows are interleaved by the same helper the
    # weight uses (pack_moe_scales_xe3's gate_up path, group_n == 1).
    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [
            ([17, 64, 5], 512, 256, None),  # dynamic M
            ([64, 64, 64, 64], 512, 128, 64),  # uniform M
            ([191], 128, 512, 191),
            ([192] * 62 + [191], 192, 2560, None),
        ],
        ids=[
            "dynamic_N512_K256",
            "uniform_m64x4_N512_K128",
            "uniform_m191x1_N128_K512",
            "dynamic_e63_rows12095_N192_K2560",
        ],
    )
    def test_gate_up_int4_int8(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        half = N // 2

        a = torch.randint(-128, 128, (total, K), dtype=torch.int8)
        w13_packed = torch.randint(0, 256, (num_experts, N, K // 2), dtype=torch.uint8)
        a_scale_f = _pow2_scale((total, 1))
        b_scale_f = _pow2_scale((num_experts, N, 1))
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float32).to("xpu"),
            b_scale_f.to(torch.float32).to("xpu"),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            group_k=_XE3_INT4_INT8_GROUP_K,
            group_n=1,
            gate_up=True,
        )

        a_xpu = a.to("xpu")
        w13_int4_int8 = prepack_moe_weights_xe3(
            w13_packed.to("xpu"), activation_dtype=torch.int8, gate_up=True
        )
        out = moe_gemm(
            a_xpu,
            w13_int4_int8,
            a_scale,
            b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
            activation="silu",
        )
        assert out.dtype == torch.bfloat16, "INT4 x INT8 gate/up must output bf16"
        assert out.shape == (total, half)

        # Exact integer product (|sum| <= 128 * 8 * K < 2^53) times power-of-two
        # scales, per expert, in float64.
        offsets = _offsets_from_counts(counts).tolist()
        w13_ref = _dequantize_s4(w13_packed).double()
        chunks = [
            (a[offsets[e] : offsets[e + 1]].double() @ w13_ref[e].T)
            * a_scale_f[offsets[e] : offsets[e + 1]].double()
            * b_scale_f[e, :, 0].double()
            for e in range(num_experts)
        ]
        ref_fp64 = torch.cat(chunks)
        gate, up = ref_fp64[:, :half], ref_fp64[:, half:]
        ref = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).to(out.device)
        _log_accuracy(
            f"gate_up_int4_int8 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        _validate_output(out, ref, "gate_up_int4_int8")


class TestMoeGemmFp8Tensor:
    """fp8 e4m3 tensor-scaled w8a8 (xe3 path): A and B are both fp8, dequantized
    by a per-token A scale and a per-expert B scale, output bf16. The application
    layer stores the scales as E8M0 (power-of-two). The test uses non-unit
    power-of-two scales; scaling fp8-dequantized values by 2^p is exact in
    float, so the reference stays exact and only the fp8 rounding error remains."""

    @staticmethod
    def _quantize_e4m3(x_f32):
        x_fp8 = x_f32.to(torch.float8_e4m3fn)
        return x_fp8.to("xpu"), x_fp8.float().to("xpu")

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(FP8_TENSOR_SCOPE_PARAMS["counts,N,K"])
    )
    def test_fp8_tensor_e4m3(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)

        a_f32 = torch.randn(total, K, dtype=torch.float32) * 0.1
        b_f32 = torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1
        a_xpu, a_ref = self._quantize_e4m3(a_f32)
        b_xpu, b_ref = self._quantize_e4m3(b_f32)

        # Non-unit power-of-two E8M0 scales: per-token A scale, per-expert B
        # scale, passed through as E8M0 (torch.float8_e8m0fnu) with no float
        # conversion. Multiplying fp8-dequantized values by 2^p is exact.
        a_scale_f = _pow2_scale((total,)).to("xpu")
        b_scale_f = _pow2_scale((num_experts,)).to("xpu")
        a_scale = a_scale_f.to(torch.float8_e8m0fnu)
        b_scale = b_scale_f.to(torch.float8_e8m0fnu)

        # The xe3 adapter takes the scales already packed into the padded surface
        # the kernel reads; pack here (tensor path: 1D A tag) so the adapter uses
        # them directly with no conversion.
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale, b_scale, m_counts, N, K, num_experts, is_tensor=True
        )

        out = moe_gemm(
            a_xpu,
            prepack_moe_weights_xe3(b_xpu),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.dtype == torch.bfloat16, "fp8 tensor path must output bf16"

        # Fold the per-token A scale into A, let _ref_gemm_loop apply the
        # per-expert B scale (its 1-D scales path multiplies each expert chunk).
        a_deq = a_ref * a_scale_f[:, None]
        ref = _ref_gemm_loop(
            a_deq, b_ref, _offsets_from_counts(counts), scales=b_scale_f
        ).to(torch.bfloat16)
        _log_accuracy(f"fp8_tensor counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref)
        _validate_output(out, ref, "w8a8_fp8_tensor_e4m3")


class TestMoeGemmFp8TensorFp32:
    """fp8 e4m3 with fp32 per-tensor scales (xe3 path): a one-element fp32 A
    scale and fp32 per-expert B scales, raw (not packed). The kernel runs a
    plain fp8 DPAS and multiplies D by a_scale * b_scale[e] as it stores it.
    Scales come from _fp32_scale and outputs are checked by _check."""

    @staticmethod
    def _scales(num_experts):
        return _fp32_scale(1).to("xpu"), _fp32_scale(num_experts).to("xpu")

    @staticmethod
    def _check(out, ref, name):
        # Relative to max |ref|: a 20% scale error fails at every output size, bf16 rounding passes.
        assert out.shape == ref.shape and out.dtype == ref.dtype, name
        err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
        assert err < 2e-2, f"{name}: max error {err:.4f} of max |ref|"

    @staticmethod
    def _run(counts, N, K, uniform_m, bias=None):
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        a_xpu, a_ref = TestMoeGemmFp8Tensor._quantize_e4m3(torch.randn(total, K) * 0.1)
        b_xpu, b_ref = TestMoeGemmFp8Tensor._quantize_e4m3(
            torch.randn(num_experts, N, K) * 0.1
        )
        a_scale, b_scale = TestMoeGemmFp8TensorFp32._scales(num_experts)
        out = moe_gemm(
            a_xpu,
            prepack_moe_weights_xe3(b_xpu),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            bias=bias,
            uniform_m=uniform_m,
        )
        assert out.dtype == torch.bfloat16, "fp8 tensor fp32 path must output bf16"
        ref = _ref_gemm_loop(
            a_ref * a_scale,
            b_ref,
            _offsets_from_counts(counts),
            scales=b_scale,
            bias=bias,
        ).to(torch.bfloat16)
        return out, ref

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(FP8_TENSOR_SCOPE_PARAMS["counts,N,K"])
    )
    def test_fp8_tensor_fp32_e4m3(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        out, ref = self._run(counts, N, K, uniform_m)
        _log_accuracy(
            f"fp8_tensor_fp32 counts={counts} N={N} K={K} uniform_m={uniform_m}",
            out,
            ref,
        )
        self._check(out, ref, "w8a8_fp8_tensor_fp32_e4m3")

    # Normal-expert tiles of several experts in one launch: each tile is stored with its own
    # expert's scale. Empty and tiny experts in between.
    @pytest.mark.parametrize(
        "counts,uniform_m",
        [([512, 300, 0, 64, 700], None), ([640] * 3, 640), ([640] * 3, None)],
        ids=["dynamic", "uniform_hint", "uniform"],
    )
    def test_normal_tiles_per_expert_scale(self, counts, uniform_m):
        torch.manual_seed(0)
        out, ref = self._run(counts, 1024, 512, uniform_m)
        _log_accuracy(
            f"fp8_tensor_fp32 normal counts={counts} uniform_m={uniform_m}", out, ref
        )
        self._check(out, ref, "fp8_tensor_fp32 normal tiles")

    @pytest.mark.parametrize(
        "make_b_scale,match",
        [
            (
                lambda e: torch.ones(e + 1, device="xpu"),
                r"b_scale must be fp32 \[num_experts",
            ),
            (
                lambda e: torch.ones(e, 1, device="xpu"),
                r"b_scale must be fp32 \[num_experts",
            ),
            (
                lambda e: torch.ones(e, device="xpu", dtype=torch.bfloat16),
                r"b_scale must be fp32 \[num_experts",
            ),
            (lambda e: torch.ones(e), "on A's XPU device"),
            (
                lambda e: torch.ones(2 * e, device="xpu")[::2],
                "b_scale must be contiguous",
            ),
        ],
        ids=["wrong_experts", "2d", "bf16", "on_cpu", "non_contiguous"],
    )
    def test_rejects_bad_b_scale(self, make_b_scale, match):
        counts, n, k = [8, 3], 128, 128
        a = (torch.randn(sum(counts), k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = (torch.randn(len(counts), n, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        with pytest.raises(RuntimeError, match=match):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=torch.ones(1, device="xpu"),
                b_scale=make_b_scale(len(counts)),
                m_counts=_counts_tensor(counts),
            )

    def test_rejects_a_scale_on_cpu(self):
        counts, n, k = [8, 3], 128, 128
        a = (torch.randn(sum(counts), k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = (torch.randn(len(counts), n, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        with pytest.raises(RuntimeError, match="on A's XPU device"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=torch.ones(1),
                b_scale=torch.ones(len(counts), device="xpu"),
                m_counts=_counts_tensor(counts),
            )


class TestMoeGemmMxFp8:
    """mxfp8 e4m3 (xe3 path): A and B are fp8 e4m3, dequantized by an MX block
    scale (one E8M0 per 32 K-elements per row: a_scale [T, K/32], b_scale
    [E, N, K/32]), output bf16. Non-unit power-of-two block scales are exact in
    float, so the per-block dequantized reference stays exact and only the fp8
    rounding error remains."""

    @staticmethod
    def _quantize_e4m3(x_f32):
        x_fp8 = x_f32.to(torch.float8_e4m3fn)
        return x_fp8.to("xpu"), x_fp8.float().to("xpu")

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(MXFP8_SCOPE_PARAMS["counts,N,K"])
    )
    def test_mxfp8_e4m3(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)

        a_f32 = torch.randn(total, K, dtype=torch.float32) * 0.1
        b_f32 = torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1
        a_xpu, a_ref = self._quantize_e4m3(a_f32)
        b_xpu, b_ref = self._quantize_e4m3(b_f32)

        # Non-unit power-of-two E8M0 MX block scales: one per 32-K block per row.
        # E8M0 (torch.float8_e8m0fnu) is the surface store type, passed as-is.
        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale = a_scale_f.to(torch.float8_e8m0fnu)
        b_scale = b_scale_f.to(torch.float8_e8m0fnu)

        # Pack the MX block scales into the padded surface the xe3 kernel reads
        # (block path: 2D A tag); the adapter uses them directly.
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale, b_scale, m_counts, N, K, num_experts, is_tensor=False
        )

        out = moe_gemm(
            a_xpu,
            prepack_moe_weights_xe3(b_xpu),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.dtype == torch.bfloat16, "mxfp8 path must output bf16"

        # Exact reference: dequantize each MX 32-K block by its E8M0 scale, then
        # run the plain grouped GEMM on the dequantized operands.
        a_deq = a_ref * _expand_k(a_scale_f, K)
        b_deq = b_ref * _expand_k(b_scale_f, K)
        ref = _ref_gemm_loop(
            a_deq, b_deq, _offsets_from_counts(counts)
        ).to(torch.bfloat16)
        _log_accuracy(f"mxfp8_e4m3 counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref)
        _validate_output(out, ref, "mxfp8_e4m3")


# e2m1 decode table, nibble -> float (sign, 2 exponent bits, 1 mantissa bit).
# Packed two per byte with the lower-K element in the low nibble (the cute
# subbyte order the kernel reads), as benchmark_moe_gemm.py's reference assumes.
_E2M1_VALUES = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ]
)


def _dequantize_e2m1(packed):
    """[..., K/2] uint8 of packed e2m1 -> [..., K] float32 (exact values)."""
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    return _E2M1_VALUES.to(packed.device)[nibbles].flatten(-2)


class TestMoeGemmWholeN384:
    """N in (320, 384] at 128+ rows an expert on average (bf16: 256): one 384-wide N tile, rows in
    tiles of at most 128 (want_whole_n); the cases under the row bound run the other flavors."""

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [
            ([300, 260, 280, 290], 384, 512, None),
            ([600, 20, 300, 130], 352, 2048, None),
            ([256, 256, 256, 256], 384, 1024, 256),
            ([250, 250, 250, 250], 384, 1024, None),
        ],
        ids=["dynamic", "n352_small_expert", "uniform", "under_256_rows_an_expert"],
    )
    def test_bf16(self, counts, N, K, uniform_m):
        TestMoeGemmBf16().test_bf16(counts, N, K, uniform_m)

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [
            ([130, 150, 200, 90, 170, 140, 260, 100], 384, 1024, None),
            ([128, 128, 128, 128], 384, 256, 128),
            ([127, 127, 127, 127], 384, 1024, None),
        ],
        ids=["dynamic", "uniform_short_k", "under_128_rows_an_expert"],
    )
    def test_mxfp8(self, counts, N, K, uniform_m):
        TestMoeGemmMxFp8().test_mxfp8_e4m3(counts, N, K, uniform_m)

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m",
        [([140, 120, 200, 60], 384, 768, None), ([200, 1, 300, 100], 352, 2048, None)],
        ids=["dynamic", "n352_one_row_expert"],
    )
    def test_fp8_tensor(self, counts, N, K, uniform_m):
        TestMoeGemmFp8Tensor().test_fp8_tensor_e4m3(counts, N, K, uniform_m)


class TestMoeGemmMxFp4:
    """mxfp4 e2m1 (xe3 path): A and B are 4-bit e2m1 packed two-per-byte as uint8
    (A [T, K/2], B [E, N, K/2]) with an MX block scale (a_scale [T, K/32],
    b_scale [E, N, K/32]), output bf16. e2m1 values and power-of-two E8M0 scales
    are exact in fp32, so the dequantized reference is exact up to the fp32
    accumulation order and the final bf16 rounding. mxfp4 is the dtype whose
    result a plain-layout B corrupts with no other symptom, so the numerical
    check matters most here."""

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(MXFP4_SCOPE_PARAMS["counts,N,K"])
    )
    def test_mxfp4_e2m1(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)

        a_packed = torch.randint(
            0, 256, (total, K // 2), device="xpu", dtype=torch.uint8
        )
        b_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )
        # Non-unit power-of-two E8M0 block scales: one per 32-K block per row.
        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")

        # Pack the MX block scales into the padded surface (block path: 2D A tag).
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu),
            b_scale_f.to(torch.float8_e8m0fnu),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
        )

        # The kernel reads B prepacked; the plain packed-e2m1 tensor feeds the
        # reference below.
        out = moe_gemm(
            a_packed,
            prepack_moe_weights_xe3(b_packed),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.shape == (total, N), "mxfp4 output shape must be [Total_M, N]"
        assert out.dtype == torch.bfloat16, "mxfp4 path must output bf16"

        a_deq = _dequantize_e2m1(a_packed) * _expand_k(a_scale_f, K)
        b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, K)
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(
            torch.bfloat16
        )
        # Same tolerance as benchmark_moe_gemm.py --verify uses for mxfp4.
        _log_accuracy(
            f"mxfp4 counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref
        )
        torch.testing.assert_close(
            out.float(),
            ref.float(),
            rtol=3e-2,
            atol=8e-2,
            msg=lambda m: f"mxfp4 uniform_m={uniform_m}: {m}",
        )

    @pytest.mark.parametrize("K", [256, 512])
    @pytest.mark.parametrize("skewed", [False, True], ids=["random", "skewed"])
    def test_mxfp4_short_k_decode_hint(self, K, skewed):
        """Short K over 256 experts, over 128 rows: num_tokens <= 128 or
        decode=True picks the decode kernel. random: T=32 top-8, at most 32
        rows an expert; skewed: decode=True with a 200-row expert."""
        torch.manual_seed(K)
        num_experts, N, t, topk = 256, 256, 32, 8
        ids = torch.rand(t, num_experts).topk(topk, dim=1).indices
        counts = torch.bincount(ids.flatten(), minlength=num_experts)
        if skewed:
            counts[3] += 200
        counts = counts.tolist()
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        a_packed = torch.randint(0, 256, (total, K // 2), device="xpu", dtype=torch.uint8)
        b_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )
        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu), b_scale_f.to(torch.float8_e8m0fnu),
            m_counts, N, K, num_experts, is_tensor=False
        )
        b = prepack_moe_weights_xe3(b_packed)
        a_deq = _dequantize_e2m1(a_packed) * _expand_k(a_scale_f, K)
        b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, K)
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(torch.bfloat16)
        base = moe_gemm(a_packed, b, a_scale=a_scale, b_scale=b_scale, m_counts=m_counts)
        hints = [dict(decode=True)] if skewed else [dict(num_tokens=t), dict(decode=True)]
        for h in hints:
            out = moe_gemm(a_packed, b, a_scale=a_scale, b_scale=b_scale,
                           m_counts=m_counts, **h)
            torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=8e-2,
                                       msg=lambda m: f"mxfp4 short-K {h}: {m}")
            # The decode hint leaves the mxfp4_down kernels, so only num_tokens keeps base's kernel.
            if "num_tokens" in h:
                assert torch.equal(out, base), h

    @pytest.mark.parametrize(
        "counts,N,K,num_tokens",
        [
            pytest.param([64, 64], 16384, 512, 4294967297, id="hint_past_int32"),
        ],
    )
    def test_mxfp4_down_num_tokens_past_int32(self, counts, N, K, num_tokens):
        """mxfp4 down (K <= N): a num_tokens hint past int32 gives the reference result."""
        torch.manual_seed(K)
        num_experts, total = len(counts), sum(counts)
        m_counts = _counts_tensor(counts)
        a_packed = torch.randint(0, 256, (total, K // 2), device="xpu", dtype=torch.uint8)
        b_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )
        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu), b_scale_f.to(torch.float8_e8m0fnu),
            m_counts, N, K, num_experts, is_tensor=False
        )
        a_deq = _dequantize_e2m1(a_packed) * _expand_k(a_scale_f, K)
        b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, K)
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(torch.bfloat16)
        out = moe_gemm(a_packed, prepack_moe_weights_xe3(b_packed), a_scale=a_scale,
                       b_scale=b_scale, m_counts=m_counts, num_tokens=num_tokens)
        torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=8e-2)


class TestMoeGemmMxFp4KSplit:
    """mxfp4 decode with the K loop split over two subgroup groups: at most 16 rows,
    at most 128 experts, K a multiple of 256 with 32+ K tiles, N a multiple of 128 up
    to 1024. The packed grid runs while the live experts are at most an eighth of the
    experts, the direct grid otherwise; the other cases sit just past a limit and run
    the decode kernel without the split."""

    @pytest.mark.parametrize(
        "counts,N,K",
        [
            pytest.param(
                [0] * 20 + [3] + [0] * 20 + [5] + [0] * 22, 640, 4096, id="packed"
            ),
            pytest.param([1] * 16, 1024, 4096, id="direct"),
            pytest.param([16] + [0] * 7, 256, 8192, id="sixteen_rows"),
            pytest.param([0, 9, 0, 7] + [0] * 124, 128, 4608, id="128_experts"),
            pytest.param([2] * 8 + [1], 640, 4096, id="seventeen_rows"),
            pytest.param([1] * 8, 640, 4224, id="k_not_256"),
            pytest.param([1] * 8, 640, 3840, id="under_32_k_tiles"),
            pytest.param([1] * 8, 1152, 4096, id="n_over_1024"),
            pytest.param([1] * 8, 704, 4096, id="n_not_128"),
        ],
    )
    def test_matches_reference(self, counts, N, K):
        TestMoeGemmMxFp4().test_mxfp4_e2m1(counts, N, K, None)


class TestMoeGemmW4A8:
    """W4A8 (xe3 path): mxfp8 activations x mxfp4 weights. A is
    fp8 e4m3 [T, K], B is e2m1 packed two-per-byte as uint8 [E, N, K/2], both
    with an MX block scale (a_scale [T, K/32], b_scale [E, N, K/32]), output
    bf16. The kernel converts B to e4m3 in registers, so B is prepacked for e4m3
    activations; the plain mxfp4 image would decode to garbage. e2m1 values are
    exact in e4m3 and the scales are powers of two, so the reference is exact
    up to the fp8 rounding of A, the fp32 accumulation order and the bf16
    output."""

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(W4A8_SCOPE_PARAMS["counts,N,K"])
    )
    def test_w4a8(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)

        a_fp8 = (torch.randn(total, K, dtype=torch.float32) * 0.1).to(
            torch.float8_e4m3fn
        )
        a_xpu, a_ref = a_fp8.to("xpu"), a_fp8.float().to("xpu")
        b_packed = torch.randint(
            0, 256, (num_experts, N, K // 2), device="xpu", dtype=torch.uint8
        )
        # Non-unit power-of-two E8M0 block scales: one per 32-K block per row,
        # on the mxfp8 scale grids (MxFp4MxFp8Config).
        a_scale_f = _pow2_scale((total, _k_groups(K))).to("xpu")
        b_scale_f = _pow2_scale((num_experts, N, _k_groups(K))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu),
            b_scale_f.to(torch.float8_e8m0fnu),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
        )

        b_w4a8 = prepack_moe_weights_xe3(b_packed, activation_dtype=torch.float8_e4m3fn)
        out = moe_gemm(
            a_xpu,
            b_w4a8,
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.shape == (total, N), "W4A8 output shape must be [Total_M, N]"
        assert out.dtype == torch.bfloat16, "W4A8 path must output bf16"

        a_deq = a_ref * _expand_k(a_scale_f, K)
        b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, K)
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(
            torch.bfloat16
        )
        # e2m1 B (up to 6) makes the outputs large; same relative tolerance as
        # the mxfp4 test and benchmark_moe_gemm.py --verify.
        _log_accuracy(
            f"w4a8 counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref
        )
        torch.testing.assert_close(
            out.float(),
            ref.float(),
            rtol=3e-2,
            atol=8e-2,
            msg=lambda m: f"w4a8 uniform_m={uniform_m}: {m}",
        )

    def test_mxfp4_image_is_not_the_w4a8_one(self):
        # The canary for the W4A8 bit placement: B packed for e2m1 activations
        # must not pass for the W4A8 kernel.
        torch.manual_seed(0)
        counts, N, K = [8, 3], 128, 128
        m_counts = _counts_tensor(counts)
        a = (torch.randn(sum(counts), K) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = torch.randint(0, 256, (2, N, K // 2), device="xpu", dtype=torch.uint8)
        ones = lambda shape: torch.ones(shape, device="xpu").to(torch.float8_e8m0fnu)  # noqa: E731
        a_scale, b_scale = _pack_moe_scales_xe3(
            ones((sum(counts), K // 32)),
            ones((2, N, K // 32)),
            m_counts,
            N,
            K,
            2,
            is_tensor=False,
        )
        run = lambda w: moe_gemm(
            a,
            w,
            a_scale=a_scale,
            b_scale=b_scale,  # noqa: E731
            m_counts=m_counts,
        )
        good = run(prepack_moe_weights_xe3(b, activation_dtype=torch.float8_e4m3fn))
        wrong = run(prepack_moe_weights_xe3(b))
        assert not torch.allclose(good.float(), wrong.float(), rtol=3e-2, atol=8e-2)


# s4 nibble -> value (two's complement), packed two per byte like e2m1.
_S4_VALUES = torch.tensor(
    [float(v) for v in range(8)] + [float(v) for v in range(-8, 0)]
)


def _dequantize_s4(packed):
    """[..., K/2] uint8 of packed s4 -> [..., K] float32 (exact values)."""
    nibbles = torch.stack((packed & 15, packed >> 4), dim=-1).long()
    return _S4_VALUES.to(packed.device)[nibbles].flatten(-2)


class TestMoeGemmInt4Int8:
    """INT4 x INT8 (xe3 path): int8 activations [T, K] x s4
    weights packed two-per-byte as uint8 [E, N, K/2], with one scale per token
    for A ([T]) and one per expert and output channel for B ([E, N]), float32 or
    float16, output bf16. The K loop is the exact integer product on the int8
    DPAS and the scales are applied once to the accumulator, so the kernel is
    within 1 bf16 ulp of the exact product: the reference is the float64 integer
    product times the power-of-two scales (exact), and the full A and B ranges
    are drawn. B is prepacked for int8 activations; the mxfp4 image is wrong."""

    @staticmethod
    def _inputs(counts, N, K, scale_dtype):
        num_experts, total = len(counts), sum(counts)
        m_counts = _counts_tensor(counts)
        a = torch.randint(-128, 128, (total, K), dtype=torch.int8)
        b_packed = torch.randint(0, 256, (num_experts, N, K // 2), dtype=torch.uint8)
        a_scale_f = _pow2_scale((total, 1))
        b_scale_f = _pow2_scale((num_experts, N, 1))
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(scale_dtype).to("xpu"),
            b_scale_f.to(scale_dtype).to("xpu"),
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            group_k=_XE3_INT4_INT8_GROUP_K,
            group_n=1,
        )
        assert a_scale.dtype == scale_dtype and b_scale.dtype == scale_dtype
        # Exact: |sum| <= 128 * 8 * K < 2^53, scales are powers of two.
        offsets = _offsets_from_counts(counts).tolist()
        b_ref = _dequantize_s4(b_packed).double()
        chunks = [
            (a[offsets[e] : offsets[e + 1]].double() @ b_ref[e].T)
            * a_scale_f[offsets[e] : offsets[e + 1]].double()
            * b_scale_f[e, :, 0].double()
            for e in range(num_experts)
        ]
        ref = torch.cat(chunks).to(torch.bfloat16)
        return a.to("xpu"), b_packed.to("xpu"), a_scale, b_scale, m_counts, ref

    @pytest.mark.parametrize(
        "scale_dtype",
        [torch.float32, torch.float16],
        ids=["fp32_scales", "fp16_scales"],
    )
    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(INT4_INT8_SCOPE_PARAMS["counts,N,K"])
    )
    def test_int4_int8(self, counts, N, K, uniform_m, scale_dtype):
        torch.manual_seed(0)
        a, b_packed, a_scale, b_scale, m_counts, ref = self._inputs(
            counts, N, K, scale_dtype
        )
        out = moe_gemm(
            a,
            prepack_moe_weights_xe3(b_packed, activation_dtype=torch.int8),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.shape == ref.shape, "INT4 x INT8 output shape must be [Total_M, N]"
        assert out.dtype == torch.bfloat16, "INT4 x INT8 path must output bf16"
        _log_accuracy(
            f"int4_int8 counts={counts} N={N} K={K} uniform_m={uniform_m} "
            f"scales={scale_dtype}",
            out,
            ref,
        )
        # Within 1 bf16 ulp of the exact product (an ulp is at most 2^-7 relative).
        torch.testing.assert_close(
            out.float().cpu(),
            ref.float(),
            rtol=2.0**-7,
            atol=0.0,
            msg=lambda m: f"int4_int8 uniform_m={uniform_m}: {m}",
        )

    def test_mxfp4_image_is_not_the_int4_int8_one(self):
        # The canary for the s4 bit placement: B packed with no placement must
        # not pass for the INT4 x INT8 kernel.
        torch.manual_seed(0)
        a, b_packed, a_scale, b_scale, m_counts, ref = self._inputs(
            [8, 3], 128, 128, torch.float32
        )
        wrong = moe_gemm(
            a,
            prepack_moe_weights_xe3(b_packed),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
        )
        assert not torch.allclose(
            wrong.float().cpu(), ref.float(), rtol=3e-2, atol=8e-2
        )

    def test_rejects_mixed_scale_dtypes(self):
        torch.manual_seed(0)
        a, b_packed, a_scale, b_scale, m_counts, _ = self._inputs(
            [8, 3], 128, 128, torch.float32
        )
        with pytest.raises(RuntimeError, match="int4_int8_moe expects packed"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b_packed, activation_dtype=torch.int8),
                a_scale=a_scale.half(),
                b_scale=b_scale,
                m_counts=m_counts,
            )


class TestMoeGemmFp8Block:
    """fp8 e4m3 128x128 block-scaled (xe3 path, DeepSeek-style,
    weight_block_size=[128, 128]): A and B are fp8, dequantized by an FP32 scale
    per 128 K-elements per token for A (a_scale [T, K/128]) and per 128x128 block
    for B (b_scale [E, N/128, K/128]), output bf16. Non-unit power-of-two scales
    keep the dequantized reference exact, leaving only the fp8 rounding error."""

    @staticmethod
    def _quantize_e4m3(x_f32):
        x_fp8 = x_f32.to(torch.float8_e4m3fn)
        return x_fp8.to("xpu"), x_fp8.float().to("xpu")

    @pytest.mark.parametrize(
        "counts,N,K,uniform_m", _case_params(FP8_BLOCK_SCOPE_PARAMS["counts,N,K"])
    )
    def test_fp8_block_e4m3(self, counts, N, K, uniform_m):
        torch.manual_seed(0)
        num_experts = len(counts)
        total = sum(counts)
        m_counts = _counts_tensor(counts)
        g = _XE3_FP8_BLOCK_GROUP
        k_groups = (K + g - 1) // g
        n_groups = (N + g - 1) // g

        a_f32 = torch.randn(total, K, dtype=torch.float32) * 0.1
        b_f32 = torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1
        a_xpu, a_ref = self._quantize_e4m3(a_f32)
        b_xpu, b_ref = self._quantize_e4m3(b_f32)

        # fp8_block takes its logical FP32 scales unpacked; pack returns them as is.
        a_scale_f = _pow2_scale((total, k_groups)).to("xpu")
        b_scale_f = _pow2_scale((num_experts, n_groups, k_groups)).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f,
            b_scale_f,
            m_counts,
            N,
            K,
            num_experts,
            is_tensor=False,
            group_k=g,
            group_n=g,
        )
        assert torch.equal(a_scale, a_scale_f) and torch.equal(b_scale, b_scale_f)

        out = moe_gemm(
            a_xpu,
            prepack_moe_weights_xe3(b_xpu),
            a_scale=a_scale_f,
            b_scale=b_scale_f,
            m_counts=m_counts,
            uniform_m=uniform_m,
        )
        assert out.dtype == torch.bfloat16, "fp8_block path must output bf16"

        a_deq = a_ref * a_scale_f.repeat_interleave(g, dim=1)[:, :K]
        b_deq = (
            b_ref
            * b_scale_f.repeat_interleave(g, dim=1)[:, :N].repeat_interleave(g, dim=2)[
                :, :, :K
            ]
        )
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(
            torch.bfloat16
        )
        _log_accuracy(
            f"fp8_block counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref
        )
        ref = _ref_gemm_loop(
            a_deq, b_deq, _offsets_from_counts(counts)
        ).to(torch.bfloat16)
        _log_accuracy(f"fp8_block counts={counts} N={N} K={K} uniform_m={uniform_m}", out, ref)
        _validate_output(out, ref, "fp8_block_e4m3")

    @pytest.mark.parametrize(
        "case,match",
        [
            ("a_rows", r"a_scale must be float32 \[total_m, ceil\(K/128\)\] = \[24, 2\]"),
            ("a_k_groups", r"a_scale must be float32 \[total_m, ceil\(K/128\)\]"),
            ("a_padded_1d", r"a_scale must be float32 \[total_m, ceil\(K/128\)\]"),
            ("b_shape", r"b_scale must be float32 \[num_experts, ceil\(N/128\), ceil\(K/128\)\] = \[2, 3, 2\]"),
            ("b_non_contiguous", r"b_scale must be float32 .* and contiguous"),
            ("a_non_contiguous", r"a_scale must be float32 .* and contiguous"),
            ("a_on_cpu", "fp8_block: a_scale and b_scale must be on A's XPU device"),
            ("b_on_cpu", "fp8_block: a_scale and b_scale must be on A's XPU device"),
        ],
        ids=lambda v: v if v.isidentifier() else "",
    )
    def test_fp8_block_rejects_bad_scales(self, case, match):
        counts, N, K = [16, 8], 384, 256
        a = torch.zeros(sum(counts), K, device="xpu").to(torch.float8_e4m3fn)
        b = prepack_moe_weights_xe3(
            torch.zeros(len(counts), N, K, device="xpu").to(torch.float8_e4m3fn)
        )
        a_scale = torch.ones(24, 2, device="xpu", dtype=torch.float32)
        b_scale = torch.ones(2, 3, 2, device="xpu", dtype=torch.float32)
        if case == "a_rows":
            a_scale = torch.ones(23, 2, device="xpu", dtype=torch.float32)
        elif case == "a_k_groups":
            a_scale = torch.ones(24, 3, device="xpu", dtype=torch.float32)
        elif case == "a_padded_1d":  # a padded surface (flat), the old layout
            a_scale = torch.ones(64, device="xpu", dtype=torch.float32)
        elif case == "b_shape":
            b_scale = torch.ones(2, 4, 2, device="xpu", dtype=torch.float32)
        elif case == "b_non_contiguous":
            b_scale = torch.ones(2, 2, 3, device="xpu", dtype=torch.float32).transpose(1, 2)
        elif case == "a_non_contiguous":
            a_scale = torch.ones(2, 24, device="xpu", dtype=torch.float32).t()
        elif case == "a_on_cpu":
            a_scale = a_scale.cpu()
        elif case == "b_on_cpu":
            b_scale = b_scale.cpu()
        with pytest.raises(RuntimeError, match=match):
            moe_gemm(a, b, a_scale=a_scale, b_scale=b_scale, m_counts=_counts_tensor(counts))


class TestMoeGemmPrepackedB:
    """The kernel reads B in the prepacked register-image layout. A plain
    [E, N, K] weight passes every shape check and is read as if packed, so it
    must NOT match the reference: this canary fails if the Python
    packer and the kernel's MOE_PREPACKED_B_LOAD_* gates ever disagree, in
    either direction, which no other symptom would reveal."""

    def test_plain_b_is_not_accepted_silently(self):
        torch.manual_seed(0)
        counts, n, k = [8, 3], 128, 128
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(len(counts), n, k, device="xpu", dtype=torch.bfloat16) * 0.1
        m_counts = _counts_tensor(counts)
        ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))

        packed = moe_gemm(a, prepack_moe_weights_xe3(b), m_counts=m_counts)
        _validate_output(packed, ref, "bf16 prepacked B")

        plain = moe_gemm(a, b, m_counts=m_counts)
        assert (plain.float() - ref.float()).abs().max().item() > 3e-2, (
            "plain-layout B matched the reference: the kernel reads B in the "
            "plain layout while deepklox prepacks it (MOE_PREPACKED_B_LOAD_* "
            "gate mismatch between the host packer and the kernel)"
        )

    def test_rejects_non_contiguous_b(self):
        # A transposed plain-layout B (`w_kn.transpose(1, 2)`) is rejected
        # instead of being copied and mis-read as prepacked.
        counts, n, k = [8, 3], 128, 128
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16)
        w_kn = torch.randn(len(counts), k, n, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="prepacked"):
            moe_gemm(a, w_kn.transpose(1, 2), m_counts=_counts_tensor(counts))


class TestMoeGemmUniformHint:
    """The uniform_m hint is checked against the row total (the counts stay on
    the device), so an inconsistent hint is rejected instead of launching a
    uniform-M kernel on dynamic-M data."""

    def test_rejects_inconsistent_uniform_m(self):
        counts = [8, 3]
        a = torch.randn(sum(counts), 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(len(counts), 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="uniform_m"):
            moe_gemm(a, b, m_counts=_counts_tensor(counts), uniform_m=8)

    def test_rejects_negative_uniform_m(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(1, 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="uniform_m"):
            moe_gemm(a, b, m_counts=_counts_tensor([8]), uniform_m=-1)

    def test_validate_catches_hint_matching_only_the_row_total(self, monkeypatch):
        # [5, 11] with uniform_m=8 passes the row-total check (16 == 2 * 8) and
        # would run the uniform kernel on dynamic-M data; DEEPKLOX_MOE_VALIDATE
        # reads the counts back and rejects it.
        counts = [5, 11]
        a = torch.randn(sum(counts), 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(len(counts), 128, 128, device="xpu", dtype=torch.bfloat16)
        monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
        with pytest.raises(RuntimeError, match=r"m_counts\[0\] = 5"):
            moe_gemm(a, b, m_counts=_counts_tensor(counts), uniform_m=8)

    def test_validate_catches_counts_not_summing_to_rows(self, monkeypatch):
        a = torch.randn(16, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(2, 128, 128, device="xpu", dtype=torch.bfloat16)
        monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
        with pytest.raises(RuntimeError, match="sum to 20"):
            moe_gemm(a, b, m_counts=_counts_tensor([12, 8]))

    def test_validate_catches_negative_count(self, monkeypatch):
        # [-1, 17] sums to 16 (matching A's rows), so only the per-element
        # non-negativity check catches this, not the row-total check above.
        a = torch.randn(16, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(2, 128, 128, device="xpu", dtype=torch.bfloat16)
        monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
        with pytest.raises(RuntimeError, match=r"m_counts\[0\] = -1 < 0"):
            moe_gemm(a, b, m_counts=_counts_tensor([-1, 17]))

    def test_validate_catches_count_above_rows(self, monkeypatch):
        # [17, -1] sums to 16 (matching A's rows) and its first count is not
        # negative, so only the per-count bound against A's rows catches it.
        a = torch.randn(16, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(2, 128, 128, device="xpu", dtype=torch.bfloat16)
        monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")
        with pytest.raises(
            RuntimeError, match=r"m_counts\[0\] = 17 exceeds A's 16 rows"
        ):
            moe_gemm(a, b, m_counts=_counts_tensor([17, -1]))


class TestMoeGemmValidation:
    """Inputs the kernels would otherwise mis-read silently are rejected."""

    def _bf16(self, counts=(8, 3), n=128, k=128):
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(len(counts), n, k, device="xpu", dtype=torch.bfloat16)
        return a, b, _counts_tensor(list(counts))

    def test_rejects_non_bf16_out(self):
        a, b, m = self._bf16()
        out = torch.empty(a.shape[0], 128, device="xpu", dtype=torch.float32)
        with pytest.raises(RuntimeError, match="writes bf16"):
            moe_gemm(a, b, m_counts=m, out=out)

    def test_rejects_non_contiguous_out(self):
        a, b, m = self._bf16()
        out = torch.empty(128, a.shape[0], device="xpu", dtype=torch.bfloat16).T
        with pytest.raises(RuntimeError, match="contiguous"):
            moe_gemm(a, b, m_counts=m, out=out)

    @pytest.mark.parametrize("which", ["a", "b"])
    def test_rejects_wrongly_sized_scale_surface(self, which):
        counts, n, k = [8, 3], 128, 128
        total, e = sum(counts), len(counts)
        a = (torch.randn(total, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = (torch.randn(e, n, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        m_counts = _counts_tensor(counts)
        sa, sb = _pack_moe_scales_xe3(
            _pow2_scale((total, k // 32)).to("xpu").to(torch.float8_e8m0fnu),
            _pow2_scale((e, n, k // 32)).to("xpu").to(torch.float8_e8m0fnu),
            m_counts,
            n,
            k,
            e,
            is_tensor=False,
        )
        if which == "a":
            sa = sa[..., : sa.shape[-1] - 1].contiguous()  # not a whole 64-byte block
        else:
            sb = sb[: sb.numel() - 1].contiguous()
        with pytest.raises(RuntimeError, match=f"{which}_scale has"):
            moe_gemm(a, b, a_scale=sa, b_scale=sb, m_counts=m_counts)

    def test_rejects_mx_surface_flattened_to_tensor_rank(self):
        # A 1D A surface selects the tensor-scale kernel; an MX-packed surface
        # flattened to 1D has the wrong geometry for it and is rejected.
        counts, n, k = [8, 3], 128, 256
        total, e = sum(counts), len(counts)
        a = (torch.randn(total, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = (torch.randn(e, n, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        m_counts = _counts_tensor(counts)
        sa, sb = _pack_moe_scales_xe3(
            _pow2_scale((total, k // 32)).to("xpu").to(torch.float8_e8m0fnu),
            _pow2_scale((e, n, k // 32)).to("xpu").to(torch.float8_e8m0fnu),
            m_counts,
            n,
            k,
            e,
            is_tensor=False,
        )
        with pytest.raises(RuntimeError, match="fp8_tensor_moe"):
            moe_gemm(a, b, a_scale=sa.reshape(-1), b_scale=sb, m_counts=m_counts)


class TestMoeGemmBias:
    """The [E, N] bias (sglang's fused_experts semantics), fp32, bf16 or fp16.
    Every dtype runs with a bias in tests/test_moe_gemm_sanity.py, which also
    checks that a 16-bit bias matches the same values in fp32 exactly; this
    checks the argument handling."""

    def _bf16(self, counts=(8, 3), n=128, k=128):
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(len(counts), n, k, device="xpu", dtype=torch.bfloat16) * 0.1
        return a, b, _counts_tensor(list(counts))

    @pytest.mark.parametrize(
        "bias_dtype",
        [torch.float32, torch.bfloat16, torch.float16],
        ids=["fp32", "bf16", "fp16"],
    )
    @pytest.mark.parametrize("uniform_m", [None, 8])
    def test_bf16_matches_reference(self, uniform_m, bias_dtype):
        torch.manual_seed(0)
        counts = (8, 8) if uniform_m else (8, 3)
        a, b, m = self._bf16(counts)
        bias = torch.randn(2, 128, device="xpu").to(bias_dtype)
        out = moe_gemm(
            a, prepack_moe_weights_xe3(b), m_counts=m, bias=bias, uniform_m=uniform_m
        )
        ref = _ref_gemm_loop(a, b, _offsets_from_counts(list(counts)), bias=bias)
        _validate_output(out, ref, f"bf16, {bias_dtype} bias")

    @pytest.mark.parametrize("uniform_m", [None, 8])
    def test_bias_added_before_the_rounding(self, uniform_m):
        # Every output is the fp32 dot product 257 (127 * 2 + 3, exact in bf16 and fp32)
        # plus the bias -256: 1 when the bias is added before the bf16 rounding, 0 when the
        # product is rounded first (257 rounds to 256 in bf16).
        counts = (8, 8) if uniform_m else (8, 3)
        n, k = 128, 128
        a = torch.ones(sum(counts), k, device="xpu", dtype=torch.bfloat16)
        b = torch.full((len(counts), n, k), 2.0, device="xpu", dtype=torch.bfloat16)
        b[:, :, 0] = 3.0
        bias = torch.full((len(counts), n), -256.0, device="xpu")
        out = moe_gemm(
            a,
            prepack_moe_weights_xe3(b),
            m_counts=_counts_tensor(list(counts)),
            bias=bias,
            uniform_m=uniform_m,
        )
        assert torch.equal(out, torch.ones_like(out)), (
            f"expected every output 1, got values {out.unique().tolist()}"
        )

    @pytest.mark.parametrize("uniform_m", [None, 8])
    def test_mxfp8_bias_added_before_the_rounding(self, uniform_m):
        # The scaled kernels add the bias inside the bf16 conversion of the D store
        # (moe_store_acc_ring). Every output is the fp32 dot product 513 (255 * 2 + 3, unit
        # MX scales: exact in e4m3, E8M0 and fp32) plus the bias -512: 1 when the bias is added
        # before the bf16 rounding, 0 when the product is rounded first (513 rounds to 512).
        counts = (8, 8) if uniform_m else (8, 3)
        n, k, e = 256, 256, len(counts)
        m_counts = _counts_tensor(list(counts))
        a = torch.ones(sum(counts), k, device="xpu").to(torch.float8_e4m3fn)
        b = torch.full((e, n, k), 2.0, device="xpu")
        b[:, :, 0] = 3.0
        b = b.to(torch.float8_e4m3fn)
        a_scale = torch.ones(sum(counts), _k_groups(k), device="xpu").to(
            torch.float8_e8m0fnu
        )
        b_scale = torch.ones(e, n, _k_groups(k), device="xpu").to(torch.float8_e8m0fnu)
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale, b_scale, m_counts, n, k, e, is_tensor=False
        )
        bias = torch.full((e, n), -512.0, device="xpu")
        out = moe_gemm(
            a,
            prepack_moe_weights_xe3(b),
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            bias=bias,
            uniform_m=uniform_m,
        )
        assert torch.equal(out, torch.ones_like(out)), (
            f"expected every output 1, got values {out.unique().tolist()}"
        )

    @staticmethod
    def _scaled_inputs(dtype, counts, n, k):
        """moe_gemm's A, prepacked B and scales for dtype, and the dequantized A and B of the
        reference (exact: power-of-two scales over fp8 / e2m1 / integer values)."""
        e, total = len(counts), sum(counts)
        m_counts = _counts_tensor(list(counts))
        e8m0 = torch.float8_e8m0fnu
        if dtype in ("mxfp8", "fp8_tensor", "fp8_block"):
            quantize = TestMoeGemmMxFp8._quantize_e4m3
            a_xpu, a_ref = quantize(torch.randn(total, k) * 0.1)
            b_xpu, b_ref = quantize(torch.randn(e, n, k) * 0.1)
            weights = prepack_moe_weights_xe3(b_xpu)
            if dtype == "mxfp8":
                a_scale_f = _pow2_scale((total, _k_groups(k))).to("xpu")
                b_scale_f = _pow2_scale((e, n, _k_groups(k))).to("xpu")
                a_deq, b_deq = a_ref * _expand_k(a_scale_f, k), b_ref * _expand_k(b_scale_f, k)
                a_scale, b_scale = _pack_moe_scales_xe3(
                    a_scale_f.to(e8m0), b_scale_f.to(e8m0), m_counts, n, k, e, is_tensor=False)
            elif dtype == "fp8_tensor":
                a_scale_f = _pow2_scale((total,)).to("xpu")
                b_scale_f = _pow2_scale((e,)).to("xpu")
                a_deq, b_deq = a_ref * a_scale_f[:, None], b_ref * b_scale_f[:, None, None]
                a_scale, b_scale = _pack_moe_scales_xe3(
                    a_scale_f.to(e8m0), b_scale_f.to(e8m0), m_counts, n, k, e, is_tensor=True)
            else:  # fp8_block
                g = _XE3_FP8_BLOCK_GROUP
                a_scale_f = _pow2_scale((total, _k_groups(k, g))).to("xpu")
                b_scale_f = _pow2_scale((e, _k_groups(n, g), _k_groups(k, g))).to("xpu")
                a_deq = a_ref * _expand_k(a_scale_f, k, g)
                b_deq = b_ref * b_scale_f.repeat_interleave(g, dim=1)[:, :n].repeat_interleave(
                    g, dim=2)[:, :, :k]
                a_scale, b_scale = _pack_moe_scales_xe3(
                    a_scale_f, b_scale_f, m_counts, n, k, e, is_tensor=False, group_k=g,
                    group_n=g)
        elif dtype == "w4a8":
            a_fp8 = (torch.randn(total, k) * 0.1).to(torch.float8_e4m3fn)
            a_xpu = a_fp8.to("xpu")
            b_packed = torch.randint(
                0, 256, (e, n, k // 2), device="xpu", dtype=torch.uint8
            )
            weights = prepack_moe_weights_xe3(
                b_packed, activation_dtype=torch.float8_e4m3fn
            )
            a_scale_f = _pow2_scale((total, _k_groups(k))).to("xpu")
            b_scale_f = _pow2_scale((e, n, _k_groups(k))).to("xpu")
            a_deq = a_fp8.float().to("xpu") * _expand_k(a_scale_f, k)
            b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, k)
            a_scale, b_scale = _pack_moe_scales_xe3(
                a_scale_f.to(e8m0),
                b_scale_f.to(e8m0),
                m_counts,
                n,
                k,
                e,
                is_tensor=False,
            )
        else:  # int4_int8: |A B| <= 128 * 8 * K, exact in fp32
            a = torch.randint(-128, 128, (total, k), dtype=torch.int8)
            b_packed = torch.randint(0, 256, (e, n, k // 2), dtype=torch.uint8)
            a_xpu = a.to("xpu")
            weights = prepack_moe_weights_xe3(
                b_packed.to("xpu"), activation_dtype=torch.int8
            )
            a_scale_f = _pow2_scale((total, 1))
            b_scale_f = _pow2_scale((e, n, 1))
            a_deq = (a.float() * a_scale_f).to("xpu")
            b_deq = (_dequantize_s4(b_packed) * b_scale_f).to("xpu")
            a_scale, b_scale = _pack_moe_scales_xe3(
                a_scale_f.to("xpu"),
                b_scale_f.to("xpu"),
                m_counts,
                n,
                k,
                e,
                is_tensor=False,
                group_k=_XE3_INT4_INT8_GROUP_K,
                group_n=1,
            )
        return a_xpu, weights, a_scale, b_scale, m_counts, a_deq, b_deq

    @pytest.mark.parametrize("dtype", ["mxfp8", "fp8_tensor", "fp8_block", "w4a8", "int4_int8",
                                       "fp8_tensor_fp32"])
    @pytest.mark.parametrize(
        "counts,uniform_m",
        [((17, 160), None), ((8, 8), 8), ((160, 160), 160)],
        ids=["dynamic", "uniform_tiny", "uniform_normal"],
    )
    def test_scaled_bias_partial_n_tile(self, dtype, counts, uniform_m):
        # N = 288 = 256 + 32: the last N tile is partial for every N tile width. The scaled
        # kernels add the bias in three places: the ring store (mxfp8, fp8_tensor, fp8_block),
        # after the INT4 x INT8 rescale, and in the W4A8 pass that folds in the accumulator
        # scale. The bias is random per (expert, column) at the product's own spread, so a
        # shifted bias column, a bias dropped past the last full tile or another expert's
        # bias row is far beyond the tolerance.
        torch.manual_seed(0)
        n, k, e = 288, 256, len(counts)
        if dtype == "fp8_tensor_fp32":
            bias = torch.randn(e, n, device="xpu")
            out, ref = TestMoeGemmFp8TensorFp32._run(list(counts), n, k, uniform_m, bias=bias)
            check = TestMoeGemmFp8TensorFp32._check
            _log_accuracy(f"{dtype} bias counts={counts} N={n} K={k} uniform_m={uniform_m}",
                          out, ref)
            check(out[:, 256:], ref[:, 256:], f"{dtype} bias, last N tile")
            check(out, ref, f"{dtype} bias")
            return
        a, weights, a_scale, b_scale, m_counts, a_deq, b_deq = self._scaled_inputs(
            dtype, counts, n, k
        )
        offsets = _offsets_from_counts(list(counts))
        spread = _ref_gemm_loop(a_deq, b_deq, offsets).std().item()
        bias = torch.randn(e, n, device="xpu") * spread
        out = moe_gemm(
            a,
            weights,
            a_scale=a_scale,
            b_scale=b_scale,
            m_counts=m_counts,
            bias=bias,
            uniform_m=uniform_m,
        )
        ref = _ref_gemm_loop(a_deq, b_deq, offsets, bias=bias)
        name = f"{dtype} bias counts={counts} uniform_m={uniform_m}"
        _log_accuracy(f"{name} N={n} K={k}", out, ref.to(torch.bfloat16))
        check = lambda o, r, what: torch.testing.assert_close(  # noqa: E731
            o.float(),
            r,
            rtol=3e-2,
            atol=3e-2 * spread,
            msg=lambda m: f"{name}, {what}: {m}",
        )
        check(out[:, 256:], ref[:, 256:], "last N tile")
        check(out, ref, "whole output")

    @pytest.mark.parametrize(
        "make,match",
        [
            (
                lambda: torch.zeros(2, 128, device="xpu", dtype=torch.int32),
                "float32, bfloat16 or float16",
            ),
            (lambda: torch.zeros(3, 128, device="xpu"), r"\[num_experts, N\]"),
            (lambda: torch.zeros(128, 2, device="xpu").T, r"\[num_experts, N\]"),
            (lambda: torch.zeros(2, 128), "device"),
        ],
        ids=["int32", "wrong_experts", "non_contiguous", "on_cpu"],
    )
    def test_rejects_bad_bias(self, make, match):
        a, b, m = self._bf16()
        with pytest.raises(RuntimeError, match=match):
            moe_gemm(a, prepack_moe_weights_xe3(b), m_counts=m, bias=make())


class TestMoeGemmDecodeBias:
    """The fp32 [E, N] bias on the decode kernels of every decode dtype (xe_moe_gemm_decode.hpp), on the
    _DECODE shapes: N 320 ends in a partial N tile of both decode tile widths (128, 256).
    Every output is exact: A = 1 and B = 1 on K columns 0 and 1 (dot product 2), an A
    scale of 2 and an integer bias that varies with expert and column, so out = 4 + bias
    in bf16; a missing, shifted or wrong-expert bias row fails. The profiler checks that
    a decode kernel ran."""

    @staticmethod
    def _operands(dtype, counts, n, k):
        e, total = len(counts), sum(counts)
        m_counts = _counts_tensor(list(counts))
        e8m0 = torch.float8_e8m0fnu
        activation = {"mxfp4_mxfp8": torch.float8_e4m3fn, "int4_int8": torch.int8}.get(dtype)
        if dtype in ("mxfp4", "mxfp4_mxfp8", "int4_int8"):
            one = 0x11 if dtype == "int4_int8" else 0x22   # s4 / e2m1 1 in both nibbles
            if dtype == "mxfp4":
                a = torch.full((total, k // 2), one, device="xpu", dtype=torch.uint8)
            else:
                a = torch.ones(total, k, device="xpu").to(activation)
            b = torch.zeros(e, n, k // 2, device="xpu", dtype=torch.uint8)
            b[:, :, 0] = one   # 1 at K 0 and 1
        else:
            elem = torch.bfloat16 if dtype == "bf16" else torch.float8_e4m3fn
            b = torch.zeros(e, n, k, device="xpu")
            b[:, :, :2] = 1.0
            a, b = torch.ones(total, k, device="xpu").to(elem), b.to(elem)
        scales = {}
        if dtype == "bf16":
            a = a * 2   # no scales: the A scale folded into A
        else:
            tensor = dtype == "fp8_tensor"
            groups = {}
            if dtype == "fp8_block":
                g = _XE3_FP8_BLOCK_GROUP
                groups = dict(group_k=g, group_n=g)
                a_shape, b_shape = (total, -(-k // g)), (e, -(-n // g), -(-k // g))
            elif dtype == "int4_int8":
                groups = dict(group_k=_XE3_INT4_INT8_GROUP_K, group_n=1)
                a_shape, b_shape = (total, 1), (e, n, 1)
            elif tensor:
                a_shape, b_shape = (total,), (e,)
            else:
                a_shape, b_shape = (total, _k_groups(k)), (e, n, _k_groups(k))
            a_scale = torch.full(a_shape, 2.0, device="xpu")
            b_scale = torch.ones(b_shape, device="xpu")
            if dtype not in ("fp8_block", "int4_int8"):   # those two take fp32 scales
                a_scale, b_scale = a_scale.to(e8m0), b_scale.to(e8m0)
            scales["a_scale"], scales["b_scale"] = _pack_moe_scales_xe3(
                a_scale, b_scale, m_counts, n, k, e, is_tensor=tensor, **groups)
        return a, prepack_moe_weights_xe3(b, activation_dtype=activation), m_counts, scales

    @pytest.mark.parametrize(
        "dtype", ["bf16", "fp8_tensor", "mxfp8", "mxfp4", "fp8_block", "mxfp4_mxfp8", "int4_int8"]
    )
    @pytest.mark.parametrize("counts,N,K", _scope_params("test_exact_bias")["counts,N,K"])
    def test_exact_bias(self, dtype, counts, N, K):
        from torch.profiler import ProfilerActivity, profile

        a, b, m_counts, scales = self._operands(dtype, counts, N, K)
        experts = torch.arange(len(counts), device="xpu")[:, None]
        columns = torch.arange(N, device="xpu")[None, :]
        bias = ((experts * 31 + columns * 7) % 255 - 127).float()
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            out = moe_gemm(a, b, m_counts=m_counts, bias=bias, **scales)
            torch.xpu.synchronize()
        names = {ev.name for ev in prof.events()
                 if ev.device_type == torch.autograd.DeviceType.XPU}
        assert any("MoeDecodeKernelName" in name for name in names), (
            f"{dtype} counts={counts} N={N} K={K}: no decode kernel ran: {sorted(names)[:4]}")
        ref = (4.0 + torch.repeat_interleave(bias, m_counts, dim=0)).to(torch.bfloat16)
        bad = (out != ref).nonzero()
        assert bad.numel() == 0, (
            f"{dtype} counts={counts} N={N} K={K}: {bad.size(0)} wrong outputs, first "
            f"(row, col) {bad[0].tolist()}: {out[tuple(bad[0])].item()} vs "
            f"{ref[tuple(bad[0])].item()}")


class TestMoeGemmMxFp4DownOverrides:
    """An mxfp4 down call (no activation, no bias) runs the mxfp4_down kernels, except
    with a probing option, the decode hint or a uniform-M hint set: then the main path
    runs. The profiler shows which kernels ran."""

    @pytest.mark.parametrize(
        "override",
        [None, dict(mid_tiling=MidTiling.FORCE_ON), dict(mid_tiling=MidTiling.FORCE_OFF),
         dict(memory_config=MemoryConfig.SMALL), dict(decode=False), dict(uniform_m=104)],
        ids=["auto", "force_mid", "force_no_mid", "small_memory", "decode_hint", "uniform_hint"],
    )
    def test_override_leaves_mxfp4_down(self, override):
        from torch.profiler import ProfilerActivity, profile

        torch.manual_seed(0)
        counts, n, k = ([104, 104] if "uniform_m" in (override or {}) else [200, 8]), 256, 256
        total, e = sum(counts), len(counts)
        m_counts = _counts_tensor(counts)
        a_packed = torch.randint(0, 256, (total, k // 2), device="xpu", dtype=torch.uint8)
        b_packed = torch.randint(0, 256, (e, n, k // 2), device="xpu", dtype=torch.uint8)
        a_scale_f = _pow2_scale((total, _k_groups(k))).to("xpu")
        b_scale_f = _pow2_scale((e, n, _k_groups(k))).to("xpu")
        a_scale, b_scale = _pack_moe_scales_xe3(
            a_scale_f.to(torch.float8_e8m0fnu), b_scale_f.to(torch.float8_e8m0fnu),
            m_counts, n, k, e, is_tensor=False)
        b = prepack_moe_weights_xe3(b_packed)
        with profile(activities=[ProfilerActivity.XPU]) as prof:
            out = _moe_gemm_probe(a_packed, b, a_scale, b_scale, m_counts=m_counts,
                                  **(override or {}))
            torch.xpu.synchronize()
        names = {ev.name for ev in prof.events()
                 if ev.device_type == torch.autograd.DeviceType.XPU}
        on_down = any("mxfp4_down" in name for name in names)
        assert on_down == (override is None), (
            f"{override}: mxfp4_down ran={on_down}: {sorted(names)[:4]}")
        a_deq = _dequantize_e2m1(a_packed) * _expand_k(a_scale_f, k)
        b_deq = _dequantize_e2m1(b_packed) * _expand_k(b_scale_f, k)
        ref = _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts)).to(torch.bfloat16)
        torch.testing.assert_close(out.float(), ref.float(), rtol=3e-2, atol=8e-2,
                                   msg=lambda m: f"mxfp4 {override}: {m}")


class TestMoeGemmTileOverrides:
    """MidTiling.FORCE_ON / FORCE_OFF (the sycl-tla .in tile overrides) change
    the kernel path, never the result. [200, 8] puts one expert in the mid M
    range (tiny < 128 <= mid) so both matter. Probed through
    _moe_gemm_probe, not the production moe_gemm entry point."""

    @pytest.mark.parametrize(
        "mid_tiling",
        [MidTiling.FORCE_ON, MidTiling.FORCE_OFF],
        ids=["force_on", "force_off"],
    )
    @pytest.mark.parametrize(
        "counts,uniform_m",
        [([200, 8], None), ([8, 8], 8)],
        ids=["dynamic", "uniform_hint"],
    )
    def test_bf16_overrides_match_reference(self, mid_tiling, counts, uniform_m):
        torch.manual_seed(0)
        n, k = 128, 128
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16) * 0.1
        b = torch.randn(len(counts), n, k, device="xpu", dtype=torch.bfloat16) * 0.1
        out = _moe_gemm_probe(
            a,
            prepack_moe_weights_xe3(b),
            m_counts=_counts_tensor(counts),
            uniform_m=uniform_m,
            mid_tiling=mid_tiling,
        )
        ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))
        _validate_output(out, ref, f"bf16 {mid_tiling.name}")


# =============================================================================
# Low-level input validation: one negative test per TORCH_CHECK / ValueError
# branch in csrc/grouped_gemm/grouped_gemm.cpp (moe_gemm, moe_prepack_b), the
# dtype dispatch in csrc/grouped_gemm/xe_3/grouped_gemm_xe3_interface.hpp, the
# Python-level checks in deepklox/moe_gemm_interface.py, and every ValueError
# in deepklox/moe_scales.py's pack_moe_scales_xe3 (prepack_moe_weights_xe3's
# own checks are covered by tests/test_moe_weights.py, not duplicated here).
#
# deepklox.moe_gemm derives N, K, num_experts and every shape check from the
# tensors it is handed, so most of grouped_gemm.cpp's checks (int32-range
# scalars in particular) are unreachable through it; those go straight at
# deepklox._C.moe_gemm / deepklox._C.moe_prepack_b instead. An int32-range
# dimension is tested with an expand()ed view (same storage, no allocation),
# never a real multi-gigabyte tensor.
# =============================================================================

_BLOCK2D_MAX = 2**24  # block-2D copy width (bytes) / height (rows) limit


class TestMoeGemmDirectChecks:
    """One test per TORCH_CHECK in grouped_gemm.cpp's moe_gemm, called
    through deepklox._C.moe_gemm directly so N, K, num_experts and the
    tensor shapes can be set independently of each other."""

    @staticmethod
    def _call(a, b, out, m_counts, n, k, num_experts, uniform_m=-1,
               mid_tiling=0, memory_config=0, a_scale=None, b_scale=None, bias=None,
               num_tokens=-1, decode=-1):
        return _C.moe_gemm(a, b, a_scale, b_scale, bias, out, m_counts, n, k,
                            num_experts, uniform_m, mid_tiling, memory_config, 0,
                            num_tokens, decode)

    @staticmethod
    def _inputs(counts=(8,), n=32, k=16):
        num_experts = len(counts)
        total = sum(counts)
        a = torch.randn(total, k, device="xpu", dtype=torch.bfloat16) * 0.1
        b = prepack_moe_weights_xe3(
            torch.randn(num_experts, n, k, device="xpu", dtype=torch.bfloat16) * 0.1
        )
        out = torch.empty(total, n, device="xpu", dtype=torch.bfloat16)
        m_counts = _counts_tensor(list(counts))
        return a, b, out, m_counts, num_experts

    def test_baseline_succeeds(self):
        # The shared setup every test below mutates one field of; if this
        # fails, every negative test here is meaningless.
        a, b, out, m_counts, num_experts = self._inputs()
        self._call(a, b, out, m_counts, 32, 16, num_experts)

    def test_rejects_cpu_a(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="A must be an XPU tensor"):
            self._call(a.cpu(), b, out, m_counts, 16, 16, num_experts)

    def test_rejects_b_on_a_different_device(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="B must be on A's device"):
            self._call(a, b.cpu(), out, m_counts, 16, 16, num_experts)

    def test_rejects_3d_a(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="A must be 2D"):
            self._call(a.unsqueeze(0), b, out, m_counts, 16, 16, num_experts)

    def test_rejects_2d_b(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="B must be 3D"):
            self._call(a, b[0], out, m_counts, 16, 16, num_experts)

    def test_rejects_3d_output(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="output must be 2D"):
            self._call(a, b, out.unsqueeze(0), m_counts, 16, 16, num_experts)

    def test_rejects_output_on_a_different_device(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="output must be on A's device"):
            self._call(a, b, out.cpu(), m_counts, 16, 16, num_experts)

    # output.is_contiguous() is covered by
    # TestMoeGemmValidation.test_rejects_non_contiguous_out through the
    # public moe_gemm(), not repeated here.

    @pytest.mark.parametrize("n,k", [(0, 16), (16, 0)], ids=["n_zero", "k_zero"])
    def test_rejects_non_positive_n_or_k(self, n, k):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="N and K must be positive"):
            self._call(a, b, out, m_counts, n, k, num_experts)

    @pytest.mark.parametrize(
        "n,k", [(2**31, 16), (16, 2**31)], ids=["n_above_int32", "k_above_int32"]
    )
    def test_rejects_n_or_k_above_int32(self, n, k):
        # N and K are plain scalars here, independent of any tensor's real
        # shape, so this never allocates anything huge.
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="N and K must be positive"):
            self._call(a, b, out, m_counts, n, k, num_experts)

    def test_rejects_non_positive_num_experts(self):
        a, b, out, m_counts, _ = self._inputs()
        with pytest.raises(RuntimeError, match="num_experts must be a positive"):
            self._call(a, b, out, m_counts, 16, 16, 0)

    def test_rejects_num_experts_above_int32(self):
        a, b, out, m_counts, _ = self._inputs()
        with pytest.raises(RuntimeError, match="num_experts must be a positive"):
            self._call(a, b, out, m_counts, 16, 16, 2**31)

    # Block-2D copies take a 24-bit width in bytes and height in rows. N and
    # K are plain scalars, checked before any shape match, so these allocate
    # nothing large.
    def test_rejects_k_above_block2d_width(self):
        a, b, out, m_counts, num_experts = self._inputs()  # bf16 A: 2 bytes per K
        with pytest.raises(RuntimeError, match=r"K \(8388624\) times A's element size"):
            self._call(a, b, out, m_counts, 16, _BLOCK2D_MAX // 2 + 16, num_experts)

    def test_rejects_n_above_block2d_width(self):
        a, b, out, m_counts, num_experts = self._inputs()  # bf16 B and output
        with pytest.raises(
            RuntimeError, match=r"N \(8388624\) is wider than the block-2D"
        ):
            self._call(a, b, out, m_counts, _BLOCK2D_MAX // 2 + 16, 16, num_experts)

    def test_rejects_n_above_block2d_width_for_the_bias(self):
        a, b, out, m_counts, num_experts = self._inputs()  # fp32 bias: 4 bytes per N
        bias = torch.zeros(num_experts, 16, device="xpu")
        with pytest.raises(
            RuntimeError,
            match=r"N \(4194320\) is wider than the block-2D limit of 16777216 bytes for the bias",
        ):
            self._call(
                a, b, out, m_counts, _BLOCK2D_MAX // 4 + 16, 16, num_experts, bias=bias
            )

    def test_rejects_output_above_block2d_width(self):
        # fp8 B (1 byte per N) passes its own width check; the bf16 output
        # (2 bytes per N) of the same N does not.
        a, _, out, m_counts, num_experts = self._inputs()
        b = torch.zeros(num_experts, 32, 16, device="xpu").to(torch.float8_e4m3fn)
        with pytest.raises(
            RuntimeError,
            match=r"the output width \(8388624\) is wider than the block-2D",
        ):
            self._call(a, b, out, m_counts, _BLOCK2D_MAX // 2 + 16, 16, num_experts)

    def test_rejects_a_rows_above_block2d_height(self):
        # A real tensor dimension, but expand() gives it a huge size(0) with
        # no extra storage: still zero-allocation.
        a, b, out, m_counts, num_experts = self._inputs()
        huge_a = a[:1].expand(_BLOCK2D_MAX + 1, a.shape[1])
        with pytest.raises(
            RuntimeError, match=r"A\.size\(0\) \(16777217\) exceeds the block-2D height"
        ):
            self._call(huge_a, b, out, m_counts, 16, 16, num_experts)

    def test_rejects_uniform_m_above_block2d_height(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(
            RuntimeError, match=r"uniform_m \(16777217\) exceeds the block-2D height"
        ):
            self._call(
                a, b, out, m_counts, 16, 16, num_experts, uniform_m=_BLOCK2D_MAX + 1
            )

    def test_rejects_prepacked_b_above_block2d_height(self):
        # N and K each pass, but one expert's packed bf16 image is
        # N * K * 16 / 512 = 2^25 rows of 64 B. b is an expand() view: the
        # check runs before anything reads it.
        n, k = 65536, 16384
        a = torch.zeros(16, k, device="xpu", dtype=torch.bfloat16)
        b = torch.empty(1, 1, 1, device="xpu", dtype=torch.bfloat16).expand(1, n, k)
        out = torch.empty(16, n, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(
            RuntimeError, match="33554432 rows per expert, above the block-2D height"
        ):
            self._call(a, b, out, _counts_tensor([16]), n, k, 1)

    def test_rejects_n_not_multiple_of_32_bytes(self):
        # A bf16 row of 96 bytes is not whole 64-byte lines.
        a, b, out, m_counts, num_experts = self._inputs(n=48)
        with pytest.raises(RuntimeError, match=r"multiple of 64 bytes\. Pad N to 64:"):
            self._call(a, b, out, m_counts, 48, 16, num_experts)

    def test_rejects_output_not_64_byte_aligned(self):
        a, b, _, m_counts, num_experts = self._inputs()
        total = a.shape[0]
        # Starts 32 bytes into the allocation.
        flat = torch.empty(total * 32 + 16, device="xpu", dtype=torch.bfloat16)
        out = flat[16:].view(total, 32)
        with pytest.raises(RuntimeError, match="64-byte boundary"):
            self._call(a, b, out, m_counts, 32, 16, num_experts)

    def test_rejects_k_not_divisible_by_16(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="K must be divisible by 16"):
            self._call(a, b, out, m_counts, 32, 17, num_experts)

    def test_rejects_b_expert_count_mismatch(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match=r"B\.size\(0\) must match num_experts"):
            self._call(a, b, out, m_counts, 32, 16, num_experts + 1)

    def test_rejects_a_output_row_mismatch(self):
        a, b, out, m_counts, num_experts = self._inputs()
        short_out = out[:-1].contiguous()
        with pytest.raises(
            RuntimeError, match=r"A\.size\(0\) must match output\.size\(0\)"
        ):
            self._call(a, b, short_out, m_counts, 32, 16, num_experts)

    def test_rejects_n_output_width_mismatch(self):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(
            RuntimeError, match=r"B\.size\(1\) must match output\.size\(1\) and N"
        ):
            self._call(a, b, out, m_counts, 64, 16, num_experts)

    @pytest.mark.parametrize(
        "mutate", ["dim", "size", "dtype", "device", "non_contiguous"]
    )
    def test_rejects_invalid_m_counts(self, mutate):
        counts = (8, 8)
        a, b, out, m_counts, num_experts = self._inputs(counts=counts)
        if mutate == "dim":
            bad = m_counts.unsqueeze(0)
        elif mutate == "size":
            bad = _counts_tensor([8, 8, 0])  # right values, wrong length
        elif mutate == "dtype":
            bad = m_counts.long()
        elif mutate == "device":
            bad = m_counts.cpu()
        else:
            bad = torch.stack([m_counts, m_counts], dim=1)[
                :, 0
            ]  # same values, stride 2
        with pytest.raises(
            RuntimeError, match="m_counts must be a contiguous 1D int32"
        ):
            self._call(a, b, out, bad, 32, 16, num_experts)

    @pytest.mark.parametrize("value", [-1, 3], ids=["negative", "above_force_off"])
    def test_rejects_invalid_mid_tiling(self, value):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="mid_tiling must be MidTiling"):
            self._call(a, b, out, m_counts, 32, 16, num_experts, mid_tiling=value)

    @pytest.mark.parametrize("value", [3, 16, 20], ids=["above_large", "old_value_16", "old_value_20"])
    def test_rejects_invalid_memory_config(self, value):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(RuntimeError, match="memory_config must be MemoryConfig"):
            self._call(a, b, out, m_counts, 32, 16, num_experts, memory_config=value)

    @pytest.mark.parametrize("value", [-2, 2], ids=["below_no_hint", "above_decode"])
    def test_rejects_invalid_decode(self, value):
        a, b, out, m_counts, num_experts = self._inputs()
        with pytest.raises(
            RuntimeError, match=r"decode must be -1 \(no hint\), 0 \(prefill\) or 1"
        ):
            self._call(a, b, out, m_counts, 32, 16, num_experts, decode=value)

    # uniform_m * num_experts == A.size(0) is covered by
    # TestMoeGemmUniformHint.test_rejects_inconsistent_uniform_m through the
    # public moe_gemm(), not repeated here.


class TestMoePrepackBDirectChecks:
    """One test per TORCH_CHECK in grouped_gemm.cpp's moe_prepack_b, called
    through deepklox._C.moe_prepack_b directly: deepklox.prepack_moe_weights_xe3
    already rejects most of these shapes in Python before it ever reaches the
    device pack (see test_moe_weights.py), so the raw op is the only way to
    reach the C++ checks themselves."""

    @staticmethod
    def _bf16_b(e=1, n=16, k=16):
        return torch.randn(e, n, k, device="xpu", dtype=torch.bfloat16) * 0.1

    @staticmethod
    def _uint8_b(e=1, n=16, k_stored=8):
        return torch.randint(0, 256, (e, n, k_stored), device="xpu", dtype=torch.uint8)

    def test_baseline_succeeds(self):
        _C.moe_prepack_b(self._bf16_b())

    def test_rejects_cpu_b(self):
        with pytest.raises(
            RuntimeError, match=r"must be an XPU tensor|from the 'CPU' backend"
        ):
            _C.moe_prepack_b(self._bf16_b().cpu())

    def test_rejects_2d_b(self):
        with pytest.raises(RuntimeError, match="must be 3D"):
            _C.moe_prepack_b(self._bf16_b()[0])

    @pytest.mark.parametrize("dim", [0, 1, 2], ids=["e_zero", "n_zero", "k_zero"])
    def test_rejects_non_positive_dims(self, dim):
        shape = [1, 16, 16]
        shape[dim] = 0
        b = torch.empty(*shape, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="must be positive"):
            _C.moe_prepack_b(b)

    def test_rejects_e_above_int32(self):
        # expand() adds no storage, so this stays zero-allocation.
        b = torch.empty(1, 1, 1, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="E an int32 value"):
            _C.moe_prepack_b(b.expand(2**31, 1, 1))

    # bf16 b: 2 bytes per N, one row per K. Packed 4-bit b: 1 byte per N and
    # two K per stored byte, so its stored K/2 is held to half the rows.
    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (torch.bfloat16, (1, _BLOCK2D_MAX // 2 + 1, 1)),
            (torch.bfloat16, (1, 1, _BLOCK2D_MAX + 1)),
            (torch.uint8, (1, _BLOCK2D_MAX + 1, 1)),
            (torch.uint8, (1, 1, _BLOCK2D_MAX // 2 + 1)),
        ],
        ids=["bf16_n", "bf16_k", "packed_4bit_n", "packed_4bit_k"],
    )
    def test_rejects_dims_above_block2d_limit(self, dtype, shape):
        b = torch.empty(1, 1, 1, device="xpu", dtype=dtype)
        with pytest.raises(RuntimeError, match="exceeds the block-2D limit"):
            _C.moe_prepack_b(b.expand(*shape))

    # N and K each within the limit, but the packed image is 2^25 rows of
    # 64 B per expert (bf16: N * K / 32; packed 4-bit: N * 2 * stored K / 128).
    @pytest.mark.parametrize(
        "dtype,shape",
        [
            (torch.bfloat16, (1, 65536, 16384)),
            (torch.uint8, (1, 65536, 32768)),
        ],
        ids=["bf16", "packed_4bit"],
    )
    def test_rejects_packed_image_above_block2d_height(self, dtype, shape):
        b = torch.empty(1, 1, 1, device="xpu", dtype=dtype)
        with pytest.raises(
            RuntimeError, match="33554432 rows per expert, above the block-2D height"
        ):
            _C.moe_prepack_b(b.expand(*shape))

    def test_rejects_e4m3_activations_on_non_4bit_b(self):
        with pytest.raises(RuntimeError, match="only for packed 4-bit"):
            _C.moe_prepack_b(self._bf16_b(), e4m3_activations=True)

    def test_rejects_int8_activations_on_non_4bit_b(self):
        with pytest.raises(RuntimeError, match="only for packed 4-bit"):
            _C.moe_prepack_b(self._bf16_b(), int8_activations=True)

    def test_rejects_both_activation_flags(self):
        with pytest.raises(RuntimeError, match="exclude each other"):
            _C.moe_prepack_b(
                self._uint8_b(), e4m3_activations=True, int8_activations=True
            )


class TestMoeGemmDtypeDispatchValidation:
    """Checks in csrc/grouped_gemm/xe_3/grouped_gemm_xe3_interface.hpp's
    dtype dispatch (grouped_gemm_impl), reached once the platform-neutral
    checks in grouped_gemm.cpp have passed. Through the public moe_gemm(),
    except the A/B width checks, which (like grouped_gemm.cpp's own) need
    N/K decoupled from the tensors' real shapes."""

    def test_rejects_scales_on_bf16_path(self):
        counts, n, k = [8, 3], 32, 16
        a = torch.randn(sum(counts), k, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(len(counts), n, k, device="xpu", dtype=torch.bfloat16)
        scale = torch.ones(1, device="xpu")
        with pytest.raises(RuntimeError, match="bf16 path takes no scales"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=scale,
                b_scale=scale,
                m_counts=_counts_tensor(counts),
            )

    def test_rejects_fp8_tensor_without_scales(self):
        counts, n, k = [8, 3], 32, 16
        a = (torch.randn(sum(counts), k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = (torch.randn(len(counts), n, k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        with pytest.raises(
            RuntimeError, match="fp8 moe_gemm requires a_scale and b_scale"
        ):
            moe_gemm(a, prepack_moe_weights_xe3(b), m_counts=_counts_tensor(counts))

    def test_rejects_mxfp4_without_scales(self):
        counts, n, k = [8, 3], 32, 32
        a = torch.randint(
            0, 256, (sum(counts), k // 2), device="xpu", dtype=torch.uint8
        )
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        with pytest.raises(
            RuntimeError, match="mxfp4_moe requires a_scale and b_scale"
        ):
            moe_gemm(a, prepack_moe_weights_xe3(b), m_counts=_counts_tensor(counts))

    def test_rejects_w4a8_without_scales(self):
        counts, n, k = [8, 3], 32, 32
        a = (torch.randn(sum(counts), k) * 0.1).to(torch.float8_e4m3fn).to("xpu")
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        b = prepack_moe_weights_xe3(b, activation_dtype=torch.float8_e4m3fn)
        with pytest.raises(
            RuntimeError, match="mxfp4_mxfp8_moe requires a_scale and b_scale"
        ):
            moe_gemm(a, b, m_counts=_counts_tensor(counts))

    def test_rejects_int4_int8_without_scales(self):
        counts, n, k = [8, 3], 32, 16
        a = torch.randint(-128, 128, (sum(counts), k), device="xpu", dtype=torch.int8)
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        b = prepack_moe_weights_xe3(b, activation_dtype=torch.int8)
        with pytest.raises(
            RuntimeError, match="int4_int8_moe requires a_scale and b_scale"
        ):
            moe_gemm(a, b, m_counts=_counts_tensor(counts))

    def test_rejects_int4_int8_k_above_the_int32_accumulator_bound(self):
        # 128 * 128 * K must stay below 2**31; the check runs before a_scale
        # is read, so no scales are needed to trigger it. K is a few hundred
        # KB here, not the multi-gigabyte range an int32-overflow test of N
        # or K itself would need.
        max_k = ((1 << 31) - 1) // (128 * 128)
        k = ((max_k // 16) + 1) * 16  # smallest K > max_k that is still %16==0
        counts, n = [1], 32
        a = torch.randint(-128, 128, (sum(counts), k), device="xpu", dtype=torch.int8)
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        b = prepack_moe_weights_xe3(b, activation_dtype=torch.int8)
        with pytest.raises(RuntimeError, match="exceeds"):
            moe_gemm(a, b, m_counts=_counts_tensor(counts))

    def test_rejects_unsupported_dtype_pair(self):
        counts, n, k = [8, 3], 32, 64
        a = torch.randint(-128, 128, (sum(counts), k), device="xpu", dtype=torch.int8)
        b = torch.randint(
            -128, 128, (len(counts), n, k), device="xpu", dtype=torch.int8
        )
        with pytest.raises(RuntimeError, match="xe3 moe_gemm supports bf16"):
            moe_gemm(a, b, m_counts=_counts_tensor(counts))

    def test_rejects_wrong_scale_dtype(self):
        counts, n, k = [8, 3], 32, 64
        a = torch.randint(
            0, 256, (sum(counts), k // 2), device="xpu", dtype=torch.uint8
        )
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        m_counts = _counts_tensor(counts)
        # mxfp4 expects e8m0 scales; pack correctly then convert to float32.
        a_scale, b_scale = _pack_moe_scales_xe3(
            torch.ones(sum(counts), k // 32, device="xpu", dtype=torch.float8_e8m0fnu),
            torch.ones(
                len(counts), n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu
            ),
            m_counts,
            n,
            k,
            len(counts),
            is_tensor=False,
        )
        with pytest.raises(RuntimeError, match="expects packed"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=a_scale.float(),
                b_scale=b_scale.float(),
                m_counts=m_counts,
            )

    def test_rejects_scales_on_cpu(self):
        counts, n, k = [8, 3], 32, 64
        a = torch.randint(
            0, 256, (sum(counts), k // 2), device="xpu", dtype=torch.uint8
        )
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        m_counts = _counts_tensor(counts)
        a_scale, b_scale = _pack_moe_scales_xe3(
            torch.ones(sum(counts), k // 32, device="xpu", dtype=torch.float8_e8m0fnu),
            torch.ones(
                len(counts), n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu
            ),
            m_counts,
            n,
            k,
            len(counts),
            is_tensor=False,
        )
        with pytest.raises(RuntimeError, match="must be on A's XPU device"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=a_scale.cpu(),
                b_scale=b_scale,
                m_counts=m_counts,
            )

    def test_rejects_non_contiguous_scales(self):
        counts, n, k = [8, 3], 32, 64
        a = torch.randint(
            0, 256, (sum(counts), k // 2), device="xpu", dtype=torch.uint8
        )
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        m_counts = _counts_tensor(counts)
        a_scale, b_scale = _pack_moe_scales_xe3(
            torch.ones(sum(counts), k // 32, device="xpu", dtype=torch.float8_e8m0fnu),
            torch.ones(
                len(counts), n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu
            ),
            m_counts,
            n,
            k,
            len(counts),
            is_tensor=False,
        )
        non_contiguous = a_scale.repeat(1, 2)[:, ::2]  # same values, stride 2
        with pytest.raises(RuntimeError, match="must be contiguous"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=non_contiguous,
                b_scale=b_scale,
                m_counts=m_counts,
            )

    def test_rejects_wrongly_sized_a_scale_for_uniform_m(self):
        counts, n, k = [8, 8], 32, 64
        m_counts = _counts_tensor(counts)
        a = torch.randint(
            0, 256, (sum(counts), k // 2), device="xpu", dtype=torch.uint8
        )
        b = torch.randint(
            0, 256, (len(counts), n, k // 2), device="xpu", dtype=torch.uint8
        )
        a_scale, b_scale = _pack_moe_scales_xe3(
            torch.ones(sum(counts), k // 32, device="xpu", dtype=torch.float8_e8m0fnu),
            torch.ones(
                len(counts), n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu
            ),
            m_counts,
            n,
            k,
            len(counts),
            is_tensor=False,
        )
        short_a_scale = a_scale[..., : a_scale.shape[-1] - 1].contiguous()
        with pytest.raises(RuntimeError, match="needs"):
            moe_gemm(
                a,
                prepack_moe_weights_xe3(b),
                a_scale=short_a_scale,
                b_scale=b_scale,
                m_counts=m_counts,
                uniform_m=8,
            )

    def test_rejects_a_width_not_matching_k(self):
        # A.size(1) must equal K (K/2 for packed e2m1): declare K=32 while A
        # is actually 16 wide. Reached through deepklox._C.moe_gemm directly,
        # since the public moe_gemm() always derives K from A's own shape.
        counts = (8,)
        a = torch.randn(sum(counts), 16, device="xpu", dtype=torch.bfloat16) * 0.1
        wrong_b = prepack_moe_weights_xe3(
            torch.randn(len(counts), 32, 32, device="xpu", dtype=torch.bfloat16) * 0.1
        )
        wrong_out = torch.empty(sum(counts), 32, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match=r"A\.size\(1\) must match K"):
            _C.moe_gemm(a, wrong_b, None, None, None, wrong_out, _counts_tensor(list(counts)),
                        32, 32, len(counts), -1, 0, 0, 0, -1, -1)

    def test_rejects_b_width_not_matching_prepacked_k(self):
        # B.size(2) must be the prepacked (padded) K for the declared N, K:
        # B is prepacked for K=48 (pads to 64) but the call declares K=16
        # (pads to 32).
        counts = (8,)
        a = torch.randn(sum(counts), 16, device="xpu", dtype=torch.bfloat16) * 0.1
        wrong_b = prepack_moe_weights_xe3(
            torch.randn(len(counts), 32, 48, device="xpu", dtype=torch.bfloat16) * 0.1
        )
        out = torch.empty(sum(counts), 32, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match=r"B\.size\(2\) must be the prepacked K"):
            _C.moe_gemm(a, wrong_b, None, None, None, out, _counts_tensor(list(counts)),
                        32, 16, len(counts), -1, 0, 0, 0, -1, -1)


class TestMoeGemmWrapperPythonChecks:
    """Python-level checks in deepklox/moe_gemm_interface.py's _moe_gemm, run
    before deepklox._C.moe_gemm is ever called. uniform_m < 0 is covered by
    TestMoeGemmUniformHint.test_rejects_negative_uniform_m."""

    def test_rejects_m_counts_wrong_dim(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(1, 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="m_counts must be 1D int32"):
            moe_gemm(a, b, m_counts=_counts_tensor([8]).unsqueeze(0))

    def test_rejects_m_counts_wrong_dtype(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(1, 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(ValueError, match="m_counts must be 1D int32"):
            moe_gemm(a, b, m_counts=torch.tensor([8], dtype=torch.int64, device="xpu"))

    def test_rejects_b_wrong_rank(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(
            1, 128, device="xpu", dtype=torch.bfloat16
        )  # 2D: missing N or K
        with pytest.raises(ValueError, match="b must be 3D"):
            moe_gemm(a, b, m_counts=_counts_tensor([8]))

    def test_rejects_non_bf16_out_dtype(self):
        a = torch.randn(8, 128, device="xpu", dtype=torch.bfloat16)
        b = torch.randn(1, 128, 128, device="xpu", dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="writes bf16"):
            moe_gemm(a, b, m_counts=_counts_tensor([8]), out_dtype=torch.float32)


class TestPackMoeScalesXe3Validation:
    """Every ValueError pack_moe_scales_xe3 (deepklox/moe_scales.py) raises
    before doing any gather/scatter; see its docstring's Raises section."""

    @staticmethod
    def _valid(counts=(8, 8), n=16, k=64):
        num_experts, total = len(counts), sum(counts)
        m_counts = _counts_tensor(list(counts))
        a_scale = torch.ones(total, k // 32, device="xpu", dtype=torch.float8_e8m0fnu)
        b_scale = torch.ones(
            num_experts, n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu
        )
        return a_scale, b_scale, m_counts, n, k, num_experts

    def test_baseline_succeeds(self):
        _pack_moe_scales_xe3(*self._valid(), is_tensor=False)

    @pytest.mark.parametrize(
        "n,k,num_experts",
        [(0, 64, 2), (16, 0, 2), (16, 64, 0)],
        ids=["n_zero", "k_zero", "num_experts_zero"],
    )
    def test_rejects_non_positive_n_k_num_experts(self, n, k, num_experts):
        a_scale, b_scale, m_counts, _, _, _ = self._valid()
        with pytest.raises(ValueError, match="must be positive"):
            _pack_moe_scales_xe3(
                a_scale, b_scale, m_counts, n, k, num_experts, is_tensor=False
            )

    def test_rejects_m_counts_wrong_rank(self):
        a_scale, b_scale, m_counts, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="1D with num_experts"):
            _pack_moe_scales_xe3(
                a_scale,
                b_scale,
                m_counts.unsqueeze(0),
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_m_counts_wrong_length(self):
        a_scale, b_scale, _, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="1D with num_experts"):
            _pack_moe_scales_xe3(
                a_scale,
                b_scale,
                _counts_tensor([8, 8, 0]),
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_negative_count(self):
        a_scale, b_scale, _, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="non-negative"):
            _pack_moe_scales_xe3(
                a_scale,
                b_scale,
                _counts_tensor([8, -1]),
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_counts_not_summing_to_a_scale_rows(self):
        a_scale, b_scale, _, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="m_counts sum to"):
            _pack_moe_scales_xe3(
                a_scale,
                b_scale,
                _counts_tensor([8, 9]),
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_mismatched_scale_dtypes(self):
        a_scale, b_scale, m_counts, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="share a dtype"):
            _pack_moe_scales_xe3(
                a_scale, b_scale.float(), m_counts, n, k, num_experts, is_tensor=False
            )

    def test_rejects_mismatched_scale_devices(self):
        a_scale, b_scale, m_counts, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="share a device"):
            _pack_moe_scales_xe3(
                a_scale, b_scale.cpu(), m_counts, n, k, num_experts, is_tensor=False
            )

    def test_rejects_wrongly_sized_a_scale(self):
        a_scale, b_scale, m_counts, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="a_scale has"):
            _pack_moe_scales_xe3(
                a_scale[:, :-1].contiguous(),
                b_scale,
                m_counts,
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_wrongly_sized_b_scale(self):
        a_scale, b_scale, m_counts, n, k, num_experts = self._valid()
        with pytest.raises(ValueError, match="b_scale has"):
            _pack_moe_scales_xe3(
                a_scale,
                b_scale[:, :, :-1].contiguous(),
                m_counts,
                n,
                k,
                num_experts,
                is_tensor=False,
            )

    def test_rejects_wrongly_sized_b_scale_tensor_path(self):
        total, num_experts, n, k = 8, 2, 16, 32
        m_counts = _counts_tensor([4, 4])
        a_scale = torch.ones(total, device="xpu", dtype=torch.float8_e8m0fnu)
        b_scale = torch.ones(num_experts + 1, device="xpu", dtype=torch.float8_e8m0fnu)
        with pytest.raises(ValueError, match="b_scale has"):
            _pack_moe_scales_xe3(
                a_scale, b_scale, m_counts, n, k, num_experts, is_tensor=True
            )


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
