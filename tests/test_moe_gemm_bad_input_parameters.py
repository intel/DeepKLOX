# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Seeded random bad input parameters tests for the Xe3 (CRI) MoE grouped GEMM's
public entry points: deepklox._C.moe_gemm, deepklox._C.moe_prepack_b,
deepklox.moe_gemm_interface.moe_gemm, deepklox.moe_weights.prepack_moe_weights_xe3,
deepklox.moe_scales.pack_moe_scales_xe3 and deepklox.moe_probe._moe_gemm_probe.

No hypothesis/atheris in this repo: each test function below is its own
mutation strategy over one entry point, driven by a plain random.Random(seed),
parametrized over a fixed range of seeds so a failure is deterministic and
reproducible. To reproduce seed 17 of, say, test_moe_gemm_direct_bad_input_parameters:

    pytest tests/test_moe_gemm_bad_input_parameters.py -k "test_moe_gemm_direct_bad_input_parameters and 17"

(see each @pytest.mark.parametrize("seed", ...) call for the exact id shape;
plain integer seeds get the default "test_name[17]" id).

Contract every case checks, keyed off which mutation the seed actually
produced (a mutation helper reports back the mutation it applied -- "none"
if the mutation's own guard did not fire, e.g. slicing a zero-length
dimension):
  * mutation == "none": the call must succeed, be followed by
    torch.xpu.synchronize() (so an asynchronous device fault surfaces here,
    not later), and its output is checked against a CPU/analytic reference
    (reusing test_moe_gemm_xe3.py's _ref_gemm_loop) on every such case, not a
    sub-sample -- a missing check would otherwise just launch the kernel on
    bad data and silently "pass".
  * mutation is in a test's explicit success set (documented inline, e.g.
    prepack_moe_weights_xe3's CPU-tensor fallback): same as "none", a success
    is expected, but there is no reference to check it against beyond
    shape/dtype.
  * every other mutation MUST raise, via pytest.raises(<the exception type
    that entry point's own checks raise>): RuntimeError for _C.moe_gemm /
    _C.moe_prepack_b (TORCH_CHECK) and for deepklox.moe_gemm's dtype-dispatch
    checks in grouped_gemm_xe3_interface.hpp (also TORCH_CHECK); ValueError or
    TypeError for the plain-Python checks in moe_gemm_interface.py,
    moe_weights.py and moe_scales.py. A case that does not raise there is a
    test failure -- there is no catch-all exception swallow in this file.

Dimensions are drawn mostly from a small fixed set, plus the edge values 0, 1,
15, 16, 17, 31, 32 and -1; a handful of "huge" (>= 2**31) sizes are reached
with an expand() view of a size-1 real tensor (as the hand-written validation
tests in test_moe_gemm_xe3.py already do for the same reason), never a real
allocation.

m_counts VALUES are a documented caller contract, not a kernel-checked input:
grouped_gemm_xe3_interface.hpp's env_flag(DEEPKLOX_MOE_VALIDATE) gate means
the default (production) path never reads the counts back on the host, and a
bad value (negative, not summing to A's rows, or too large for an expert) can
make the kernel read and write out of bounds instead of raising. So every
random case on the default path only ever builds m_counts (and a uniform_m hint)
that are consistent with the real row counts; only test_moe_gemm_m_counts_
values test mutates the counts' VALUES, and it does so only with
DEEPKLOX_MOE_VALIDATE=1 set (monkeypatch.setenv, read fresh by every call),
asserting the host-side validator's RuntimeError instead of launching. The
same rule applies to uniform_m: it is only ever inconsistent with the counts
under that same env-gated test.

deepklox.moe_scales.pack_moe_scales_xe3's own m_counts checks (rank, length,
non-negativity, sum-to-rows) are a different thing: they are plain Python
checks, always run, never gated by DEEPKLOX_MOE_VALIDATE, so
test_pack_moe_scales_xe3_bad_input_parameters mutates those VALUES freely on the default path.
"""

import random
import re

import pytest
import torch

from deepklox import _C
from deepklox.moe_gemm_interface import moe_gemm
from deepklox.moe_probe import MemoryConfig, MidTiling, _moe_gemm_probe
from deepklox.moe_scales import pack_moe_scales_xe3
from deepklox.moe_weights import prepack_moe_weights_xe3, prepacked_k_xe3

from .test_moe_gemm_xe3 import _counts_tensor, _offsets_from_counts, _pow2_scale, _ref_gemm_loop

pytestmark = pytest.mark.skipif(
    not torch.xpu.is_available() or not _C.is_xe3p(torch.xpu.current_device()),
    reason="deepklox's MoE grouped GEMM is Xe3p (CRI) only.",
)

_INT32_MAX = 2 ** 31 - 1
_HUGE_SIZES = (2 ** 31, _INT32_MAX, 1 << 33)
# Overflow-only huge sizes: unlike _HUGE_SIZES, this excludes _INT32_MAX
# itself, which satisfies N / K / num_experts's own "<= INT32_MAX" bound and
# would otherwise fall through to a *different* (also legitimate) block-2D or
# B.size(0)-mismatch check instead of the int32-range check these mutations
# are named for -- see test_moe_gemm_direct_bad_input_parameters's n_huge / k_huge /
# num_experts_huge.
_OVER_INT32_SIZES = tuple(s for s in _HUGE_SIZES if s > _INT32_MAX)

# Small shapes plus the requested edge values.
_SMALL_DIMS = (1, 2, 3, 4, 5, 8, 15, 16, 17, 31, 32)

SEEDS = range(20)
VALUE_SEEDS = range(16)


def _huge_rows(k, dtype=torch.bfloat16):
    """A [2**31, k] view with no extra allocation: a real one-row tensor
    expand()ed along dim 0, exactly as test_moe_gemm_xe3.py's own int32-range
    tests do."""
    real = torch.zeros(1, k, device="xpu", dtype=dtype)
    return real.expand(_HUGE_SIZES[0], k)


# =============================================================================
# deepklox._C.moe_gemm: platform-neutral checks in grouped_gemm.cpp, called
# directly so N, K, num_experts and uniform_m can be set independently of the
# real tensors (as TestMoeGemmDirectChecks in test_moe_gemm_xe3.py does).
#
# Every one of these checks is a TORCH_CHECK, so every non-"none" mutation
# here raises RuntimeError -- there is nothing to look up per mutation.
# =============================================================================


def _direct_bf16_case(rng):
    counts = list(rng.choice([(8,), (8, 3), (0, 8), (4, 4, 4), (1,), (16,)]))
    n = rng.choice([32, 64, 96])
    k = rng.choice([16, 32, 64])
    num_experts = len(counts)
    total = sum(counts)
    a = torch.randn(total, k, device="xpu", dtype=torch.bfloat16) * 0.1
    b_plain = torch.randn(num_experts, n, k, device="xpu", dtype=torch.bfloat16) * 0.1
    b = prepack_moe_weights_xe3(b_plain)
    out = torch.empty(total, n, device="xpu", dtype=torch.bfloat16)
    m_counts = _counts_tensor(counts)
    case = dict(
        a=a, b=b, out=out, m_counts=m_counts, n=n, k=k, num_experts=num_experts,
        uniform_m=-1, mid_tiling=0, memory_config=0, a_scale=None, b_scale=None,
    )
    return case, counts, b_plain


_DIRECT_MUTATIONS = (
    "none", "cpu_a", "cpu_b", "cpu_out", "unsqueeze_a", "squeeze_b",
    "unsqueeze_out", "n_zero", "k_zero", "n_odd", "k_odd", "n_huge", "k_huge",
    "num_experts_zero", "num_experts_huge", "num_experts_mismatch",
    "a_rows_huge", "uniform_m_huge", "mid_tiling_bad", "memory_config_bad",
    "m_counts_wrong_dim", "m_counts_wrong_dtype", "m_counts_wrong_device",
    "m_counts_non_contiguous", "m_counts_wrong_size", "output_row_mismatch",
    "n_width_mismatch", "scales_on_bf16",
)


def _mutate_direct(rng, case):
    """Apply one random mutation to `case` in place; return the mutation that
    actually changed something ("none" if the mutation's own guard did not
    fire, e.g. an empty dimension nothing can be sliced further off of)."""
    mutation = rng.choice(_DIRECT_MUTATIONS)
    applied = mutation
    if mutation == "none":
        pass
    elif mutation == "cpu_a":
        case["a"] = case["a"].cpu()
    elif mutation == "cpu_b":
        case["b"] = case["b"].cpu()
    elif mutation == "cpu_out":
        case["out"] = case["out"].cpu()
    elif mutation == "unsqueeze_a":
        case["a"] = case["a"].unsqueeze(0)
    elif mutation == "squeeze_b":
        if case["b"].shape[0] >= 1:
            case["b"] = case["b"][0]
        else:
            applied = "none"
    elif mutation == "unsqueeze_out":
        case["out"] = case["out"].unsqueeze(0)
    elif mutation == "n_zero":
        case["n"] = 0
    elif mutation == "k_zero":
        case["k"] = 0
    elif mutation == "n_odd":
        case["n"] = case["n"] + 1
    elif mutation == "k_odd":
        case["k"] = case["k"] + 1
    elif mutation == "n_huge":
        case["n"] = rng.choice(_OVER_INT32_SIZES)
    elif mutation == "k_huge":
        case["k"] = rng.choice(_OVER_INT32_SIZES)
    elif mutation == "num_experts_zero":
        case["num_experts"] = 0
    elif mutation == "num_experts_huge":
        case["num_experts"] = rng.choice(_OVER_INT32_SIZES)
    elif mutation == "num_experts_mismatch":
        case["num_experts"] = case["num_experts"] + 1
    elif mutation == "a_rows_huge":
        case["a"] = _huge_rows(case["k"])
    elif mutation == "uniform_m_huge":
        case["uniform_m"] = rng.choice(_HUGE_SIZES)
    elif mutation == "mid_tiling_bad":
        case["mid_tiling"] = rng.choice([-1, 3])
    elif mutation == "memory_config_bad":
        case["memory_config"] = rng.choice([3, 16, 20])
    elif mutation == "m_counts_wrong_dim":
        case["m_counts"] = case["m_counts"].unsqueeze(0)
    elif mutation == "m_counts_wrong_dtype":
        case["m_counts"] = case["m_counts"].long()
    elif mutation == "m_counts_wrong_device":
        case["m_counts"] = case["m_counts"].cpu()
    elif mutation == "m_counts_non_contiguous":
        if case["m_counts"].numel() > 0:
            case["m_counts"] = torch.stack([case["m_counts"]] * 2, dim=1)[:, 0]
        else:
            applied = "none"
    elif mutation == "m_counts_wrong_size":
        case["m_counts"] = torch.cat(
            [case["m_counts"], case["m_counts"].new_zeros(1)]
        )
    elif mutation == "output_row_mismatch":
        if case["out"].shape[0] > 0:
            case["out"] = case["out"][:-1].contiguous()
        else:
            applied = "none"
    elif mutation == "n_width_mismatch":
        case["n"] = case["n"] * 2
    elif mutation == "scales_on_bf16":
        case["a_scale"] = torch.ones(1, device="xpu")
        case["b_scale"] = torch.ones(1, device="xpu")
    return applied


# Exception message fragment each mutation's own check raises (see
# ../csrc/grouped_gemm/grouped_gemm.cpp for every one except scales_on_bf16,
# which is grouped_gemm_xe3_interface.hpp's bf16-path scale check). Every
# check here is a TORCH_CHECK, so every non-"none" mutation raises
# RuntimeError -- this just pins which check caught it.
_DIRECT_MESSAGE = {
    "cpu_a": re.escape("A must be an XPU tensor"),
    "cpu_b": re.escape("B must be on A's device"),
    "cpu_out": re.escape("output must be on A's device"),
    "unsqueeze_a": re.escape("A must be 2D"),
    "squeeze_b": re.escape("B must be 3D"),
    "unsqueeze_out": re.escape("output must be 2D"),
    "n_zero": re.escape("N and K must be positive int32 values"),
    "k_zero": re.escape("N and K must be positive int32 values"),
    "n_odd": re.escape("must be a multiple of 64 bytes"),
    "k_odd": re.escape("K must be divisible by 16"),
    "n_huge": re.escape("N and K must be positive int32 values"),
    "k_huge": re.escape("N and K must be positive int32 values"),
    "num_experts_zero": re.escape("num_experts must be a positive int32 value"),
    "num_experts_huge": re.escape("num_experts must be a positive int32 value"),
    "num_experts_mismatch": re.escape("B.size(0) must match num_experts"),
    "a_rows_huge": re.escape("A.size(0) (") + r"\d+" + re.escape(
        ") exceeds the block-2D height limit"),
    "uniform_m_huge": re.escape("uniform_m (") + r"\d+" + re.escape(
        ") exceeds the block-2D height limit"),
    "mid_tiling_bad": re.escape("mid_tiling must be MidTiling"),
    "memory_config_bad": re.escape("memory_config must be MemoryConfig"),
    "m_counts_wrong_dim": re.escape("m_counts must be a contiguous 1D int32"),
    "m_counts_wrong_dtype": re.escape("m_counts must be a contiguous 1D int32"),
    "m_counts_wrong_device": re.escape("m_counts must be a contiguous 1D int32"),
    "m_counts_non_contiguous": re.escape("m_counts must be a contiguous 1D int32"),
    "m_counts_wrong_size": re.escape("m_counts must be a contiguous 1D int32"),
    "output_row_mismatch": re.escape("A.size(0) must match output.size(0)"),
    "n_width_mismatch": re.escape("B.size(1) must match output.size(1) and N"),
    "scales_on_bf16": re.escape("bf16 path takes no scales"),
}
assert set(_DIRECT_MESSAGE) == set(_DIRECT_MUTATIONS) - {"none"}, (
    "every non-'none' _DIRECT_MUTATIONS entry needs a _DIRECT_MESSAGE fragment"
)


@pytest.mark.parametrize("seed", SEEDS)
def test_moe_gemm_direct_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    case, counts, b_plain = _direct_bf16_case(rng)
    mutation = _mutate_direct(rng, case)

    def call():
        return _C.moe_gemm(
            case["a"], case["b"], case["a_scale"], case["b_scale"], None, case["out"],
            case["m_counts"], case["n"], case["k"], case["num_experts"],
            case["uniform_m"], case["mid_tiling"], case["memory_config"], 0, -1, -1,
        )

    if mutation != "none":
        with pytest.raises(RuntimeError, match=_DIRECT_MESSAGE[mutation]):
            call()
        return

    out = call()
    torch.xpu.synchronize()
    assert out.shape == case["out"].shape
    assert out.dtype == torch.bfloat16
    ref = _ref_gemm_loop(case["a"], b_plain, _offsets_from_counts(counts))
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 3e-2, "moe_gemm direct call vs bf16 reference"


# =============================================================================
# deepklox._C.moe_prepack_b: shape/dtype checks in grouped_gemm.cpp's
# moe_prepack_b, reached directly (prepack_moe_weights_xe3's Python wrapper
# rejects most bad shapes before the device op ever runs: see
# test_prepack_moe_weights_xe3_bad_input_parameters below and test_moe_weights.py).
#
# Every check here is a TORCH_CHECK too, so every non-"none" mutation raises
# RuntimeError. A transposed (non-contiguous) B is deliberately NOT a
# mutation here: xe_3/grouped_gemm_xe3.cpp's moe_prepack_b calls
# b.contiguous() itself before packing, so there is no non-contiguity check
# to find at this entry point (moe_gemm's own "B must be prepacked /
# contiguous" check, reached through a different call path, is covered by
# test_moe_gemm_wrapper_bad_input_parameters instead).
# =============================================================================

_PREPACK_B_MUTATIONS = (
    "none", "cpu_b", "2d_b", "4d_b", "e_zero", "n_zero", "k_zero",
    "e_huge", "n_huge", "k_huge", "packed_4bit_k_huge", "e4m3_on_non_4bit",
    "int8_on_non_4bit", "both_flags", "n_not_multiple_of_16",
)

# Exception message fragment each mutation's own check raises (see
# ../csrc/grouped_gemm/grouped_gemm.cpp's moe_prepack_b for every check
# except n_not_multiple_of_16, which moe_prepack_b itself does not check --
# it reaches the Xe3 kernel pack (../csrc/grouped_gemm/xe_3/kernels/
# moe_grouped_gemm/runner/moe_setup_inputs.hpp), whose own N % 16 == 0 guard
# throws a std::runtime_error that ../csrc/grouped_gemm/xe_3/
# grouped_gemm_xe3.cpp turns into a TORCH_CHECK. Every mutation here raises
# RuntimeError; this just pins which check caught it.
_PREPACK_B_MESSAGE = {
    "cpu_b": (
        f"{re.escape('moe_prepack_b: b must be an XPU tensor')}"
        r"|Could not run 'deepklox::moe_prepack_b' with arguments from the 'CPU' backend"
    ),
    "2d_b": re.escape("moe_prepack_b: b must be 3D"),
    "4d_b": re.escape("moe_prepack_b: b must be 3D"),
    "e_zero": re.escape("b's dims (E, N, K) must be positive"),
    "n_zero": re.escape("b's dims (E, N, K) must be positive"),
    "k_zero": re.escape("b's dims (E, N, K) must be positive"),
    "e_huge": re.escape("b's dims (E, N, K) must be positive"),
    "n_huge": re.escape("exceeds the block-2D limit of"),
    "k_huge": re.escape("exceeds the block-2D limit of"),
    "packed_4bit_k_huge": re.escape("exceeds the block-2D limit of"),
    "e4m3_on_non_4bit": re.escape("are only for packed 4-bit (uint8) b"),
    "int8_on_non_4bit": re.escape("are only for packed 4-bit (uint8) b"),
    "both_flags": re.escape("exclude each other"),
    "n_not_multiple_of_16": re.escape("needs N % 16 == 0"),
}
assert set(_PREPACK_B_MESSAGE) == set(_PREPACK_B_MUTATIONS) - {"none"}, (
    "every non-'none' _PREPACK_B_MUTATIONS entry needs a _PREPACK_B_MESSAGE fragment"
)


def _prepack_b_case(rng):
    dtype = rng.choice([torch.bfloat16, torch.uint8])
    e = rng.choice(_SMALL_DIMS)
    n = rng.choice((16, 32, 48, 64))  # moe_prepack_b needs N % 16 == 0
    k = rng.choice(_SMALL_DIMS)
    if dtype is torch.uint8:
        b = torch.randint(0, 256, (e, n, k), device="xpu", dtype=torch.uint8)
    else:
        b = torch.randn(e, n, k, device="xpu", dtype=dtype) * 0.1
    return b


@pytest.mark.parametrize("seed", SEEDS)
def test_moe_prepack_b_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    b = _prepack_b_case(rng)
    e4m3_activations = False
    int8_activations = False
    mutation = rng.choice(_PREPACK_B_MUTATIONS)
    applied = mutation

    if mutation == "none":
        pass
    elif mutation == "cpu_b":
        b = b.cpu()
    elif mutation == "2d_b":
        b = b[0]
    elif mutation == "4d_b":
        b = b.unsqueeze(0)
    elif mutation == "e_zero":
        b = torch.empty(0, *b.shape[1:], device="xpu", dtype=b.dtype)
    elif mutation == "n_zero":
        b = torch.empty(b.shape[0], 0, b.shape[2], device="xpu", dtype=b.dtype)
    elif mutation == "k_zero":
        b = torch.empty(*b.shape[:2], 0, device="xpu", dtype=b.dtype)
    elif mutation == "e_huge":
        b = b[:1].expand(_HUGE_SIZES[0], *b.shape[1:])
    elif mutation == "n_huge":
        b = b[:, :1].expand(b.shape[0], _HUGE_SIZES[0], b.shape[2])
    elif mutation == "k_huge":
        b = b[:, :, :1].expand(*b.shape[:2], _HUGE_SIZES[0])
    elif mutation == "packed_4bit_k_huge":
        u8 = torch.zeros(1, 1, 1, device="xpu", dtype=torch.uint8)
        b = u8.expand(1, 1, _INT32_MAX // 2 + 1)
    elif mutation == "e4m3_on_non_4bit":
        b = torch.randn(1, 16, 16, device="xpu", dtype=torch.bfloat16)
        e4m3_activations = True
    elif mutation == "int8_on_non_4bit":
        b = torch.randn(1, 16, 16, device="xpu", dtype=torch.bfloat16)
        int8_activations = True
    elif mutation == "n_not_multiple_of_16":
        b = b[:, :b.shape[1] - 1].contiguous()
    elif mutation == "both_flags":
        b = torch.randint(0, 256, (1, 16, 8), device="xpu", dtype=torch.uint8)
        e4m3_activations = True
        int8_activations = True

    def call():
        return _C.moe_prepack_b(b, e4m3_activations=e4m3_activations,
                                 int8_activations=int8_activations)

    if applied != "none":
        with pytest.raises(RuntimeError, match=_PREPACK_B_MESSAGE[applied]):
            call()
        return

    out = call()
    torch.xpu.synchronize()
    assert out.dim() == 3
    assert out.dtype == b.dtype
    assert out.shape[0] == b.shape[0]
    assert out.shape[1] == b.shape[1]
    assert out.shape[2] >= b.shape[2]


# =============================================================================
# deepklox.moe_weights.prepack_moe_weights_xe3: the Python-level rank/dtype/
# shape/activation_dtype checks that run before the device op above.
# =============================================================================

_PREPACK_WRAPPER_MUTATIONS = (
    "none", "2d", "4d", "unsupported_dtype", "n_not_mult_16", "k_zero",
    "bad_activation_pair", "4bit_with_bf16_activation", "cpu_device",
)

# Exception type each mutation's own check raises (see
# deepklox/moe_weights.py).
_PREPACK_WRAPPER_EXCEPTION = {
    "2d": ValueError,                         # b.dim() != 3
    "4d": ValueError,                         # b.dim() != 3
    "unsupported_dtype": TypeError,           # element_size() bits not in (8, 16)
    "n_not_mult_16": ValueError,               # _check_shape: N % 16 != 0
    "k_zero": ValueError,                      # _check_shape: K <= 0
    "bad_activation_pair": ValueError,         # _placement: no kernel for the pair
    "4bit_with_bf16_activation": ValueError,   # _placement: bf16 is not an 8-bit
                                                # activation dtype a 4-bit weight
                                                # can be placed for
}

# Exception message fragment each mutation's own check raises (see
# deepklox/moe_weights.py; same checks the comments on
# _PREPACK_WRAPPER_EXCEPTION above cite). bad_activation_pair and
# 4bit_with_bf16_activation both fall through _placement's final raise, so
# they share a fragment; n_not_mult_16 and k_zero both fail the same
# _check_shape call, so they share one too.
_PREPACK_WRAPPER_MESSAGE = {
    "2d": re.escape("expert weights must be 3D"),
    "4d": re.escape("expert weights must be 3D"),
    "unsupported_dtype": re.escape("unsupported expert weight dtype"),
    "n_not_mult_16": re.escape("need N % 16 == 0 and K > 0"),
    "k_zero": re.escape("need N % 16 == 0 and K > 0"),
    "bad_activation_pair": re.escape("no Xe3 moe_gemm kernel takes"),
    "4bit_with_bf16_activation": re.escape("no Xe3 moe_gemm kernel takes"),
}
assert set(_PREPACK_WRAPPER_MESSAGE) == set(_PREPACK_WRAPPER_EXCEPTION), (
    "every _PREPACK_WRAPPER_EXCEPTION entry needs a matching "
    "_PREPACK_WRAPPER_MESSAGE fragment"
)

# Mutations that are legitimately accepted, each with the reason it belongs
# here instead of in the exception map above.
_PREPACK_WRAPPER_SUCCESS = {
    # b.device.type != "xpu" routes to _prepack_moe_weights_torch, the
    # documented CPU fallback pack (also this module's own test oracle for
    # the device pack); it is a normal code path, not an error state.
    "cpu_device",
}


@pytest.mark.parametrize("seed", SEEDS)
def test_prepack_moe_weights_xe3_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    e = rng.choice(_SMALL_DIMS)
    n = rng.choice([16, 32, 48])
    k = rng.choice(_SMALL_DIMS)
    dtype = rng.choice([torch.bfloat16, torch.float8_e4m3fn, torch.uint8])
    activation_dtype = None
    mutation = rng.choice(_PREPACK_WRAPPER_MUTATIONS)
    applied = mutation

    if dtype is torch.uint8:
        b = torch.randint(0, 256, (e, n, k), device="xpu", dtype=torch.uint8)
    else:
        b = (torch.randn(e, n, k) * 0.1).to(dtype).to("xpu")

    if mutation == "none":
        if dtype is torch.uint8:
            # Randomize the activation pairing within the valid set: every
            # one of these is a real, legal Xe3 kernel pair (see
            # deepklox/moe_weights.py's _placement docstring).
            activation_dtype = rng.choice(
                [None, torch.uint8, torch.float8_e4m3fn, torch.int8]
            )
    elif mutation == "2d":
        b = b[0]
    elif mutation == "4d":
        b = b.unsqueeze(0)
    elif mutation == "unsupported_dtype":
        b = torch.randn(e, n, k, device="xpu", dtype=torch.float32)
    elif mutation == "n_not_mult_16":
        if b.shape[1] > 0:
            b = b[:, :1]  # N == 1, not a multiple of 16
        else:
            applied = "none"
    elif mutation == "k_zero":
        b = b[:, :, :0]
    elif mutation == "bad_activation_pair":
        activation_dtype = torch.int32
    elif mutation == "4bit_with_bf16_activation":
        if dtype is torch.uint8:
            activation_dtype = torch.bfloat16
        else:
            applied = "none"
    elif mutation == "cpu_device":
        b = b.cpu()

    def call():
        return prepack_moe_weights_xe3(b, activation_dtype=activation_dtype)

    if applied not in ("none", *_PREPACK_WRAPPER_SUCCESS):
        with pytest.raises(
            _PREPACK_WRAPPER_EXCEPTION[applied], match=_PREPACK_WRAPPER_MESSAGE[applied]
        ):
            call()
        return

    out = call()
    if out.is_xpu:
        torch.xpu.synchronize()
    assert out.dim() == 3
    assert out.dtype == b.dtype
    assert out.device == b.device
    bits = 4 if b.dtype is torch.uint8 else b.element_size() * 8
    expected_k = prepacked_k_xe3(bits, b.shape[2] * (2 if bits == 4 else 1))
    expected_k_stored = expected_k // 2 if bits == 4 else expected_k
    assert out.shape == (b.shape[0], b.shape[1], expected_k_stored)


# =============================================================================
# deepklox.moe_gemm (the public wrapper): the Python checks in
# moe_gemm_interface.py plus the dtype dispatch in
# grouped_gemm_xe3_interface.hpp, reached through the public entry point.
# =============================================================================


def _wrapper_bf16_case(rng):
    counts = list(rng.choice([(8,), (8, 3), (0, 8), (16,), (4, 4, 4)]))
    n, k = rng.choice([32, 64]), rng.choice([16, 32, 64])
    num_experts = len(counts)
    total = sum(counts)
    a = torch.randn(total, k, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(num_experts, n, k, device="xpu", dtype=torch.bfloat16) * 0.1
    return a, b, counts, n, k


def _wrapper_fp8_tensor_case(rng):
    counts = list(rng.choice([(8,), (8, 3), (16,)]))
    n, k = rng.choice([32, 64]), rng.choice([16, 32, 64])
    num_experts, total = len(counts), sum(counts)
    a_f32 = torch.randn(total, k) * 0.1
    b_f32 = torch.randn(num_experts, n, k) * 0.1
    a_fp8 = a_f32.to(torch.float8_e4m3fn).to("xpu")
    b_fp8 = b_f32.to(torch.float8_e4m3fn).to("xpu")
    m_counts = _counts_tensor(counts)
    a_scale_f = _pow2_scale((total,)).to("xpu")
    b_scale_f = _pow2_scale((num_experts,)).to("xpu")
    a_scale, b_scale = pack_moe_scales_xe3(
        a_scale_f.to(torch.float8_e8m0fnu), b_scale_f.to(torch.float8_e8m0fnu),
        m_counts, n, k, num_experts, is_tensor=True,
    )
    # Reference on the fp8-rounded values, as test_moe_gemm_xe3.py does: the
    # kernel cannot see the fp32 inputs, only their e4m3 rounding.
    ref = _ref_gemm_loop(
        a_fp8.float() * a_scale_f[:, None], b_fp8.float(),
        _offsets_from_counts(counts), scales=b_scale_f,
    ).to(torch.bfloat16)
    return a_fp8, b_fp8, m_counts, a_scale, b_scale, n, k, ref


_WRAPPER_MUTATIONS = (
    "none", "unsupported_dtype_pair", "missing_scales", "unexpected_scales",
    "wrong_scale_dtype", "scales_on_cpu", "non_contiguous_scales",
    "m_counts_wrong_dim", "m_counts_wrong_dtype", "b_wrong_rank",
    "out_dtype_not_bf16", "uniform_m_negative",
)

# Exception type each mutation's own check raises: RuntimeError for the
# TORCH_CHECK dtype-dispatch / scale checks in grouped_gemm_xe3_interface.hpp
# and the output-dtype check reached through _C.moe_gemm; ValueError for the
# plain-Python checks in moe_gemm_interface.py.
_WRAPPER_EXCEPTION = {
    "unsupported_dtype_pair": RuntimeError,
    "missing_scales": RuntimeError,
    "unexpected_scales": RuntimeError,
    "wrong_scale_dtype": RuntimeError,
    "scales_on_cpu": RuntimeError,
    "non_contiguous_scales": RuntimeError,
    "m_counts_wrong_dim": ValueError,
    "m_counts_wrong_dtype": ValueError,
    "b_wrong_rank": ValueError,
    "out_dtype_not_bf16": RuntimeError,
    "uniform_m_negative": ValueError,
}

# Exception message fragment each mutation's own check raises (see the
# comments above _WRAPPER_EXCEPTION and, for m_counts_wrong_dim/dtype and
# b_wrong_rank, moe_gemm_interface.py's plain-Python checks).
# m_counts_wrong_dim and m_counts_wrong_dtype share one _moe_gemm check (dim
# or dtype), so they share a fragment.
_WRAPPER_MESSAGE = {
    "unsupported_dtype_pair": re.escape("xe3 moe_gemm supports bf16"),
    "missing_scales": re.escape("fp8 moe_gemm requires a_scale and b_scale"),
    "unexpected_scales": re.escape("bf16 path takes no scales"),
    "wrong_scale_dtype": re.escape("got a_scale="),
    "scales_on_cpu": re.escape("must be on A's XPU device"),
    "non_contiguous_scales": re.escape("must be contiguous"),
    "m_counts_wrong_dim": re.escape("m_counts must be 1D int32"),
    "m_counts_wrong_dtype": re.escape("m_counts must be 1D int32"),
    "b_wrong_rank": re.escape("b must be 3D"),
    "out_dtype_not_bf16": re.escape("writes bf16 output"),
    "uniform_m_negative": re.escape("uniform_m must be >= 0"),
}
assert set(_WRAPPER_MESSAGE) == set(_WRAPPER_MUTATIONS) - {"none"}, (
    "every non-'none' _WRAPPER_MUTATIONS entry needs a _WRAPPER_MESSAGE fragment"
)


@pytest.mark.parametrize("seed", SEEDS)
def test_moe_gemm_wrapper_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    mutation = rng.choice(_WRAPPER_MUTATIONS)
    use_fp8 = rng.random() < 0.5 and mutation in (
        "none", "wrong_scale_dtype", "scales_on_cpu", "non_contiguous_scales",
        "missing_scales",
    )

    kwargs = dict(out_dtype=None, uniform_m=None)
    if use_fp8:
        a, b, m_counts, a_scale, b_scale, n, k, ref = _wrapper_fp8_tensor_case(rng)
        b = prepack_moe_weights_xe3(b)
        kwargs.update(a_scale=a_scale, b_scale=b_scale)
        atol = 8e-2
    else:
        a, b_plain, counts, n, k = _wrapper_bf16_case(rng)
        b = prepack_moe_weights_xe3(b_plain)
        m_counts = _counts_tensor(counts)
        ref = _ref_gemm_loop(a, b_plain, _offsets_from_counts(counts))
        atol = 3e-2

    applied = mutation
    if mutation == "none":
        pass
    elif mutation == "unsupported_dtype_pair":
        # k must stay a multiple of 64: grouped_gemm_xe3_interface.hpp picks
        # the fp8-e4m3 byte formula for this (int8, int8) pair's B_K_stored,
        # which pads K to whole 2-atom groups (64); any other k would fail that
        # stray "B.size(2) must be the prepacked K" check before ever reaching
        # the dtype-dispatch "supports bf16 / fp8-e4m3 / ..." check this
        # mutation is named for.
        safe_k = k if k % 64 == 0 else 64
        total = a.shape[0]
        a = torch.randint(-128, 128, (total, safe_k), device="xpu", dtype=torch.int8)
        b = torch.randint(
            -128, 128, (m_counts.shape[0], n, safe_k), device="xpu", dtype=torch.int8
        )
        kwargs.pop("a_scale", None)
        kwargs.pop("b_scale", None)
    elif mutation == "missing_scales":
        if "a_scale" in kwargs:
            kwargs.pop("a_scale", None)
            kwargs.pop("b_scale", None)
        else:
            applied = "none"
    elif mutation == "unexpected_scales":
        # Only meaningful on the bf16 path (no scales expected at all): if
        # fp8 was picked, a_scale/b_scale are already present and real, and
        # overwriting both with the same bogus 1-element tensor keeps their
        # dtypes in sync, so grouped_gemm_xe3_interface.hpp's dtype dispatch
        # (keyed off a_scale's own dtype/rank) just reselects a different
        # scaling mode instead of hitting the "unexpected scales" case this
        # mutation is named for -- see check_packed_scales's numel check.
        if "a_scale" not in kwargs:
            kwargs["a_scale"] = torch.ones(1, device="xpu")
            kwargs["b_scale"] = torch.ones(1, device="xpu")
        else:
            applied = "none"
    elif mutation == "wrong_scale_dtype":
        if "a_scale" in kwargs:
            # Only a_scale: converting both to float32 keeps them in sync
            # with each other, so grouped_gemm_xe3_interface.hpp's dtype
            # dispatch (a_scale->scalar_type() == kFloat) just reselects the
            # fp8_block_moe path instead of reaching check_packed_scales's
            # scalar_type mismatch this mutation is named for. half() is
            # neither kFloat (so the tensor-scale path stays selected) nor
            # the correct e8m0fnu store type.
            kwargs["a_scale"] = kwargs["a_scale"].half()
        else:
            applied = "none"
    elif mutation == "scales_on_cpu":
        if "a_scale" in kwargs:
            kwargs["a_scale"] = kwargs["a_scale"].cpu()
        else:
            applied = "none"
    elif mutation == "non_contiguous_scales":
        if "a_scale" in kwargs:
            # Same values, same 1D shape (the tensor-scale path's packed_a is
            # 1D), stride 2: a real non-contiguity, not a reshape.
            kwargs["a_scale"] = kwargs["a_scale"].repeat(2)[::2]
        else:
            applied = "none"
    elif mutation == "m_counts_wrong_dim":
        m_counts = m_counts.unsqueeze(0)
    elif mutation == "m_counts_wrong_dtype":
        m_counts = m_counts.long()
    elif mutation == "b_wrong_rank":
        b = b[0]
    elif mutation == "out_dtype_not_bf16":
        kwargs["out_dtype"] = torch.float32
    elif mutation == "uniform_m_negative":
        kwargs["uniform_m"] = -1

    def call():
        return moe_gemm(a, b, m_counts=m_counts, **kwargs)

    if applied != "none":
        with pytest.raises(_WRAPPER_EXCEPTION[applied], match=_WRAPPER_MESSAGE[applied]):
            call()
        return

    out = call()
    torch.xpu.synchronize()
    assert out.dtype == torch.bfloat16
    assert out.shape[0] == a.shape[0]
    assert out.shape[1] == n
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= atol, "moe_gemm wrapper output vs reference"


# =============================================================================
# deepklox.moe_scales.pack_moe_scales_xe3: every ValueError it raises, always
# checked (not gated by DEEPKLOX_MOE_VALIDATE), so m_counts VALUES are randomly broken
# freely here (see module docstring). Every raise in this function is a
# ValueError (see its docstring's Raises section), so every non-"none"
# mutation below is checked with pytest.raises(ValueError).
# =============================================================================

_PACK_SCALES_MUTATIONS = (
    "none", "n_zero", "k_zero", "num_experts_zero", "m_counts_wrong_rank",
    "m_counts_wrong_length", "m_counts_negative", "m_counts_wrong_sum",
    "scale_dtype_mismatch", "scale_device_mismatch", "a_scale_wrong_size",
    "b_scale_wrong_size", "is_tensor_mismatch",
)

# Exception message fragment each mutation's own check raises (see
# deepklox/moe_scales.py's pack_moe_scales_xe3, in the order its checks run).
# n_zero and k_zero share the n/k/num_experts positivity check with
# num_experts_zero; m_counts_wrong_rank and m_counts_wrong_length share the
# m_counts shape check. Every raise here is a ValueError (see the module's
# docstring), so every non-"none" mutation is checked with that type.
_PACK_SCALES_MESSAGE = {
    "n_zero": re.escape("n, k and num_experts must be positive"),
    "k_zero": re.escape("n, k and num_experts must be positive"),
    "num_experts_zero": re.escape("n, k and num_experts must be positive"),
    "m_counts_wrong_rank": re.escape("m_counts must be 1D with num_experts="),
    "m_counts_wrong_length": re.escape("m_counts must be 1D with num_experts="),
    "m_counts_negative": re.escape("m_counts must be non-negative"),
    "m_counts_wrong_sum": re.escape("m_counts sum to"),
    "scale_dtype_mismatch": re.escape("must share a dtype"),
    "scale_device_mismatch": re.escape("must share a device"),
    "a_scale_wrong_size": re.escape("a_scale has ") + r"\d+" + re.escape(" elements, expected total_m"),
    "b_scale_wrong_size": re.escape("b_scale has ") + r"\d+" + re.escape(" elements"),
    "is_tensor_mismatch": re.escape("a_scale has ") + r"\d+" + re.escape(" elements, expected total_m"),
}
assert set(_PACK_SCALES_MESSAGE) == set(_PACK_SCALES_MUTATIONS) - {"none"}, (
    "every non-'none' _PACK_SCALES_MUTATIONS entry needs a _PACK_SCALES_MESSAGE fragment"
)


@pytest.mark.parametrize("seed", SEEDS)
def test_pack_moe_scales_xe3_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    counts = list(rng.choice([(8,), (8, 8), (4, 4, 4), (0, 16), (1,)]))
    num_experts, total = len(counts), sum(counts)
    n = rng.choice([16, 32])
    mutation = rng.choice(_PACK_SCALES_MUTATIONS)
    applied = mutation
    # is_tensor_mismatch needs ceil(K/32) != 1, which is what actually makes
    # the flipped numel check fail; at K <= 32 the two layouts coincide in
    # element count and the call would (correctly) still succeed.
    k = 64 if mutation == "is_tensor_mismatch" else rng.choice([32, 64])
    is_tensor = rng.choice([True, False])
    m_counts = _counts_tensor(counts)

    if is_tensor:
        a_scale = torch.ones(total, device="xpu", dtype=torch.float8_e8m0fnu)
        b_scale = torch.ones(num_experts, device="xpu", dtype=torch.float8_e8m0fnu)
    else:
        a_scale = torch.ones(total, k // 32, device="xpu", dtype=torch.float8_e8m0fnu)
        b_scale = torch.ones(num_experts, n, k // 32, device="xpu", dtype=torch.float8_e8m0fnu)

    if mutation == "none":
        pass
    elif mutation == "n_zero":
        n = 0
    elif mutation == "k_zero":
        k = 0
    elif mutation == "num_experts_zero":
        num_experts = 0
    elif mutation == "m_counts_wrong_rank":
        m_counts = m_counts.unsqueeze(0)
    elif mutation == "m_counts_wrong_length":
        m_counts = torch.cat([m_counts, m_counts.new_zeros(1)])
    elif mutation == "m_counts_negative":
        if m_counts.numel() > 0:
            m_counts = m_counts.clone()
            m_counts[0] = -1
        else:
            applied = "none"
    elif mutation == "m_counts_wrong_sum":
        if m_counts.numel() > 0:
            m_counts = m_counts.clone()
            m_counts[0] = m_counts[0] + 1
        else:
            applied = "none"
    elif mutation == "scale_dtype_mismatch":
        b_scale = b_scale.float()
    elif mutation == "scale_device_mismatch":
        b_scale = b_scale.cpu()
    elif mutation == "a_scale_wrong_size":
        if a_scale.numel() > 0:
            # Same rows (so the m_counts sum still matches), twice the columns.
            a_scale = a_scale.reshape(a_scale.shape[0], -1).repeat(1, 2)
        else:
            applied = "none"
    elif mutation == "b_scale_wrong_size":
        if b_scale.numel() > 0:
            b_scale = b_scale.flatten()[:-1].contiguous()
        else:
            applied = "none"
    elif mutation == "is_tensor_mismatch":
        is_tensor = not is_tensor

    def call():
        return pack_moe_scales_xe3(a_scale, b_scale, m_counts, n, k, num_experts,
                                    is_tensor=is_tensor)

    if applied != "none":
        with pytest.raises(ValueError, match=_PACK_SCALES_MESSAGE[applied]):
            call()
        return

    packed_a, packed_b = call()
    assert packed_a.dtype == a_scale.dtype
    assert packed_b.dtype == b_scale.dtype
    assert packed_a.device == a_scale.device
    assert packed_a.dim() == (1 if is_tensor else 2)


# =============================================================================
# deepklox.moe_probe._moe_gemm_probe: the MidTiling / MemoryConfig knobs, both
# valid and out-of-range int values, through the public probing entry point.
# The docstring guarantees these never change the result, so every
# successful case here is checked against the reference, never skipped.
# =============================================================================

_VALID_MID_TILING = [int(v) for v in MidTiling]
_VALID_MEMORY_CONFIG = [int(v) for v in MemoryConfig]
_INVALID_MID_TILING = (-1, 3)
_INVALID_MEMORY_CONFIG = (-1, 3)

# ../csrc/grouped_gemm/grouped_gemm.cpp checks mid_tiling before
# memory_config, so an invalid mid_tiling wins whenever both are invalid.
_PROBE_MESSAGE = {
    "invalid_mid": re.escape("mid_tiling must be MidTiling"),
    "invalid_memory": re.escape("memory_config must be MemoryConfig"),
}
assert set(_PROBE_MESSAGE) == {"invalid_mid", "invalid_memory"}


@pytest.mark.parametrize("seed", SEEDS)
def test_moe_gemm_probe_bad_input_parameters(seed):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    counts = list(rng.choice([(8,), (8, 3), (200, 8), (4, 4, 4)]))
    n, k = rng.choice([32, 64]), rng.choice([16, 32, 64])
    num_experts, total = len(counts), sum(counts)
    a = torch.randn(total, k, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(num_experts, n, k, device="xpu", dtype=torch.bfloat16) * 0.1
    m_counts = _counts_tensor(counts)

    invalid_mid = rng.random() < 0.3
    invalid_memory = rng.random() < 0.3
    mid_tiling = rng.choice(_INVALID_MID_TILING) if invalid_mid else rng.choice(_VALID_MID_TILING)
    memory_config = (
        rng.choice(_INVALID_MEMORY_CONFIG) if invalid_memory else rng.choice(_VALID_MEMORY_CONFIG)
    )
    uniform_m = None
    if len(set(counts)) == 1 and rng.random() < 0.5:
        uniform_m = counts[0]

    def call():
        return _moe_gemm_probe(
            a, prepack_moe_weights_xe3(b), m_counts=m_counts,
            mid_tiling=mid_tiling, memory_config=memory_config, uniform_m=uniform_m,
        )

    if invalid_mid or invalid_memory:
        applied = "invalid_mid" if invalid_mid else "invalid_memory"
        with pytest.raises(RuntimeError, match=_PROBE_MESSAGE[applied]):
            call()
        return

    out = call()
    torch.xpu.synchronize()
    assert out.dtype == torch.bfloat16
    assert out.shape == (total, n)
    ref = _ref_gemm_loop(a, b, _offsets_from_counts(counts))
    diff = (out.float() - ref.float()).abs()
    assert diff.max().item() <= 3e-2, (
        f"MidTiling={mid_tiling} MemoryConfig={memory_config} changed the result"
    )


# =============================================================================
# m_counts / uniform_m VALUES: only ever mutated under DEEPKLOX_MOE_VALIDATE=1
# (see module docstring) -- the default path never reads them back, so a bad
# value there would read/write out of bounds instead of raising cleanly.
# Every mutation here is invalid by construction, so every case raises
# RuntimeError; there is no "none" baseline in this test.
# =============================================================================

_VALUE_MUTATIONS = (
    "negative_count", "wrong_sum_long", "count_too_large",
    "uniform_m_matches_total_only",
)

# Exception message fragment each mutation's own check raises, in
# validate_counts_on_host's check order (see
# ../csrc/grouped_gemm/xe_3/grouped_gemm_xe3_interface.hpp): per expert, c>=0,
# then c<=total_m, then uniform_m consistency; the sum is checked after the
# loop (counts summing to fewer than A's rows are valid: rows past the sum
# are unused). Every mutation here raises RuntimeError (see the comment
# above _VALUE_MUTATIONS).
_VALUE_MESSAGE = {
    "negative_count": re.escape("m_counts[0] = -1 < 0"),
    "wrong_sum_long": re.escape("m_counts sum to"),
    "count_too_large": re.escape("exceeds A's"),
    "uniform_m_matches_total_only": re.escape("but m_counts[0]"),
}
assert set(_VALUE_MESSAGE) == set(_VALUE_MUTATIONS), (
    "every _VALUE_MUTATIONS entry needs a _VALUE_MESSAGE fragment"
)


@pytest.mark.parametrize("seed", VALUE_SEEDS)
def test_moe_gemm_m_counts_values_bad_input_parameters(seed, monkeypatch):
    rng = random.Random(seed)
    torch.manual_seed(seed)  # tensor data repeats per seed too
    monkeypatch.setenv("DEEPKLOX_MOE_VALIDATE", "1")

    mutation = rng.choice(_VALUE_MUTATIONS)
    if mutation == "uniform_m_matches_total_only":
        # Fixed non-uniform split: [5, 11] passes the cheap row-total check
        # (uniform_m * E == total) but is inconsistent with the real
        # per-expert split, exactly the scenario this mutation needs. A
        # random uniform split (e.g. [8, 8]) would make uniform_m correct
        # and defeat the mutation, so this one does not share the general
        # counts draw below.
        counts = [5, 11]
    elif mutation == "wrong_sum_long":
        # Excludes the single-expert (16,) tuple: incrementing its only
        # count would always push it past total_m, hitting the per-expert
        # bound check (see count_too_large below) before the sum check this
        # mutation is named for -- every multi-expert tuple here keeps the
        # incremented count comfortably under total_m instead.
        counts = list(rng.choice([(8, 8), (5, 11), (4, 4, 4)]))
    else:
        counts = list(rng.choice([(8, 8), (5, 11), (4, 4, 4), (16,)]))
    n, k = rng.choice([32, 64]), rng.choice([16, 32])
    num_experts, total = len(counts), sum(counts)
    a = torch.randn(total, k, device="xpu", dtype=torch.bfloat16) * 0.1
    b = torch.randn(num_experts, n, k, device="xpu", dtype=torch.bfloat16) * 0.1

    uniform_m = None
    bad_counts = list(counts)
    if mutation == "negative_count":
        bad_counts[0] = -1
        if num_experts > 1:
            bad_counts[-1] = total + 1  # keep the (irrelevant) sum simple
    elif mutation == "wrong_sum_long":
        bad_counts[0] = bad_counts[0] + 1
    elif mutation == "count_too_large":
        # Raise count 0 past total_m directly: validate_counts_on_host's
        # per-expert loop checks c[e] <= total_m before the sum is ever
        # checked, so this reaches that bound check first regardless of
        # num_experts. (Setting every count to total_m, as a sum-overflow
        # mutation might, keeps each individual count <= total_m -- which
        # passes the per-count check -- and only the sum check downstream
        # catches it, which is a different check than this mutation names.)
        bad_counts[0] = total + 1
    elif mutation == "uniform_m_matches_total_only":
        # Passes the cheap row-total check (uniform_m * E == total) but is
        # inconsistent with the real per-expert split; only the host
        # validator (not the default path) catches this.
        uniform_m = total // num_experts

    m_counts = _counts_tensor(bad_counts)

    with pytest.raises(RuntimeError, match=_VALUE_MESSAGE[mutation]):
        moe_gemm(a, prepack_moe_weights_xe3(b), m_counts=m_counts, uniform_m=uniform_m)
