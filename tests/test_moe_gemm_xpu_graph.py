# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""deepklox's MoE grouped GEMM (deepklox.moe_gemm) under XPU graph capture/replay.

deepklox/moe_gemm_interface.py forwards straight onto
csrc/grouped_gemm/xe_3/grouped_gemm_xe3_interface.hpp, whose file comment and
detail::run_selected_tile document that the per-expert row counts (m_counts)
live on the device and are never read back on the default (production) path:
DEEPKLOX_MOE_VALIDATE=1 is the only thing that syncs and reads them back, and
this module never sets it. uniform_m, N and K are plain host ints baked into
the launch the same way every call bakes its launch configuration. That makes
one capture of a moe_gemm call replayable with new A data and, for dynamic M,
a redistributed per-expert split (same experts, same total rows) without
recapturing -- unless something on the call path secretly depends on the
counts' values or on launch-to-launch state (e.g. the per-queue tile counter
in MoeQueueSetup, see grouped_gemm_xe3_interface.hpp's moe_setup_for_queue;
it is set up once per queue outside any single launch, so this module warms
up on a side stream before capturing to force that lazily-built state into
existence before the graph exists, exactly like test_flash_mha_graph.py and
test_qsa_tp8.py do for their own one-time setup).

Each (dtype, M-mode) case: capture one moe_gemm call into a graph with
preallocated static A / m_counts / scale / out buffers, replay with the
captured data and check bit-exact agreement with a fresh eager call, then
replay several times with fresh data rewritten in place -- new A values
always, and for dynamic M also a new per-expert split (a permutation of the
same per-expert counts, so the packed scale surface's byte size is unchanged
and the static buffer can be reused) -- checking each replay against both a
fresh eager call and the analytic reference. A last round of replays with no
data changes must keep returning the same bits. A stale host-baked m_counts
read, or a tile counter not reset between launches, would show up here as a
replay that disagrees with the fresh eager/reference result for the new
split while still matching the eager result computed from the stale one.
"""

import pytest
import torch

from deepklox.moe_gemm_interface import moe_gemm
from deepklox.moe_scales import pack_moe_scales_xe3
from deepklox.moe_weights import prepack_moe_weights_xe3

from .mha_test_utils import is_xe3
from .test_moe_gemm_xe3 import (
    _counts_tensor,
    _dequantize_e2m1,
    _expand_k,
    _fp32_scale,
    _k_groups,
    _offsets_from_counts,
    _pow2_scale,
    _ref_gemm_loop,
)

pytestmark = [
    pytest.mark.skipif(
        not is_xe3(), reason="deepklox.moe_gemm is Xe3 (CRI) only."
    ),
    pytest.mark.skipif(
        not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
    ),
]


# --- Per-dtype case builders -------------------------------------------------
#
# Each dtype provides build_b (the fixed expert weights and their scale,
# built once per test and never rewritten across replays) and build_a (the
# per-call activations, m_counts and A scale, rebuilt fresh for every replay
# step) plus compute_ref (the analytic reference for a given A/B pair). A
# zero-row dummy a_scale / all-zero m_counts feeds the one shared pack_moe_scales_xe3 call in
# build_b purely to extract the B-side packed surface, which pack_moe_scales
# computes independently of the A-side counts; see deepklox/moe_scales.py.


def _prepack(b, gate_up):
    return prepack_moe_weights_xe3(b, gate_up=gate_up)


def _bf16_build_b(num_experts, N, K, gate_up=False):
    b_f32 = torch.randn(num_experts, N, K, dtype=torch.bfloat16) * 0.1
    return _prepack(b_f32.to("xpu"), gate_up), b_f32.float(), None, None


def _bf16_build_a(counts, N, K, b_scale_f, num_experts):
    total = sum(counts)
    a = torch.randn(total, K, dtype=torch.bfloat16) * 0.1
    return a.to("xpu"), a.float(), None, None, _counts_tensor(counts)


def _bf16_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K, bias=None):
    return _ref_gemm_loop(a_ref, b_ref, _offsets_from_counts(counts), bias=bias)


def _fp8_tensor_build_b(num_experts, N, K):
    b_fp8 = (torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1).to(
        torch.float8_e4m3fn
    )
    b_scale_f = _pow2_scale((num_experts,))
    dummy_a_scale = torch.zeros(0, dtype=torch.float8_e8m0fnu, device="xpu")
    dummy_m_counts = torch.zeros(num_experts, dtype=torch.int32, device="xpu")
    _, packed_b = pack_moe_scales_xe3(
        dummy_a_scale, b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        dummy_m_counts, N, K, num_experts, is_tensor=True,
    )
    return prepack_moe_weights_xe3(b_fp8.to("xpu")), b_fp8.float(), packed_b, b_scale_f


def _fp8_tensor_build_a(counts, N, K, b_scale_f, num_experts):
    total = sum(counts)
    m_counts = _counts_tensor(counts)
    a_fp8 = (torch.randn(total, K, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn)
    a_scale_f = _pow2_scale((total,))
    packed_a, _ = pack_moe_scales_xe3(
        a_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        m_counts, N, K, num_experts, is_tensor=True,
    )
    return a_fp8.to("xpu"), a_fp8.float(), packed_a, a_scale_f, m_counts


def _fp8_tensor_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K, bias=None):
    a_deq = a_ref * a_scale_f[:, None]
    return _ref_gemm_loop(
        a_deq, b_ref, _offsets_from_counts(counts), scales=b_scale_f, bias=bias
    )


def _fp8_tensor_fp32_build_b(num_experts, N, K):
    b_fp8 = (torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1).to(
        torch.float8_e4m3fn
    )
    b_scale_f = _fp32_scale(num_experts)
    return (
        prepack_moe_weights_xe3(b_fp8.to("xpu")),
        b_fp8.float(),
        b_scale_f.to("xpu"),
        b_scale_f,
    )


def _fp8_tensor_fp32_build_a(counts, N, K, b_scale_f, num_experts):
    # A fresh A scale per call: a replay must read the captured buffer's new value.
    a_fp8 = (torch.randn(sum(counts), K, dtype=torch.float32) * 0.1).to(
        torch.float8_e4m3fn
    )
    a_scale_f = _fp32_scale(1)
    return (
        a_fp8.to("xpu"),
        a_fp8.float(),
        a_scale_f.to("xpu"),
        a_scale_f,
        _counts_tensor(counts),
    )


def _fp8_tensor_fp32_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K, bias=None):
    return _ref_gemm_loop(
        a_ref * a_scale_f,
        b_ref,
        _offsets_from_counts(counts),
        scales=b_scale_f,
        bias=bias,
    ).to(torch.bfloat16)


def _mxfp8_build_b(num_experts, N, K, gate_up=False):
    b_fp8 = (torch.randn(num_experts, N, K, dtype=torch.float32) * 0.1).to(
        torch.float8_e4m3fn
    )
    b_scale_f = _pow2_scale((num_experts, N, _k_groups(K)))
    dummy_a_scale = torch.zeros(0, _k_groups(K), dtype=torch.float8_e8m0fnu, device="xpu")
    dummy_m_counts = torch.zeros(num_experts, dtype=torch.int32, device="xpu")
    _, packed_b = pack_moe_scales_xe3(
        dummy_a_scale, b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        dummy_m_counts, N, K, num_experts, is_tensor=False, gate_up=gate_up,
    )
    return _prepack(b_fp8.to("xpu"), gate_up), b_fp8.float(), packed_b, b_scale_f


def _mxfp8_build_a(counts, N, K, b_scale_f, num_experts):
    total = sum(counts)
    m_counts = _counts_tensor(counts)
    a_fp8 = (torch.randn(total, K, dtype=torch.float32) * 0.1).to(torch.float8_e4m3fn)
    a_scale_f = _pow2_scale((total, _k_groups(K)))
    packed_a, _ = pack_moe_scales_xe3(
        a_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        m_counts, N, K, num_experts, is_tensor=False,
    )
    return a_fp8.to("xpu"), a_fp8.float(), packed_a, a_scale_f, m_counts


def _mxfp8_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K, bias=None):
    a_deq = a_ref * _expand_k(a_scale_f, K)
    b_deq = b_ref * _expand_k(b_scale_f, K)
    return _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts), bias=bias)


def _mxfp4_build_b(num_experts, N, K):
    b_packed = torch.randint(0, 256, (num_experts, N, K // 2), dtype=torch.uint8)
    b_scale_f = _pow2_scale((num_experts, N, _k_groups(K)))
    dummy_a_scale = torch.zeros(0, _k_groups(K), dtype=torch.float8_e8m0fnu, device="xpu")
    dummy_m_counts = torch.zeros(num_experts, dtype=torch.int32, device="xpu")
    _, packed_b = pack_moe_scales_xe3(
        dummy_a_scale, b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        dummy_m_counts, N, K, num_experts, is_tensor=False,
    )
    return (
        prepack_moe_weights_xe3(b_packed.to("xpu")),
        _dequantize_e2m1(b_packed),
        packed_b,
        b_scale_f,
    )


def _mxfp4_build_a(counts, N, K, b_scale_f, num_experts):
    total = sum(counts)
    m_counts = _counts_tensor(counts)
    a_packed = torch.randint(0, 256, (total, K // 2), dtype=torch.uint8)
    a_scale_f = _pow2_scale((total, _k_groups(K)))
    packed_a, _ = pack_moe_scales_xe3(
        a_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        b_scale_f.to(torch.float8_e8m0fnu).to("xpu"),
        m_counts, N, K, num_experts, is_tensor=False,
    )
    return a_packed.to("xpu"), _dequantize_e2m1(a_packed), packed_a, a_scale_f, m_counts


def _mxfp4_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K, bias=None):
    a_deq = a_ref * _expand_k(a_scale_f, K)
    b_deq = b_ref * _expand_k(b_scale_f, K)
    return _ref_gemm_loop(a_deq, b_deq, _offsets_from_counts(counts), bias=bias)


# name -> (build_b, build_a, compute_ref (fp32), (rtol, atol)); tolerances match the
# matching TestMoeGemm* case in test_moe_gemm_xe3.py.
CASES = {
    "bf16": (_bf16_build_b, _bf16_build_a, _bf16_ref, (3e-2, 3e-2)),
    "fp8_tensor_e4m3": (
        _fp8_tensor_build_b, _fp8_tensor_build_a, _fp8_tensor_ref, (8e-2, 8e-2)
    ),
    "fp8_tensor_fp32_e4m3": (
        _fp8_tensor_fp32_build_b,
        _fp8_tensor_fp32_build_a,
        _fp8_tensor_fp32_ref,
        (8e-2, 8e-2),
    ),
    "mxfp8_e4m3": (_mxfp8_build_b, _mxfp8_build_a, _mxfp8_ref, (8e-2, 8e-2)),
    "mxfp4_e2m1": (_mxfp4_build_b, _mxfp4_build_a, _mxfp4_ref, (3e-2, 8e-2)),
}

_N, _K = 128, 128

# Dynamic M (no uniform_m hint): a permutation of the same per-expert counts
# keeps the packed A-scale surface's byte size unchanged (its size depends
# only on the multiset of counts, not their per-expert order -- see
# deepklox/moe_scales.py's round_up-per-expert padding), so the static buffer
# captured for the first split can be reused for a genuinely different split.
_DYNAMIC_INITIAL = [5, 11, 3]
_DYNAMIC_REPLAYS = [[11, 3, 5], [3, 5, 11]]

# Uniform M (uniform_m hint): the hint itself is a host int baked into the
# capture, so every replay keeps the same per-expert count; only A's values
# change.
_UNIFORM_COUNTS = [8, 8, 8]
_UNIFORM_M = 8

M_MODES = {
    "dynamic_m": dict(
        initial_counts=_DYNAMIC_INITIAL, replay_counts=_DYNAMIC_REPLAYS, uniform_m=None
    ),
    "uniform_m": dict(
        initial_counts=_UNIFORM_COUNTS,
        replay_counts=[_UNIFORM_COUNTS, _UNIFORM_COUNTS],
        uniform_m=_UNIFORM_M,
    ),
}


def _gate_up_ref(ref):
    half = ref.shape[1] // 2
    return torch.nn.functional.silu(ref[:, :half]) * ref[:, half:]


def _new_bias(num_experts, N):
    # Several times the product's spread (|a @ b.T| ~ 0.1 at these shapes), so a replay
    # that drops the bias, or reads a stale one, fails the reference compare.
    return torch.randn(num_experts, N, device="xpu")


def _capture_and_check(build_b, build_a, compute_ref, tol, *, N, K,
                       initial_counts, uniform_m, replay_counts, with_bias=False,
                       gate_up=False):
    num_experts = len(initial_counts)
    b_prepacked, b_ref, b_scale, b_scale_f = (
        build_b(num_experts, N, K, gate_up=True) if gate_up else build_b(num_experts, N, K)
    )
    a, a_ref, a_scale, a_scale_f, m_counts = build_a(
        initial_counts, N, K, b_scale_f, num_experts
    )
    out = torch.empty(a.shape[0], N // 2 if gate_up else N, dtype=torch.bfloat16, device="xpu")
    # The fp32 [E, N] epilogue bias, a static buffer like A: the bias kernels capture its
    # pointer, and each replay step rewrites its values in place.
    bias = _new_bias(num_experts, N) if with_bias else None

    def run():
        if gate_up:
            return moe_gemm(a, b_prepacked, a_scale, b_scale, m_counts=m_counts,
                            uniform_m=uniform_m, out=out, activation="silu")
        return moe_gemm(
            a, b_prepacked, a_scale=a_scale, b_scale=b_scale,
            m_counts=m_counts, bias=bias, uniform_m=uniform_m, out=out,
        )

    # Warm up allocations and the one-time per-queue setup (MoeQueueSetup) on
    # a side stream before capture, as test_flash_mha_graph.py / test_qsa_tp8.py do.
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        for _ in range(3):
            run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        static_out = run()

    for step, counts in enumerate([initial_counts] + list(replay_counts)):
        if step > 0:
            # Rewrite the static buffers in place: new A values, and (dynamic
            # M only) a new per-expert split with the same total rows.
            new_a, a_ref, new_a_scale, a_scale_f, new_m_counts = build_a(
                counts, N, K, b_scale_f, num_experts
            )
            a.copy_(new_a)
            m_counts.copy_(new_m_counts)
            if a_scale is not None:
                a_scale.copy_(new_a_scale)
            if bias is not None:
                bias.copy_(_new_bias(num_experts, N))
        graph.replay()
        torch.xpu.synchronize()
        got = static_out.clone()
        expected = run().clone()
        torch.testing.assert_close(got, expected, atol=0.0, rtol=0.0)
        ref = compute_ref(a_ref, a_scale_f, b_ref, b_scale_f, counts, K,
                          bias=None if bias is None else bias.cpu())
        if gate_up:
            ref = _gate_up_ref(ref)
        torch.testing.assert_close(
            got.float(), ref.float().to(got.device), rtol=tol[0], atol=tol[1],
            msg=lambda m, counts=counts: f"counts={counts}: {m}",
        )

    # Several replays in a row with unchanged data must give the same result.
    first = static_out.clone()
    for _ in range(3):
        graph.replay()
        torch.xpu.synchronize()
        torch.testing.assert_close(static_out, first, atol=0.0, rtol=0.0)

    torch.xpu.empty_cache()


@pytest.mark.parametrize("mode", list(M_MODES))
@pytest.mark.parametrize("dtype_name", list(CASES))
def test_moe_gemm_xpu_graph_replay(dtype_name, mode):
    torch.manual_seed(0)
    build_b, build_a, compute_ref, tol = CASES[dtype_name]
    m_mode = M_MODES[mode]
    _capture_and_check(
        build_b, build_a, compute_ref, tol, N=_N, K=_K,
        initial_counts=m_mode["initial_counts"],
        uniform_m=m_mode["uniform_m"],
        replay_counts=m_mode["replay_counts"],
    )


# The epilogue-bias kernels: the bias rows are read from the captured bias pointer, so a
# replay must add the bias buffer's current values (rewritten in place between replays), for
# the bias pass (bf16) and the bias added inside the scaled store's bf16 conversion (mxfp8).
@pytest.mark.parametrize("mode", list(M_MODES))
@pytest.mark.parametrize("dtype_name", ["bf16", "mxfp8_e4m3"])
def test_moe_gemm_xpu_graph_replay_bias(dtype_name, mode):
    torch.manual_seed(0)
    build_b, build_a, compute_ref, tol = CASES[dtype_name]
    m_mode = M_MODES[mode]
    _capture_and_check(
        build_b, build_a, compute_ref, tol, N=_N, K=_K,
        initial_counts=m_mode["initial_counts"],
        uniform_m=m_mode["uniform_m"],
        replay_counts=m_mode["replay_counts"],
        with_bias=True,
    )


# The fused gate/up GEMM (moe_gemm activation="silu"): gate/up-packed weights and scales, an [M, N / 2]
# output; replays must match eager and silu(gate) * up of the reference.
@pytest.mark.parametrize("mode", list(M_MODES))
@pytest.mark.parametrize("dtype_name", ["bf16", "mxfp8_e4m3"])
def test_moe_gemm_xpu_graph_replay_gate_up(dtype_name, mode):
    torch.manual_seed(0)
    build_b, build_a, compute_ref, tol = CASES[dtype_name]
    m_mode = M_MODES[mode]
    _capture_and_check(
        build_b, build_a, compute_ref, tol, N=_N, K=_K,
        initial_counts=m_mode["initial_counts"],
        uniform_m=m_mode["uniform_m"],
        replay_counts=m_mode["replay_counts"],
        gate_up=True,
    )
