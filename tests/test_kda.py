# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import itertools
import json
import math
import os
import statistics
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from deepklox import _C, kda_decode, kda_mtp, kda_prefill

try:
    from .utils import get_test_scope
except ImportError:  # run as a script: python tests/test_kda.py
    from utils import get_test_scope

CI_SCOPE = get_test_scope() == "ci"

# The KDA ops check the device at run time (is_xe3p_arch); on another XPU
# they raise before any shape check, so skip instead of failing.
pytestmark = pytest.mark.skipif(
    not (
        torch.xpu.is_available()
        and hasattr(_C, "is_xe3p")
        and _C.is_xe3p()
    ),
    reason="KDA kernels are Xe3P-only",
)


@pytest.fixture
def default_prefill_backend(monkeypatch):
    """Run the test on DEEPKLOX_KDA_PREFILL_BACKEND=default."""
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "default")


def scoped(full, ci):
    """Parameters for the full scope, or the smaller ci-scope subset."""
    return ci if CI_SCOPE else full


STATE_DTYPES = scoped(
    [pytest.param(torch.float32, id="fp32"), pytest.param(torch.bfloat16, id="bf16")],
    [pytest.param(torch.bfloat16, id="bf16")],
)


def kda_reference(
    q,
    k,
    v,
    g,
    beta,
    cu_seqlens,
    A_log,
    dt_bias,
    initial_state,
    lower_bound,
    scale=None,
    use_qk_l2norm=True,
):
    q_f = q.float()
    k_f = k.float()
    if use_qk_l2norm:
        q_f = F.normalize(q_f, dim=-1, eps=1e-6)
        k_f = F.normalize(k_f, dim=-1, eps=1e-6)
    scale = q.shape[-1] ** -0.5 if scale is None else scale
    gate_input = g.float() + dt_bias.unsqueeze(0)
    coefficient = A_log.exp().view(1, -1, 1)
    if lower_bound is None:
        gate = -coefficient * F.softplus(gate_input)
    else:
        gate = lower_bound * torch.sigmoid(coefficient * gate_input)
    decay = gate.exp()
    beta_f = beta.float().sigmoid()

    state = initial_state.clone()
    output = torch.empty_like(q)
    offsets = cu_seqlens.cpu().tolist()
    for batch, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        for token in range(begin, end):
            decayed = state[batch].float() * decay[token].unsqueeze(-2)
            prediction = torch.einsum("hvk,hk->hv", decayed, k_f[token])
            residual = v[token].float() - prediction
            updated = decayed + (
                beta_f[token].unsqueeze(-1).unsqueeze(-1)
                * residual.unsqueeze(-1)
                * k_f[token].unsqueeze(-2)
            )
            state[batch] = updated.to(state.dtype)
            output[token] = (
                scale
                * torch.einsum("hvk,hk->hv", state[batch].float(), q_f[token])
            ).to(q.dtype)
    return output, state


def _skip_if_flashkda_forced(head_dim, lower_bound, use_qk_l2norm=True):
    # A forced FlashKDA backend never falls back, so inputs outside its
    # contract (D=128, bounded sigmoid gate, Q/K L2 norm) raise by design.
    backend = os.environ.get("DEEPKLOX_KDA_PREFILL_BACKEND", "")
    if backend in ("", "default"):
        return
    if (head_dim != 128 or lower_bound is None
            or not -5.0 <= lower_bound < 0.0 or not use_qk_l2norm):
        pytest.skip(f"{backend} does not support this input")


def make_inputs(tokens, heads, head_dim):
    torch.manual_seed(7)
    shape = (tokens, heads, head_dim)
    return (
        torch.randn(shape, device="xpu", dtype=torch.bfloat16),
        torch.randn(shape, device="xpu", dtype=torch.bfloat16),
        torch.randn(shape, device="xpu", dtype=torch.bfloat16),
        torch.randn(shape, device="xpu", dtype=torch.bfloat16),
        torch.randn((tokens, heads), device="xpu", dtype=torch.bfloat16),
        torch.randn((heads,), device="xpu", dtype=torch.float32) * 0.1,
        torch.randn((heads, head_dim), device="xpu", dtype=torch.float32) * 0.1,
    )


def benchmark_stateful_ms(fn, state, initial_state, warmup, iters):
    for _ in range(warmup):
        state.copy_(initial_state)
        fn()
    torch.xpu.synchronize()

    starts = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
    for index in range(iters):
        state.copy_(initial_state)
        starts[index].record()
        fn()
        ends[index].record()
    torch.xpu.synchronize()
    return sum(
        start.elapsed_time(end) for start, end in zip(starts, ends)
    ) / iters


def benchmark_ms(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()

    starts = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
    for index in range(iters):
        starts[index].record()
        fn()
        ends[index].record()
    torch.xpu.synchronize()
    return sum(
        start.elapsed_time(end) for start, end in zip(starts, ends)
    ) / iters


def benchmark_stateful_repeat_medians_ms(
    fn, state, initial_state, warmup, iters, repeats
):
    repeat_medians = []
    for _ in range(repeats):
        for _ in range(warmup):
            state.copy_(initial_state)
            fn()
        torch.xpu.synchronize()

        starts = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
        ends = [torch.xpu.Event(enable_timing=True) for _ in range(iters)]
        for index in range(iters):
            state.copy_(initial_state)
            starts[index].record()
            fn()
            ends[index].record()
        torch.xpu.synchronize()
        repeat_medians.append(statistics.median(
            start.elapsed_time(end) for start, end in zip(starts, ends)
        ))
    return repeat_medians


def report_tensor_mismatch(label, actual, expected, rtol, atol):
    difference = (actual.float() - expected.float()).abs()
    tolerance = atol + rtol * expected.float().abs()
    mismatch = difference > tolerance
    mismatch_count = int(mismatch.sum().item())
    max_flat_index = int(difference.reshape(-1).argmax().item())
    coordinates = []
    remainder = max_flat_index
    for dimension in reversed(actual.shape):
        coordinates.append(remainder % dimension)
        remainder //= dimension
    coordinates.reverse()
    index = tuple(coordinates)
    print(
        f"KDA correctness diagnostic {label}: "
        f"mismatches={mismatch_count}/{actual.numel()}, "
        f"max_abs={difference[index].item():.8f}, "
        f"mean_abs={difference.mean().item():.8f}, "
        f"index={index}, actual={actual[index].item():.8f}, "
        f"expected={expected[index].item():.8f}"
    )
    if actual.dim() == 4 and mismatch_count:
        mismatch_indices = mismatch.nonzero()
        by_head = mismatch.sum(dim=(0, 2, 3)).cpu().tolist()
        top_heads = sorted(enumerate(by_head), key=lambda item: item[1], reverse=True)[:5]
        row_mod = torch.bincount(
            mismatch_indices[:, 2] % 16, minlength=16
        ).cpu().tolist()
        column_mod = torch.bincount(
            mismatch_indices[:, 3] % 16, minlength=16
        ).cpu().tolist()
        print(
            f"KDA correctness diagnostic {label}: "
            f"top_heads={top_heads}, row_mod16={row_mod}, "
            f"column_mod16={column_mod}"
        )

def report_prefill_repeatability_mismatch(
    label, actual_output, expected_output, actual_state, expected_state,
    tokens_per_sequence,
):
    output_difference = (actual_output.float() - expected_output.float()).abs()
    output_mismatch = actual_output != expected_output
    output_indices = output_mismatch.nonzero()
    print(
        f"KDA repeatability diagnostic {label}: "
        f"output_mismatches={output_indices.shape[0]}/{actual_output.numel()}, "
        f"output_max_abs={output_difference.max().item():.8f}"
    )
    for coordinates in output_indices[:32].cpu().tolist():
        token, head, value = coordinates
        sequence = token // tokens_per_sequence
        sequence_token = token % tokens_per_sequence
        index = (token, head, value)
        print(
            f"KDA repeatability output: index={index}, sequence={sequence}, "
            f"sequence_token={sequence_token}, "
            f"superchunk={sequence_token // 64}, "
            f"subchunk={(sequence_token % 64) // 16}, "
            f"row16={sequence_token % 16}, value_tile={value // 64}, "
            f"value_mod16={value % 16}, actual={actual_output[index].item():.8f}, "
            f"baseline={expected_output[index].item():.8f}, "
            f"abs={output_difference[index].item():.8f}"
        )

    state_difference = (actual_state.float() - expected_state.float()).abs()
    state_mismatch = actual_state != expected_state
    state_indices = state_mismatch.nonzero()
    print(
        f"KDA repeatability diagnostic {label}: "
        f"state_mismatches={state_indices.shape[0]}/{actual_state.numel()}, "
        f"state_max_abs={state_difference.max().item():.8f}"
    )
    for coordinates in state_indices[:32].cpu().tolist():
        slot, head, value, key = coordinates
        index = (slot, head, value, key)
        print(
            f"KDA repeatability state: index={index}, "
            f"value_tile={value // 64}, value_mod16={value % 16}, "
            f"key_tile={key // 64}, key_mod16={key % 16}, "
            f"actual={actual_state[index].item():.8f}, "
            f"baseline={expected_state[index].item():.8f}, "
            f"abs={state_difference[index].item():.8f}"
        )


def assert_prefill_benchmark_close(
    output,
    expected_output,
    state,
    expected_state,
    run_additional_diagnostics,
):
    try:
        torch.testing.assert_close(
            output, expected_output, rtol=3e-2, atol=3e-2
        )
        torch.testing.assert_close(
            state, expected_state, rtol=3e-3, atol=3e-3
        )
    except AssertionError:
        report_tensor_mismatch(
            "output vs reference",
            output,
            expected_output,
            3e-2,
            3e-2,
        )
        report_tensor_mismatch(
            "state vs reference",
            state,
            expected_state,
            3e-3,
            3e-3,
        )
        run_additional_diagnostics()
        raise


def diagnose_prefill_prefixes(
    q,
    k,
    v,
    g,
    beta,
    A_log,
    dt_bias,
    initial_state,
    state_indices,
    batch,
    tokens_per_sequence,
):
    prefix_lengths = []
    prefix = 16
    while prefix < tokens_per_sequence:
        prefix_lengths.append(prefix)
        prefix *= 2
    prefix_lengths.append(tokens_per_sequence)

    env_name = "DEEPKLOX_KDA_FORCE_FAST_PREFILL"
    previous_value = os.environ.get(env_name)
    try:
        os.environ[env_name] = "1"
        for prefix in prefix_lengths:
            token_indices = torch.cat([
                torch.arange(
                    batch_index * tokens_per_sequence,
                    batch_index * tokens_per_sequence + prefix,
                    device="xpu",
                )
                for batch_index in range(batch)
            ])
            prefix_q = q.index_select(0, token_indices)
            prefix_k = k.index_select(0, token_indices)
            prefix_v = v.index_select(0, token_indices)
            prefix_g = g.index_select(0, token_indices)
            prefix_beta = beta.index_select(0, token_indices)
            prefix_cu = torch.arange(
                0,
                batch * prefix + 1,
                prefix,
                device="xpu",
                dtype=torch.int32,
            )
            expected_output, expected_state = kda_reference(
                prefix_q,
                prefix_k,
                prefix_v,
                prefix_g,
                prefix_beta,
                prefix_cu,
                A_log,
                dt_bias,
                initial_state.clone(),
                -5.0,
            )
            actual_state = initial_state.clone()
            out_buffer = torch.empty_like(prefix_v)
            actual_output, _ = kda_prefill(
                prefix_q,
                prefix_k,
                prefix_v,
                prefix_g,
                prefix_beta,
                prefix_cu,
                A_log,
                dt_bias,
                lower_bound=-5.0,
                initial_state=actual_state,
                state_indices=state_indices,
                out=out_buffer,
            )
            assert actual_output.data_ptr() == out_buffer.data_ptr()
            state_difference = (actual_state - expected_state).abs()
            state_tolerance = 3e-3 + 3e-3 * expected_state.abs()
            state_mismatches = int(
                (state_difference > state_tolerance).sum().item()
            )
            per_head_max = state_difference.amax(dim=(0, 2, 3))
            top_count = min(5, per_head_max.numel())
            top_values, top_indices = torch.topk(per_head_max, top_count)
            top_heads = list(zip(
                top_indices.cpu().tolist(), top_values.cpu().tolist()
            ))
            output_max = (
                actual_output.float() - expected_output.float()
            ).abs().max().item()
            print(
                "KDA correctness forced-fast prefix diagnostic: "
                f"tokens={prefix}, state_mismatches={state_mismatches}/"
                f"{actual_state.numel()}, "
                f"state_max_abs={state_difference.max().item():.8f}, "
                f"output_max_abs={output_max:.8f}, "
                f"top_head_max_abs={top_heads}"
            )

            if prefix == 16:
                single_last_beta = torch.full_like(prefix_beta, -100.0)
                last_token_indices = torch.arange(
                    prefix - 1,
                    batch * prefix,
                    prefix,
                    device="xpu",
                )
                single_last_beta[last_token_indices] = prefix_beta[
                    last_token_indices
                ]
                diagnostic_variants = (
                    (
                        "decay-only",
                        initial_state.clone(),
                        torch.full_like(prefix_beta, -100.0),
                    ),
                    (
                        "zero-initial-state",
                        torch.zeros_like(initial_state),
                        prefix_beta,
                    ),
                    (
                        "bf16-rounded-initial-state",
                        initial_state.bfloat16().float(),
                        prefix_beta,
                    ),
                    (
                        "single-last-update-zero-initial-state",
                        torch.zeros_like(initial_state),
                        single_last_beta,
                    ),
                )
                for label, variant_initial_state, variant_beta in diagnostic_variants:
                    variant_expected_output, variant_expected_state = kda_reference(
                        prefix_q,
                        prefix_k,
                        prefix_v,
                        prefix_g,
                        variant_beta,
                        prefix_cu,
                        A_log,
                        dt_bias,
                        variant_initial_state.clone(),
                        -5.0,
                    )
                    variant_actual_state = variant_initial_state.clone()
                    variant_actual_output, _ = kda_prefill(
                        prefix_q,
                        prefix_k,
                        prefix_v,
                        prefix_g,
                        variant_beta,
                        prefix_cu,
                        A_log,
                        dt_bias,
                        lower_bound=-5.0,
                        initial_state=variant_actual_state,
                        state_indices=state_indices,
                    )
                    variant_state_difference = (
                        variant_actual_state - variant_expected_state
                    ).abs()
                    variant_state_tolerance = (
                        3e-3 + 3e-3 * variant_expected_state.abs()
                    )
                    variant_state_mismatches = int(
                        (variant_state_difference > variant_state_tolerance)
                        .sum()
                        .item()
                    )
                    variant_output_max = (
                        variant_actual_output.float()
                        - variant_expected_output.float()
                    ).abs().max().item()
                    print(
                        "KDA correctness component diagnostic: "
                        f"variant={label}, "
                        f"state_mismatches={variant_state_mismatches}/"
                        f"{variant_actual_state.numel()}, "
                        f"state_max_abs="
                        f"{variant_state_difference.max().item():.8f}, "
                        f"output_max_abs={variant_output_max:.8f}"
                    )
    finally:
        if previous_value is None:
            os.environ.pop(env_name, None)
        else:
            os.environ[env_name] = previous_value


def profile_kda_phases(label, fn, reset):
    if os.getenv("DEEPKLOX_KDA_PROFILE", "0") != "1":
        return

    xpu_activity = getattr(torch.profiler.ProfilerActivity, "XPU", None)
    if xpu_activity is None:
        print(f"KDA profile {label} | XPU profiler activity unavailable")
        return

    reset()
    torch.xpu.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, xpu_activity]
    ) as profiler:
        fn()
        torch.xpu.synchronize()

    trace_dir = Path(os.getenv("DEEPKLOX_KDA_PROFILE_DIR", "."))
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_path = trace_dir / f"kda_{label}_trace.json"
    profiler.export_chrome_trace(str(trace_path))

    phases = {
        "index": ("KdaIndexInt32ToInt64Kernel",),
        "tile_offsets": ("KdaPrefillTileOffsetsKernel",),
        "factor": ("KdaPrefillChunkFactor128Kernel",),
        "gram": ("KdaPrefillChunkGram128Kernel",),
        "xe3_fused": ("KdaXe3FusedPipelineKernel",),
        "xe3_prepare_wu": ("KdaXe3PrepareWuKernel",),
        "xe3_prepare": ("KdaXe3PrepareKernel",),
        "xe3_compute_wu": ("KdaXe3ComputeWuKernel",),
        "xe3_carry": ("KdaXe3CarryKernel",),
        "k2": (
            "KdaPrefillChunkK2Kernel",
            "KdaPrefillChunkK2ShortKernel",
            "KdaPrefillChunkK2GdnKernel",
        ),
        "decode_fused": ("KdaDecodeFused128Kernel",),
        "decode_prepare": ("KdaDecodePrepare128Kernel",),
        "decode_dpas": ("KdaDecodeDpas128Kernel",),
    }
    phase_us = {phase: 0.0 for phase in phases}
    all_kernel_us = 0.0
    with trace_path.open(encoding="utf-8") as trace_file:
        for event in json.load(trace_file).get("traceEvents", []):
            if event.get("cat") != "kernel" or event.get("dur") is None:
                continue
            duration_us = float(event["dur"])
            all_kernel_us += duration_us
            name = str(event.get("name", ""))
            for phase, kernel_names in phases.items():
                if any(kernel_name in name for kernel_name in kernel_names):
                    phase_us[phase] += duration_us
                    break

    matched_us = sum(phase_us.values())
    if all_kernel_us == 0.0:
        print(f"KDA profile {label} | no XPU kernel events | trace={trace_path}")
        return
    phase_us["other"] = max(0.0, all_kernel_us - matched_us)
    timings = " | ".join(
        f"{phase}={duration / 1000.0:.3f} ms "
        f"({100.0 * duration / all_kernel_us:.1f}%)"
        for phase, duration in phase_us.items()
        if duration > 0.0
    )
    print(
        f"KDA profile {label} | kernels={all_kernel_us / 1000.0:.3f} ms | "
        f"{timings} | trace={trace_path}"
    )


def kda_torch_ops(
    q, k, v, g, beta, A_log, dt_bias, initial_state, tokens_per_sequence
):
    batch = initial_state.shape[0]
    heads = q.shape[1]
    head_dim = q.shape[2]
    q_f = F.normalize(
        q.float().reshape(batch, tokens_per_sequence, heads, head_dim),
        dim=-1,
        eps=1e-6,
    )
    k_f = F.normalize(
        k.float().reshape(batch, tokens_per_sequence, heads, head_dim),
        dim=-1,
        eps=1e-6,
    )
    v_f = v.float().reshape(batch, tokens_per_sequence, heads, head_dim)
    gate_input = (
        g.float().reshape(batch, tokens_per_sequence, heads, head_dim)
        + dt_bias.view(1, 1, heads, head_dim)
    )
    decay = torch.exp(
        -5.0
        * torch.sigmoid(A_log.exp().view(1, 1, heads, 1) * gate_input)
    )
    beta_f = beta.float().reshape(batch, tokens_per_sequence, heads).sigmoid()
    state = initial_state
    output = torch.empty_like(q_f)
    scale = head_dim**-0.5
    for token in range(tokens_per_sequence):
        decayed = state * decay[:, token].unsqueeze(-2)
        prediction = torch.einsum("bhvk,bhk->bhv", decayed, k_f[:, token])
        residual = v_f[:, token] - prediction
        state = decayed + (
            beta_f[:, token, :, None, None]
            * residual[:, :, :, None]
            * k_f[:, token, :, None, :]
        )
        output[:, token] = scale * torch.einsum(
            "bhvk,bhk->bhv", state, q_f[:, token]
        )
    return output.reshape_as(q).to(q.dtype), state


def kda_perf_metrics(mode, tokens, sequences, heads, head_dim, latency_ms):
    latency_s = latency_ms * 1e-3
    flops_per_token = 6 if mode == "prefill" else 8
    flops = flops_per_token * tokens * heads * head_dim * head_dim
    tensor_bytes = tokens * heads * (5 * head_dim + 1) * 2
    parameter_bytes = heads * (head_dim + 1) * 4
    state_bytes = 2 * sequences * heads * head_dim * head_dim * 4
    return (
        tokens / latency_s / 1e6,
        flops / latency_s / 1e12,
        (tensor_bytes + parameter_bytes + state_bytes) / latency_s / 1e9,
    )


def kda_prefill_internal_traffic_bytes(tokens, sequences, heads, head_dim):
    chunk = 16
    value_stripes = head_dim // chunk
    tokens_per_sequence = tokens // sequences
    chunks = sequences * ((tokens_per_sequence + chunk - 1) // chunk)
    bf16_bytes = 2
    float_bytes = 4

    factor_workspace_writes = 4 * tokens * heads * head_dim * bf16_bytes
    gram_factor_reads = 3 * chunks * heads * chunk * head_dim * bf16_bytes
    gram_matrix_writes = 2 * chunks * heads * chunk * chunk * bf16_bytes
    k2_factor_reads = (
        3 * chunks * heads * value_stripes * chunk * head_dim * bf16_bytes
    )
    k2_matrix_reads = (
        2 * chunks * heads * value_stripes * chunk * chunk * bf16_bytes
    )
    resident_state = os.getenv(
        "DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", "1"
    ) == "0"
    if resident_state:
        k2_state_io = 2 * sequences * heads * head_dim * head_dim * float_bytes
    else:
        k2_state_io = 3 * chunks * heads * head_dim * head_dim * float_bytes
    return (
        factor_workspace_writes
        + gram_factor_reads
        + gram_matrix_writes
        + k2_factor_reads
        + k2_matrix_reads
        + k2_state_io
    )


@pytest.mark.parametrize(
    "seq_lens",
    scoped(
        [
            pytest.param([16], id="single-chunk"),
            pytest.param([16, 16], id="two-chunks"),
            pytest.param([3, 7, 13], id="short-varlen"),
            pytest.param([15, 16, 17], id="chunk16-boundaries"),
            pytest.param([19, 35, 67], id="odd-varlen"),
            pytest.param([24, 52, 96], id="mixed-small"),
            pytest.param([63, 64, 65], id="64-token-superchunk-boundaries"),
            pytest.param([64, 128, 256], id="power-of-two-varlen"),
            pytest.param([0, 19, 5], id="empty-and-irregular"),
        ],
        [pytest.param([0, 19, 5], id="empty-and-irregular")],
    ),
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_d128_varlen_boundaries(seq_lens, state_dtype, monkeypatch):
    # Small fp32 calls would otherwise take the exact path; force the
    # hierarchical kernel so both state dtypes exercise it.
    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    tokens = sum(seq_lens)
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, 2, 128)
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
        device="xpu",
        dtype=torch.int32,
    )
    initial_state = torch.randn(
        (len(seq_lens), 2, 128, 128),
        device="xpu",
        dtype=state_dtype,
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, -5.0,
    )

    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state,
    )

    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("tokens", "heads"),
    [
        pytest.param(19, 1, id="t19-h1"),
        pytest.param(41, 4, id="t41-h4"),
        pytest.param(64, 32, id="t64-h32"),
        pytest.param(101, 4, id="t101-h4"),
        pytest.param(256, 1, id="t256-h1"),
    ],
)
@pytest.mark.parametrize("cu_dtype", [torch.int32, torch.int64])
def test_kda_prefill_d128_fixed_matrix(tokens, heads, cu_dtype):
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, 128)
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=cu_dtype)
    initial_state = torch.randn(
        (1, heads, 128, 128), device="xpu", dtype=torch.float32
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, -5.0,
    )

    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state,
    )

    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=3e-3, atol=3e-3)


@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_xe3_fused_matches_staged(monkeypatch):
    seq_lens = [65, 129]
    tokens, heads, head_dim = sum(seq_lens), 4, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(
        tokens, heads, head_dim
    )
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
        device="xpu",
        dtype=torch.int32,
    )
    initial_state = torch.randn(
        (len(seq_lens), heads, head_dim, head_dim),
        device="xpu",
        dtype=torch.bfloat16,
    ) * 0.05

    monkeypatch.delenv(
        "DEEPKLOX_KDA_XE3_DISABLE_FUSED_PIPELINE", raising=False
    )
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_FORCE_FUSED_PIPELINE", "1")
    fused_output, fused_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    monkeypatch.setenv("DEEPKLOX_KDA_XE3_DISABLE_FUSED_PIPELINE", "1")
    staged_output, staged_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    torch.testing.assert_close(fused_output, staged_output, rtol=0, atol=0)
    torch.testing.assert_close(fused_state, staged_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    "seq_lens",
    [
        pytest.param([128, 256], id="two-sequence-full"),
        pytest.param([65, 129], id="two-sequence-tails"),
        pytest.param([64] * 8, id="eight-sequence-flat-grid"),
        pytest.param([0, 17, 3], id="empty-and-irregular"),
    ],
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_xe3_prepare_wu_matches_staged(
    monkeypatch, seq_lens, state_dtype
):
    tokens, heads, head_dim = sum(seq_lens), 4, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    cu_seqlens = torch.tensor(
        [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
        device="xpu", dtype=torch.int32,
    )
    initial_state = torch.randn(
        (len(seq_lens), heads, head_dim, head_dim),
        device="xpu", dtype=state_dtype,
    ) * 0.05
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_DISABLE_FUSED_PIPELINE", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_CHUNK_WORKGROUP_CAP", "2")
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_FUSE_PREPARE_WU", "0")
    staged_output, staged_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_FUSE_PREPARE_WU", "1")
    combined_output, combined_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )
    torch.testing.assert_close(combined_output, staged_output, rtol=0, atol=0)
    torch.testing.assert_close(combined_state, staged_state, rtol=0, atol=0)


def test_kda_prefill_xe3_chunk_strict_softplus(monkeypatch):
    _skip_if_flashkda_forced(128, None)
    tokens, heads, head_dim = 128, 4, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, None,
    )
    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_CHUNK_STRICT", "1")
    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state=initial_state.clone(),
    )
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("tokens", [32, 37], ids=["full-chunks", "tail-chunk"])
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_resident_k2_matches_global_state(monkeypatch, tokens):
    """Default scratch-free K2 and opt-in resident K2 preserve recurrence."""
    heads, head_dim = 4, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(
        tokens, heads, head_dim
    )
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")

    monkeypatch.delenv(
        "DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", raising=False
    )
    default_output, default_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", "1")
    global_output, global_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", "0")
    resident_output, resident_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, -5.0,
    )
    torch.testing.assert_close(
        resident_output, expected_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        resident_state, expected_state, rtol=3e-3, atol=3e-3
    )
    torch.testing.assert_close(
        default_output, expected_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        default_state, expected_state, rtol=3e-3, atol=3e-3
    )
    torch.testing.assert_close(default_output, global_output, rtol=0, atol=0)
    torch.testing.assert_close(default_state, global_state, rtol=0, atol=0)
    torch.testing.assert_close(
        resident_output, global_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        resident_state, global_state, rtol=3e-3, atol=3e-3
    )


@pytest.mark.parametrize("tokens", [32, 37, 48], ids=["pair", "tail", "odd-chunks"])
@pytest.mark.parametrize("lower_bound", [None, -5.0], ids=["softplus", "bounded"])
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_xe3_pair_c16_carry(monkeypatch, tokens, lower_bound):
    heads, head_dim = 4, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_PAIR_C16_CARRY", "0")
    baseline_output, baseline_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=lower_bound, initial_state=initial_state.clone(),
    )
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_PAIR_C16_CARRY", "1")
    paired_output, paired_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=lower_bound, initial_state=initial_state.clone(),
    )
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, lower_bound,
    )
    torch.testing.assert_close(paired_output, baseline_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(paired_state, baseline_state, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(paired_output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(paired_state, expected_state, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize(
    ("tokens", "heads"), [(17, 4), (32, 96)],
    ids=["odd-tail-h4", "full-chunks-h96"],
)
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_xe3_factor_gate_options(monkeypatch, tokens, heads):
    head_dim = 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias, initial_state, -5.0
    )

    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD", "0")
    baseline_output, baseline_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )
    monkeypatch.delenv("DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD", raising=False)
    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_FACTOR_FULL_CHUNK_SCAN", "1")
    specialized_output, specialized_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
    torch.testing.assert_close(final_state, baseline_state, rtol=0, atol=0)
    torch.testing.assert_close(specialized_output, output, rtol=0, atol=0)
    torch.testing.assert_close(specialized_state, final_state, rtol=0, atol=0)
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize("stripes", [1, 2, 4, 8])
@pytest.mark.parametrize("heads", [4, 96])
# FlashKDA would take this call and bypass the K2 stripe path under test.
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_xe3_k2_stripe_groups(monkeypatch, stripes, heads):
    tokens, head_dim = 17, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias, initial_state, -5.0
    )

    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE", "1")
    monkeypatch.delenv("DEEPKLOX_KDA_XE3_K2_STRIPES_PER_GROUP", raising=False)
    default_output, default_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )
    monkeypatch.setenv("DEEPKLOX_KDA_XE3_K2_STRIPES_PER_GROUP", str(stripes))
    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state.clone(),
    )

    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(output, default_output, rtol=0, atol=0)
    torch.testing.assert_close(final_state, default_state, rtol=0, atol=0)


@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_k2_ignores_out_of_range_state_slot(monkeypatch):
    """An invalid positive pool slot must not access state out of bounds."""
    tokens, heads, head_dim = 17, 1, 128
    total_tokens = 2 * tokens
    q, k, v, g, beta, A_log, dt_bias = make_inputs(
        total_tokens, heads, head_dim
    )
    cu_seqlens = torch.tensor(
        [0, tokens, total_tokens], device="xpu", dtype=torch.int32
    )
    state_pool = torch.randn(
        (1, heads, head_dim, head_dim), device="xpu", dtype=torch.float32
    ) * 0.05
    initial_state = state_pool.clone()
    state_indices = torch.tensor([0, 1], device="xpu", dtype=torch.int32)
    valid_cu = torch.tensor([0, tokens], device="xpu", dtype=torch.int32)
    expected_output, expected_state = kda_reference(
        q[:tokens], k[:tokens], v[:tokens], g[:tokens], beta[:tokens],
        valid_cu, A_log, dt_bias, initial_state, -5.0,
    )

    monkeypatch.setenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", "1")
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "1")
    output, returned_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=state_pool,
        state_indices=state_indices,
    )

    assert returned_state.data_ptr() == state_pool.data_ptr()
    torch.testing.assert_close(
        output[:tokens], expected_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        output[tokens:], torch.zeros_like(output[tokens:]), rtol=0, atol=0
    )
    torch.testing.assert_close(
        state_pool, expected_state, rtol=3e-3, atol=3e-3
    )


@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_h96_pipeline_matches_baseline(monkeypatch):
    """High-head case comparing optimized K2 variants."""
    torch.manual_seed(101)
    tokens, heads, head_dim = 41, 96, 128
    shape = (tokens, heads, head_dim)
    q = F.normalize(
        torch.randn(shape, device="xpu", dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    k = F.normalize(
        torch.randn(shape, device="xpu", dtype=torch.float32), dim=-1
    ).to(torch.bfloat16)
    v = torch.randn(shape, device="xpu", dtype=torch.bfloat16)
    g = torch.randn(shape, device="xpu", dtype=torch.bfloat16)
    beta = torch.randn((tokens, heads), device="xpu", dtype=torch.bfloat16)
    A_log = torch.rand((heads,), device="xpu", dtype=torch.float32)
    dt_bias = torch.rand(
        (heads, head_dim), device="xpu", dtype=torch.float32
    )
    initial_state = torch.zeros(
        (1, heads, head_dim, head_dim),
        device="xpu",
        dtype=torch.float32,
    )

    def run_reference(token_count):
        offsets = torch.tensor(
            [0, token_count], device="xpu", dtype=torch.int32
        )
        return kda_reference(
            q[:token_count], k[:token_count], v[:token_count],
            g[:token_count], beta[:token_count], offsets, A_log, dt_bias,
            initial_state.clone(), -5.0,
        )

    def run_kernel(token_count, disable_pipeline):
        if disable_pipeline:
            monkeypatch.setenv(
                "DEEPKLOX_KDA_DISABLE_UPDATE_FRAGMENT_PIPELINE", "1"
            )
        else:
            monkeypatch.delenv(
                "DEEPKLOX_KDA_DISABLE_UPDATE_FRAGMENT_PIPELINE",
                raising=False,
            )
        offsets = torch.tensor(
            [0, token_count], device="xpu", dtype=torch.int32
        )
        return kda_prefill(
            q[:token_count], k[:token_count], v[:token_count],
            g[:token_count], beta[:token_count], offsets, A_log, dt_bias,
            lower_bound=-5.0, initial_state=initial_state.clone(),
        )

    expected_prefix_output, _ = run_reference(16)
    baseline_prefix_output, baseline_prefix_state = run_kernel(16, True)
    pipeline_prefix_output, pipeline_prefix_state = run_kernel(16, False)
    expected_output, _ = run_reference(tokens)
    baseline_output, baseline_state = run_kernel(tokens, True)
    pipeline_output, pipeline_state = run_kernel(tokens, False)

    for name, tensor in (
        ("baseline prefix output", baseline_prefix_output),
        ("baseline prefix state", baseline_prefix_state),
        ("pipeline prefix output", pipeline_prefix_output),
        ("pipeline prefix state", pipeline_prefix_state),
        ("baseline output", baseline_output),
        ("baseline state", baseline_state),
        ("pipeline output", pipeline_output),
        ("pipeline state", pipeline_state),
    ):
        assert torch.isfinite(tensor).all(), f"{name} contains non-finite values"

    # Pipelining must preserve the established vector-state K2 results.
    torch.testing.assert_close(
        pipeline_prefix_output, baseline_prefix_output, rtol=0, atol=0
    )
    torch.testing.assert_close(
        pipeline_prefix_state, baseline_prefix_state, rtol=0, atol=0
    )
    torch.testing.assert_close(pipeline_output, baseline_output, rtol=0, atol=0)
    torch.testing.assert_close(pipeline_state, baseline_state, rtol=0, atol=0)
    torch.testing.assert_close(
        baseline_prefix_output, expected_prefix_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        baseline_output, expected_output, rtol=3e-2, atol=3e-2
    )


@pytest.mark.parametrize("gate_value", [-9.0, -3.5, 0.0, 3.5, 9.0])
def test_kda_prefill_gate_extremes(gate_value):
    tokens, heads = 41, 1
    q, k, v, g, beta, A_log, dt_bias = make_inputs(tokens, heads, 128)
    g.fill_(gate_value)
    A_log.zero_()
    dt_bias.zero_()
    cu_seqlens = torch.tensor([0, tokens], device="xpu", dtype=torch.int64)
    initial_state = torch.randn(
        (1, heads, 128, 128), device="xpu", dtype=torch.float32
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, -5.0,
    )

    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=initial_state,
    )

    # The default backend takes the exact fp32 path at this size; FlashKDA
    # runs bf16 DPAS operands, and a near-zero decay keeps their rounding.
    forced = os.environ.get("DEEPKLOX_KDA_PREFILL_BACKEND", "default") not in (
        "", "default")
    state_tol = 1e-2 if forced else 3e-3
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(
        final_state, expected_state, rtol=state_tol, atol=state_tol
    )


def test_kda_prefill_explicit_scale_without_qk_l2norm():
    _skip_if_flashkda_forced(64, -5.0, use_qk_l2norm=False)
    q, k, v, g, beta, A_log, dt_bias = make_inputs(5, 2, 64)
    cu_seqlens = torch.tensor([0, 2, 5], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (2, 2, 64, 64), device="xpu", dtype=torch.float32
    ) * 0.05
    scale = 0.1
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, -5.0, scale=scale, use_qk_l2norm=False,
    )

    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, scale=scale, initial_state=initial_state,
        use_qk_l2norm=False,
    )

    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("lower_bound", [None, -5.0], ids=["softplus", "lower-bound"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_resident_d128_matches_reference(
    monkeypatch, lower_bound, state_dtype,
):
    monkeypatch.setenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL", "0")
    lengths = [17, 23]
    q, k, v, g, beta, A_log, dt_bias = make_inputs(sum(lengths), 2, 128)
    cu_seqlens = torch.tensor([0, 17, 40], device="xpu", dtype=torch.int32)
    state_indices = torch.tensor([2, 0], device="xpu", dtype=torch.int32)
    state = torch.randn((3, 2, 128, 128), device="xpu", dtype=state_dtype)
    state_before = state.clone()
    dense_initial = state_before[state_indices].clone()
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        dense_initial, lower_bound,
    )

    output, returned_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=lower_bound, initial_state=state,
        state_indices=state_indices,
    )

    assert returned_state.data_ptr() == state.data_ptr()
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    state_tolerance = 2e-2 if state_dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(
        state[state_indices], expected_state,
        rtol=state_tolerance, atol=state_tolerance,
    )
    torch.testing.assert_close(state[1], state_before[1], rtol=0, atol=0)


@pytest.mark.parametrize("lower_bound", [None, -5.0])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_matches_pytorch(lower_bound, state_dtype):
    _skip_if_flashkda_forced(16, lower_bound)
    q, k, v, g, beta, A_log, dt_bias = make_inputs(5, 2, 16)
    cu_seqlens = torch.tensor([0, 2, 5], device="xpu", dtype=torch.int32)
    initial_state = torch.randn(
        (2, 2, 16, 16), device="xpu", dtype=state_dtype
    ) * 0.05
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        initial_state, lower_bound,
    )

    output, final_state = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=lower_bound, initial_state=initial_state,
    )

    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(final_state, expected_state, rtol=2e-2, atol=2e-2)
    assert final_state.data_ptr() != initial_state.data_ptr()


def test_kda_prefill_pool_updates_in_place():
    _skip_if_flashkda_forced(16, -5.0)
    q, k, v, g, beta, A_log, dt_bias = make_inputs(3, 1, 16)
    cu_seqlens = torch.tensor([0, 1, 3], device="xpu", dtype=torch.int32)
    state_indices = torch.tensor([2, 0], device="xpu", dtype=torch.int32)
    pool = torch.randn((3, 1, 16, 16), device="xpu", dtype=torch.float32) * 0.05
    untouched = pool[1].clone()
    dense_initial = pool[state_indices].clone()
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        dense_initial, -5.0,
    )

    output, returned_pool = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=pool, state_indices=state_indices,
    )

    assert returned_pool.data_ptr() == pool.data_ptr()
    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool[state_indices], expected_state, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(pool[1], untouched, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seqlens", [[1, 2], [64, 130, 7]])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("backend", ["unset", "default"])
def test_kda_prefill_strided_pool_matches_contiguous(monkeypatch, dtype,
                                                     seqlens, head_dim,
                                                     backend):
    if backend == "unset":
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    heads = 2
    q, k, v, g, beta, A_log, dt_bias = make_inputs(sum(seqlens), heads, head_dim)
    cu = [0]
    for n in seqlens:
        cu.append(cu[-1] + n)
    cu_seqlens = torch.tensor(cu, device="xpu", dtype=torch.int32)
    num_slots = len(seqlens) + 2
    state_indices = torch.arange(
        num_slots - 1, num_slots - 1 - len(seqlens), -1,
        device="xpu", dtype=torch.int32,
    )
    # Slot pitch padded beyond H*V*K, as in a hybrid conv/ssm state page.
    backing = torch.randn(
        (num_slots, heads + 1, head_dim, head_dim), device="xpu", dtype=dtype,
    ) * 0.05
    strided = backing[:, :heads]
    assert not strided.is_contiguous()
    contiguous = strided.contiguous()
    pad = backing[:, heads:].clone()

    expected_output, _ = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=contiguous,
        state_indices=state_indices,
    )
    output, returned = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=strided, state_indices=state_indices,
    )

    assert returned.data_ptr() == strided.data_ptr()
    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(strided, contiguous, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(backing[:, heads:], pad, rtol=0, atol=0)


def test_kda_prefill_negative_slot_is_zero_and_unchanged():
    _skip_if_flashkda_forced(16, -5.0)
    q, k, v, g, beta, A_log, dt_bias = make_inputs(3, 1, 16)
    cu_seqlens = torch.tensor([0, 1, 3], device="xpu", dtype=torch.int32)
    state_indices = torch.tensor([0, -1], device="xpu", dtype=torch.int32)
    pool = torch.randn((1, 1, 16, 16), device="xpu", dtype=torch.bfloat16)
    initial_pool = pool.clone()
    expected_output, expected_state = kda_reference(
        q[:1], k[:1], v[:1], g[:1], beta[:1],
        torch.tensor([0, 1], device="xpu", dtype=torch.int32),
        A_log, dt_bias, pool.clone(), -5.0,
    )

    output, returned_pool = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        lower_bound=-5.0, initial_state=pool, state_indices=state_indices,
    )

    assert returned_pool.data_ptr() == pool.data_ptr()
    torch.testing.assert_close(output[:1], expected_output, rtol=2e-2, atol=2e-2)
    assert torch.count_nonzero(output[1:]) == 0
    assert not torch.equal(pool, initial_pool)
    torch.testing.assert_close(pool, expected_state, rtol=2e-2, atol=2e-2)


def test_kda_decode_matches_one_token_reference_and_uses_out():
    q, k, v, g, beta, A_log, dt_bias = make_inputs(2, 2, 16)
    indices = torch.tensor([1, 0], device="xpu", dtype=torch.int32)
    state = torch.randn((3, 2, 16, 16), device="xpu", dtype=torch.float32) * 0.05
    expected_pool = state.clone()
    dense_initial = expected_pool[indices].clone()
    cu_seqlens = torch.tensor([0, 1, 2], device="xpu", dtype=torch.int32)
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        dense_initial, None,
    )
    expected_pool[indices] = expected_state
    out = torch.empty_like(q)

    output = kda_decode(
        q, k, v, g, beta, state, indices, A_log, dt_bias, out=out
    )

    assert output.data_ptr() == out.data_ptr()
    torch.testing.assert_close(output, expected_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state, expected_pool, rtol=2e-2, atol=2e-2)


# Shapes cover the lane<->key dispatch bands and their edges: B*H <= 32
# (2 rows/SG; 6, 32), 32 < B*H <= 64 (4 rows/SG in one wave, L1-streamed
# activations, a32 state I/O; 33, 48, 64 with H = 16 and H = 32) and B*H > 64
# (4 rows/SG, several waves; 65, 512). A shuffled subset of a larger pool
# checks slot addressing. The ci scope keeps one shape per band (2, 48, 65)
# plus the single-wave 4x8 band's upper edge (2, 32).
@pytest.mark.parametrize(
    "batch,heads",
    scoped(
        [(3, 2), (2, 16), (33, 1), (3, 16), (4, 16), (2, 32), (65, 1), (32, 16)],
        [(1, 2), (3, 16), (2, 32), (65, 1)],
    ),
)
@pytest.mark.parametrize(
    "lower_bound", scoped([None, -5.0], [-5.0]),
    ids=lambda lower_bound: "softplus" if lower_bound is None else "lower-bound",
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
# pool_pad > 0 makes a page-strided pool (stride(0) > H * D * D); 8 keeps the
# 16-byte aligned lane<->key kernel, 1 forces the fused fallback kernel.
@pytest.mark.parametrize("pool_pad", scoped([0, 8, 1], [8]))
def test_kda_decode_fused_d128_matches_reference(
    batch, heads, lower_bound, state_dtype, pool_pad,
):
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    slot_elems = heads * 128 * 128
    storage = torch.randn(
        (batch + 5, slot_elems + pool_pad), device="xpu", dtype=state_dtype
    )
    state = storage.as_strided(
        (batch + 5, heads, 128, 128),
        (slot_elems + pool_pad, 128 * 128, 128, 1),
    )
    padding = storage[:, slot_elems:].clone()
    state_indices = torch.randperm(batch + 5, device="xpu")[:batch].to(
        torch.int32
    )
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], lower_bound,
    )
    expected_pool[state_indices] = expected_state

    output = kda_decode(
        q, k, v, g, beta, state, state_indices, A_log, dt_bias,
        lower_bound=lower_bound,
    )

    state_tolerance = 2e-2 if state_dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(
        state, expected_pool, rtol=state_tolerance, atol=state_tolerance
    )
    torch.testing.assert_close(
        storage[:, slot_elems:], padding, rtol=0, atol=0
    )


# Dense q against a 2^125 state with a small scale: q / |q| . S alone would
# overflow, scale * q / |q| . S is finite. lower_bound 0 keeps the state
# undecayed and v = S k zeroes the residual, so the state is unchanged and the
# output is scale * sqrt(128) * 2^125 (0 for scale 0).
@pytest.mark.parametrize("scale", [2.0**-64, 0.0], ids=["small", "zero"])
@pytest.mark.parametrize("batch,heads", [(3, 2), (32, 16)])
@pytest.mark.parametrize("pool_pad", [0, 1], ids=["lane-k", "fused"])
def test_kda_decode_d128_l2norm_dense_large_state(batch, heads, pool_pad,
                                                  scale):
    _, _, _, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    q = torch.ones((batch, heads, 128), device="xpu", dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[..., 0] = 1.0
    v = torch.full_like(q, 2.0**125)
    slot_elems = heads * 128 * 128
    storage = torch.full((batch + 2, slot_elems + pool_pad), 2.0**125,
                         device="xpu")
    state = storage.as_strided(
        (batch + 2, heads, 128, 128),
        (slot_elems + pool_pad, 128 * 128, 128, 1),
    )
    state_indices = torch.tensor(
        [batch + 1, *range(batch - 1)], device="xpu", dtype=torch.int32
    )
    expected_pool = state.clone()

    output = kda_decode(
        q, k, v, g, beta, state, state_indices, A_log, dt_bias,
        lower_bound=0.0, scale=scale,
    )

    expected = scale * 128**0.5 * 2.0**125
    torch.testing.assert_close(output.float(),
                               torch.full_like(output, expected).float(),
                               rtol=1e-2, atol=0)
    torch.testing.assert_close(state, expected_pool, rtol=0, atol=0)


# Huge scale on lane-k decode (pool_pad 0) and the fused fallback (pool_pad 1),
# with tiny q (|q|^2 below the 1e-12 clamp, where scale * inv_norm alone
# overflows) and with large q (where q * scale alone overflows);
# (q * inv_norm) * scale is finite for both. lower_bound 0 and v = S k keep the
# state unchanged, and the output is scale * (q / |q|)[0] * 2^-120.
@pytest.mark.parametrize("q0, scale, expected", [
    (2.0**-20, 2.0**120, 2.0**-20 / 1e-6),
    (4.0, 2.0**126, 64.0),
], ids=["tiny-q", "large-q"])
@pytest.mark.parametrize("pool_pad", [0, 1], ids=["lane-k", "fused"])
@pytest.mark.parametrize("batch,heads", [(3, 2), (3, 16), (32, 16)])
def test_kda_decode_d128_large_scale(batch, heads, pool_pad, q0, scale,
                                     expected):
    _, _, _, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    q = torch.zeros((batch, heads, 128), device="xpu", dtype=torch.bfloat16)
    q[..., 0] = q0
    k = torch.zeros_like(q)
    k[..., 0] = 1.0
    v = torch.full_like(q, 2.0**-120)
    slot_elems = heads * 128 * 128
    storage = torch.full((batch + 2, slot_elems + pool_pad), 2.0**-120,
                         device="xpu")
    state = storage.as_strided(
        (batch + 2, heads, 128, 128),
        (slot_elems + pool_pad, 128 * 128, 128, 1),
    )
    state_indices = torch.tensor(
        [batch + 1, *range(batch - 1)], device="xpu", dtype=torch.int32
    )
    expected_pool = state.clone()

    output = kda_decode(
        q, k, v, g, beta, state, state_indices, A_log, dt_bias,
        lower_bound=0.0, scale=scale,
    )

    torch.testing.assert_close(output.float(),
                               torch.full_like(output, expected).float(),
                               rtol=1e-2, atol=0)
    torch.testing.assert_close(state, expected_pool, rtol=0, atol=0)


# H = 1 permuted pool: slots are contiguous but the singleton head stride is 1.
def test_kda_decode_d128_single_head_any_head_stride():
    batch = 3
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, 1, 128)
    state = torch.randn((5, 128, 128, 1), device="xpu").permute(0, 3, 1, 2)
    state_indices = torch.tensor([4, 0, 2], device="xpu", dtype=torch.int32)
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], -5.0,
    )
    expected_pool[state_indices] = expected_state

    output = kda_decode(q, k, v, g, beta, state, state_indices, A_log,
                        dt_bias, lower_bound=-5.0)

    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, expected_pool, rtol=3e-3, atol=3e-3)


def test_kda_decode_d128_single_head_permuted_views():
    # [B, 128, 1] permuted to [B, 1, 128] has head stride 1; with H == 1 it
    # is still dense and must not change the result.
    batch = 3
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, 1, 128)

    def permuted(t):
        view = torch.empty((batch, 128, 1), device="xpu",
                           dtype=t.dtype).permute(0, 2, 1)
        view.copy_(t)
        return view

    qp, kp, vp, gp = (permuted(t) for t in (q, k, v, g))
    out = permuted(torch.zeros_like(q))
    state = torch.randn((5, 1, 128, 128), device="xpu")
    state_indices = torch.tensor([4, 0, 2], device="xpu", dtype=torch.int32)
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected_output, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], -5.0,
    )
    expected_pool[state_indices] = expected_state

    output = kda_decode(qp, kp, vp, gp, beta, state, state_indices, A_log,
                        dt_bias, lower_bound=-5.0, out=out)

    assert output.data_ptr() == out.data_ptr()
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, expected_pool, rtol=3e-3, atol=3e-3)


LANE_K_KERNEL = "KdaDecodeLaneK128Kernel"
FUSED_KERNEL = "KdaDecodeFused128Kernel"


def run_with_kernel_names(fn, *args, **kwargs):
    """Call fn under the XPU profiler; return (result, set of kernel names)."""
    xpu_activity = getattr(torch.profiler.ProfilerActivity, "XPU", None)
    if xpu_activity is None:
        pytest.skip("XPU profiler activity unavailable")
    torch.xpu.synchronize()
    with torch.profiler.profile(activities=[xpu_activity]) as profiler:
        result = fn(*args, **kwargs)
        torch.xpu.synchronize()
    names = {
        event.name for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.XPU
    }
    return result, names


def assert_decode_kernel(kernel_names, expected):
    """Exactly the expected decode kernel (LANE_K_KERNEL or FUSED_KERNEL) ran."""
    ran = {
        kernel for kernel in (LANE_K_KERNEL, FUSED_KERNEL)
        if any(kernel in name for name in kernel_names)
    }
    assert ran == {expected}, f"decode kernels {ran}, expected {expected}"


# Views into fused projection buffers (strided tokens), bf16 beta, strided
# out: the D = 128 fast path must not need .contiguous() copies. Misaligned
# views (offset by one element) take the copy fallback, which writes the
# strided out back through a temporary; the profiler confirms which kernel
# ran. Shapes span the three dispatch bands (6; 48, 64; 65, 512); the ci
# scope keeps one shape per band.
@pytest.mark.parametrize(
    "batch,heads",
    scoped(
        [(3, 2), (3, 16), (4, 16), (65, 1), (32, 16)], [(3, 2), (3, 16), (65, 1)]
    ),
)
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("misaligned", [False, True])
def test_kda_decode_d128_strided_inputs(batch, heads, beta_dtype, misaligned):
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    width = heads * 128
    base = int(misaligned)
    qkvg = torch.zeros((batch, 4 * width + 8), device="xpu", dtype=q.dtype)
    views = []
    for i, t in enumerate((q, k, v, g)):
        lo = base + i * width
        view = qkvg[:, lo:lo + width].view(batch, heads, 128)
        view.copy_(t)
        views.append(view)
    beta_buf = torch.zeros((batch, heads + 3), device="xpu", dtype=beta_dtype)
    beta_view = beta_buf[:, :heads]
    beta_view.copy_(beta)
    out_buf = torch.full(
        (batch, width + 64), 7.0, device="xpu", dtype=torch.bfloat16
    )
    out_view = out_buf[:, :width].view(batch, heads, 128)
    state = torch.randn(
        (batch + 2, heads, 128, 128), device="xpu", dtype=torch.float32
    )
    state_indices = torch.randperm(batch + 2, device="xpu")[:batch].to(
        torch.int32
    )
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected, expected_state = kda_reference(
        q, k, v, g, beta_view.float(), cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], -5.0,
    )
    expected_pool[state_indices] = expected_state

    result, kernels = run_with_kernel_names(
        kda_decode, *views, beta_view, state, state_indices, A_log, dt_bias,
        lower_bound=-5.0, out=out_view,
    )

    assert_decode_kernel(kernels, FUSED_KERNEL if misaligned else LANE_K_KERNEL)
    assert result.data_ptr() == out_view.data_ptr()
    torch.testing.assert_close(
        out_view, expected.view_as(out_view).to(out_view.dtype),
        rtol=3e-2, atol=3e-2,
    )
    torch.testing.assert_close(state, expected_pool, rtol=3e-3, atol=3e-3)
    assert torch.all(out_buf[:, width:] == 7.0)


# The decode grid and kernel are chosen from the shapes on the host, so a
# captured graph must replay them on replay-time data: between replays the
# activations, the state pool and the device-side slot ids are rewritten in
# place, and the replayed output and pool must match the reference on the new
# data and an eager run bit for bit. Shapes cover the three lane<->key bands
# (2x8; 4x8 L1-streaming; 4x8 multi-wave) and pool_pad = 1 the copy fallback.
@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize(
    "batch,heads,pool_pad",
    [(1, 2, 0), (3, 16, 8), (65, 1, 0), (3, 2, 1)],
    ids=["2x8", "4x8-l1", "4x8-multiwave", "copy-fallback"],
)
def test_kda_decode_d128_graph_replay(batch, heads, pool_pad):
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    slots, slot_elems = batch + 5, heads * 128 * 128
    storage = torch.randn((slots, slot_elems + pool_pad), device="xpu")
    state = storage.as_strided(
        (slots, heads, 128, 128), (slot_elems + pool_pad, 128 * 128, 128, 1)
    )
    state_indices = torch.randperm(slots, device="xpu")[:batch].to(torch.int32)
    out = torch.empty_like(q)
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)

    def run():
        kda_decode(
            q, k, v, g, beta, state, state_indices, A_log, dt_bias,
            lower_bound=-5.0, out=out,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run()

    for _ in range(3):
        for t in (q, k, v, g, beta):
            t.copy_(torch.randn_like(t))
        state_indices.copy_(
            torch.randperm(slots, device="xpu")[:batch].to(torch.int32)
        )
        initial = torch.randn_like(storage)
        storage.copy_(initial)
        expected_pool = state.clone()
        expected_out, expected_state = kda_reference(
            q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
            expected_pool[state_indices], -5.0,
        )
        expected_pool[state_indices] = expected_state

        out.fill_(7.0)
        graph.replay()
        torch.xpu.synchronize()
        replayed_out, replayed_state = out.clone(), state.clone()
        replayed_padding = storage[:, slot_elems:].clone()

        storage.copy_(initial)
        out.fill_(7.0)
        run()
        torch.xpu.synchronize()

        torch.testing.assert_close(
            replayed_out, expected_out, rtol=3e-2, atol=3e-2
        )
        torch.testing.assert_close(
            replayed_state, expected_pool, rtol=3e-3, atol=3e-3
        )
        torch.testing.assert_close(
            replayed_padding, initial[:, slot_elems:], rtol=0, atol=0
        )
        assert torch.equal(replayed_out, out), "replay differs from eager output"
        assert torch.equal(replayed_state, state), "replay differs from eager state"


# The lane<->key kernel forms b * stride(0) in int32. A token view whose last
# element sits exactly at INT32_MAX still takes it; one whose b * stride(0)
# wraps (b = 2, stride 2**30) must take the copy fallback. The profiler
# confirms the kernel, since both paths give the right result.
@pytest.mark.parametrize("fits", [True, False], ids=["int32-max", "overflow"])
def test_kda_decode_d128_token_stride_int32_bound(fits):
    batch, heads = 3, 2
    row = heads * 128
    if fits:
        stride0 = (2**31 - 1 - row) // (batch - 1) // 8 * 8
    else:
        stride0 = 2**30
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
    try:
        storage = torch.empty(
            (batch - 1) * stride0 + row, device="xpu", dtype=torch.bfloat16
        )
    except RuntimeError as err:  # 4 GiB
        pytest.skip(f"cannot allocate the strided q storage: {err}")
    q_view = storage.as_strided((batch, heads, 128), (stride0, 128, 1))
    q_view.copy_(q)
    state = torch.randn(
        (batch + 2, heads, 128, 128), device="xpu", dtype=torch.float32
    )
    state_indices = torch.randperm(batch + 2, device="xpu")[:batch].to(
        torch.int32
    )
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected, expected_state = kda_reference(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], -5.0,
    )
    expected_pool[state_indices] = expected_state

    output, kernels = run_with_kernel_names(
        kda_decode, q_view, k, v, g, beta, state, state_indices, A_log, dt_bias,
        lower_bound=-5.0,
    )

    assert_decode_kernel(kernels, LANE_K_KERNEL if fits else FUSED_KERNEL)
    torch.testing.assert_close(output, expected, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, expected_pool, rtol=3e-3, atol=3e-3)
    del storage, q_view


# H * D >= 2**31 overflows the int32 head offset in both decode kernels; the
# op must reject it at entry. Zero-stride views keep the test allocation-free.
def test_kda_decode_d128_head_width_int32_bound():
    heads = 2**24 + 1
    act = torch.empty(128, device="xpu", dtype=torch.bfloat16)
    q = act.as_strided((1, heads, 128), (0, 0, 1))
    beta = torch.empty(1, device="xpu").as_strided((1, heads), (0, 0))
    vec = torch.empty(128, device="xpu")
    A_log = vec.as_strided((heads,), (0,))
    dt_bias = vec.as_strided((heads, 128), (0, 1))
    state = vec.as_strided((1, heads, 128, 128), (0, 0, 0, 1))
    state_indices = torch.zeros(1, device="xpu", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="H \\* D must fit in int32"):
        kda_decode(q, q, q, q, beta, state, state_indices, A_log, dt_bias)


# A single head's beta transposed from [1, B] has strides (1, B); the unused
# head stride must not matter.
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
def test_kda_decode_d128_single_head_transposed_beta(beta_dtype):
    batch = 5
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, 1, 128)
    beta_buf = torch.empty((1, batch), device="xpu", dtype=beta_dtype)
    beta_buf.copy_(beta.t())
    beta_t = beta_buf.t()
    assert beta_t.stride() == (1, batch)
    state = torch.randn((batch + 2, 1, 128, 128), device="xpu")
    state_indices = torch.randperm(batch + 2, device="xpu")[:batch].to(
        torch.int32
    )
    expected_pool = state.clone()
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    expected, expected_state = kda_reference(
        q, k, v, g, beta_t.float(), cu_seqlens, A_log, dt_bias,
        expected_pool[state_indices], -5.0,
    )
    expected_pool[state_indices] = expected_state

    output = kda_decode(q, k, v, g, beta_t, state, state_indices, A_log,
                        dt_bias, lower_bound=-5.0)

    torch.testing.assert_close(output, expected.view_as(output).to(output.dtype),
                               rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, expected_pool, rtol=3e-3, atol=3e-3)


def test_kda_decode_negative_slot_is_zero_and_unchanged():
    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 1, 16)
    indices = torch.tensor([-1], device="xpu", dtype=torch.int32)
    state = torch.randn((1, 1, 16, 16), device="xpu", dtype=torch.bfloat16)
    initial_state = state.clone()
    output = kda_decode(
        q, k, v, g, beta, state, indices, A_log, dt_bias,
        lower_bound=-5.0,
    )
    assert torch.count_nonzero(output) == 0
    torch.testing.assert_close(state, initial_state, rtol=0, atol=0)


def test_kda_decode_out_of_range_slot_is_zero():
    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 1, 16)
    state = torch.randn((1, 1, 16, 16), device="xpu", dtype=torch.bfloat16)
    initial_state = state.clone()
    output = kda_decode(
        q, k, v, g, beta, state,
        torch.tensor([1], device="xpu", dtype=torch.int32),
        A_log, dt_bias,
    )
    assert torch.count_nonzero(output) == 0
    torch.testing.assert_close(state, initial_state, rtol=0, atol=0)


@pytest.mark.parametrize("layout", ["expand", "aliased_strides"])
def test_kda_decode_rejects_overlapping_out(layout):
    # A self-overlapping out must fail before the state is updated.
    q, k, v, g, beta, A_log, dt_bias = make_inputs(4, 2, 128)
    state = torch.randn((4, 2, 128, 128), device="xpu") * 0.05
    initial_state = state.clone()
    indices = torch.arange(4, device="xpu", dtype=torch.int32)
    if layout == "expand":
        out = torch.empty((1, 2, 128), device="xpu",
                          dtype=q.dtype).expand(4, 2, 128)
    else:
        # out[0, 1] and out[1, 0] alias; has_internal_overlap says TooHard.
        out = torch.empty(5 * 128, device="xpu", dtype=q.dtype).as_strided(
            (4, 2, 128), (128, 128, 1))
    with pytest.raises(RuntimeError):
        kda_decode(q, k, v, g, beta, state, indices, A_log, dt_bias,
                   lower_bound=-5.0, out=out)
    torch.testing.assert_close(state, initial_state, rtol=0, atol=0)


def test_kda_int64_slot_out_of_int32_is_skipped():
    # 2**32 + 1 must not wrap onto slot 1.
    q, k, v, g, beta, A_log, dt_bias = make_inputs(1, 2, 128)
    state = torch.randn((2, 2, 128, 128), device="xpu") * 0.05
    initial_state = state.clone()
    big = torch.tensor([2**32 + 1], device="xpu", dtype=torch.int64)
    output = kda_decode(q, k, v, g, beta, state, big, A_log, dt_bias,
                        lower_bound=-5.0)
    assert torch.count_nonzero(output) == 0
    output = kda_mtp(q, k, v, g, beta, state, big.view(1, 1), A_log, dt_bias,
                     lower_bound=-5.0)
    assert torch.count_nonzero(output) == 0
    torch.testing.assert_close(state, initial_state, rtol=0, atol=0)


def test_kda_mtp_rejects_int32_grid_overflow():
    # head_dim 1 and stride-0 tokens make N * H = 2**31 cheap to build.
    seqs, heads = 2**15, 2**16
    tokens = torch.zeros((1, heads, 1), device="xpu",
                         dtype=torch.bfloat16).expand(seqs, heads, 1)
    beta = torch.zeros((1, heads), device="xpu",
                       dtype=torch.bfloat16).expand(seqs, heads)
    state = torch.zeros((1, heads, 1, 1), device="xpu")
    indices = torch.zeros((seqs, 1), device="xpu", dtype=torch.int32)
    A_log = torch.zeros(heads, device="xpu")
    with pytest.raises(RuntimeError, match="N \\* H must fit in int32"):
        kda_mtp(tokens, tokens, tokens, tokens, beta, state, indices, A_log,
                torch.zeros(heads, device="xpu"), lower_bound=-5.0,
                out=tokens)


# SYCL caps a launch at INT_MAX work-items: 256 per pair on the generic
# kernel, 512 on the 4-row fast layouts.
@pytest.mark.parametrize("seqs,heads,dim", [(2**8, 2**15, 1),
                                            (2**9, 2**13, 128)],
                         ids=["generic", "fast"])
def test_kda_mtp_rejects_work_item_overflow(seqs, heads, dim):
    tokens = torch.zeros((1, heads, dim), device="xpu",
                         dtype=torch.bfloat16).expand(seqs, heads, dim)
    beta = torch.zeros((1, heads), device="xpu",
                       dtype=torch.bfloat16).expand(seqs, heads)
    state = torch.zeros((1, heads, dim, dim), device="xpu",
                        dtype=torch.bfloat16)
    indices = torch.zeros((seqs, 1), device="xpu", dtype=torch.int32)
    A_log = torch.zeros(heads, device="xpu")
    with pytest.raises(RuntimeError, match="work-items must fit in int32"):
        kda_mtp(tokens, tokens, tokens, tokens, beta, state, indices, A_log,
                torch.zeros(heads * dim, device="xpu"), lower_bound=-5.0,
                out=tokens)


def kda_mtp_reference(
    q,
    k,
    v,
    g,
    beta,
    state,
    state_indices,
    cu_seqlens,
    num_accepted,
    A_log,
    dt_bias,
    lower_bound,
    scale=None,
    use_qk_l2norm=True,
    null_block_id=None,
):
    """vLLM fused_recurrent_kda spec-decoding semantics on packed inputs.

    The math is delegated to kda_reference one token at a time; this wrapper
    only handles state-slot reads/writes. The state stays fp32 across the
    draft window and is cast to the pool dtype only when stored.
    Returns (output, expected_pool).
    """
    pool = state.shape[0]
    indices = state_indices.reshape(state_indices.shape[0], -1).cpu().tolist()
    cols = len(indices[0])
    offsets = cu_seqlens.cpu().tolist()
    seqs = len(offsets) - 1
    accepted = ([1] * seqs if num_accepted is None
                else num_accepted.cpu().tolist())
    one_token = torch.tensor([0, 1], device=q.device, dtype=torch.int32)
    heads, head_dim = q.shape[-2], q.shape[-1]
    A_log = A_log.float().reshape(heads)
    dt_bias = dt_bias.float().reshape(heads, head_dim)

    def valid(slot):
        return 0 <= slot < pool and slot != null_block_id

    output = torch.zeros(v.shape, device=v.device, dtype=torch.bfloat16)
    expected = state.clone()
    for n in range(seqs):
        bos, eos = offsets[n], offsets[n + 1]
        if not 1 <= accepted[n] <= cols or not valid(indices[n][accepted[n] - 1]):
            continue
        s = state[indices[n][accepted[n] - 1]].float().unsqueeze(0)
        for t in range(bos, eos):
            token = slice(t, t + 1)
            out_t, s = kda_reference(
                q[token], k[token], v[token], g[token], beta[token], one_token,
                A_log, dt_bias, s, lower_bound, scale, use_qk_l2norm,
            )
            output[t] = out_t[0].to(output.dtype)
            step = t - bos
            if step < cols and valid(indices[n][step]):
                expected[indices[n][step]] = s[0].to(state.dtype)
    return output, expected


def make_mtp_case(seq_lens, heads, head_dim, num_spec, state_dtype,
                  beta_dtype=torch.bfloat16, seed=11):
    """Packed MTP verify inputs; slot 0 is the null block (vLLM NULL_BLOCK_ID)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    cols = num_spec + 1
    seqs = len(seq_lens)
    total = sum(seq_lens)
    shape = (total, heads, head_dim)
    q, k, v, g = (torch.randn(shape, device="xpu", dtype=torch.bfloat16)
                  for _ in range(4))
    beta = torch.randn((total, heads), device="xpu").to(beta_dtype)
    A_log = torch.randn((heads,), device="xpu") * 0.1
    dt_bias = torch.randn((heads, head_dim), device="xpu") * 0.1
    pool = 1 + seqs * cols
    state = (torch.randn((pool, heads, head_dim, head_dim), device="xpu")
             * 0.1).to(state_dtype)
    slots = (torch.randperm(pool - 1, generator=gen) + 1)[:seqs * cols]
    indices = slots.reshape(seqs, cols).clone()
    accepted = torch.ones(seqs, dtype=torch.int32)
    for n, length in enumerate(seq_lens):
        indices[n, max(length, 1):] = 0
        if length > 0:
            accepted[n] = int(torch.randint(1, length + 1, (1,), generator=gen))
    cu_seqlens = torch.tensor([0] + [sum(seq_lens[:i + 1]) for i in range(seqs)],
                              device="xpu", dtype=torch.int32)
    return dict(
        q=q, k=k, v=v, g=g, beta=beta, A_log=A_log, dt_bias=dt_bias,
        state=state, state_indices=indices.to(device="xpu", dtype=torch.int32),
        cu_seqlens=cu_seqlens, num_accepted=accepted.to("xpu"),
    )


def run_mtp_and_reference(case, lower_bound, null_block_id=0, out=None,
                          scale=None, use_qk_l2norm=True, **overrides):
    inputs = dict(case, **overrides)
    initial = inputs["state"].clone()
    expected_out, expected_pool = kda_mtp_reference(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"],
        initial, inputs["state_indices"], inputs["cu_seqlens"],
        inputs["num_accepted"], inputs["A_log"], inputs["dt_bias"],
        lower_bound, scale=scale, use_qk_l2norm=use_qk_l2norm,
        null_block_id=null_block_id,
    )
    output = kda_mtp(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"],
        inputs["state"], inputs["state_indices"], inputs["A_log"],
        inputs["dt_bias"], cu_seqlens=inputs["cu_seqlens"],
        num_accepted_tokens=inputs["num_accepted"], lower_bound=lower_bound,
        null_block_id=null_block_id, out=out, scale=scale,
        use_qk_l2norm=use_qk_l2norm,
    )
    return output, expected_out, expected_pool


def assert_mtp_close(output, expected_out, state, expected_pool):
    torch.testing.assert_close(output, expected_out, rtol=2e-2, atol=2e-2)
    tol = 3e-3 if state.dtype == torch.float32 else 2e-2
    torch.testing.assert_close(state, expected_pool, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    "head_dim", scoped([16, 128], [128]),
    ids=lambda head_dim: "d16-generic" if head_dim == 16 else "d128",
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "beta_dtype", scoped([torch.bfloat16, torch.float32], [torch.bfloat16])
)
@pytest.mark.parametrize(
    "lower_bound", scoped([None, -5.0], [-5.0]),
    ids=lambda lower_bound: "softplus" if lower_bound is None else "bounded",
)
def test_kda_mtp_varlen_matches_reference(
    head_dim, state_dtype, beta_dtype, lower_bound
):
    case = make_mtp_case([4, 1, 3, 0, 2, 4], 4, head_dim, 3, state_dtype, beta_dtype)
    output, expected_out, expected_pool = run_mtp_and_reference(case, lower_bound)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# <= 2 tokens per sequence on average selects the transposed reduction; 4x8
# and 4x4 also take it at <= 4 when seqs * heads <= 512, so every such case
# here does. test_kda_mtp_4row_many_pairs covers their per-row reduction.
# Both gates run on every layout.
@pytest.mark.parametrize("seq_lens",
                         [[4, 2, 4, 1, 3], [1] * 5, [2] * 5, [4, 1, 1, 1, 1]],
                         ids=["mixed", "one", "two", "ragged"])
@pytest.mark.parametrize("path",
                         ["fast-4x8", "fast-2x16", "fast-4x4", "generic"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("lower_bound", [None, -5.0],
                         ids=["softplus", "bounded"])
def test_kda_mtp_d128_paths(monkeypatch, path, state_dtype, seq_lens,
                            lower_bound):
    if path == "generic":
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_FORCE_GENERIC", "1")
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", path.removeprefix("fast-"))
    case = make_mtp_case(seq_lens, 8, 128, 3, state_dtype, seed=23)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, lower_bound)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# Sequences longer than one 8-token chunk run the continuation chunks, which
# restage phase A after a work-group barrier.
@pytest.mark.parametrize("layout", ["4x8", "2x16", "4x4"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_mtp_d128_multi_chunk(monkeypatch, layout, state_dtype):
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", layout)
    case = make_mtp_case([9, 17, 3, 16], 4, 128, 16, state_dtype, seed=29)
    output, expected_out, expected_pool = run_mtp_and_reference(case, -5.0)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# The dispatch bounds the average length only: a 9-token sequence among
# 1-token ones takes the transposed path with a continuation chunk (avg 3:
# 4x8 / 4x4 few pairs only; avg 2: every layout).
@pytest.mark.parametrize("seq_lens", [[9, 1, 1, 1], [9] + [1] * 7],
                         ids=["avg3", "avg2"])
@pytest.mark.parametrize("layout", ["4x8", "2x16", "4x4"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_mtp_d128_ragged_long_transposed(monkeypatch, layout, state_dtype,
                                             seq_lens):
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", layout)
    case = make_mtp_case(seq_lens, 16, 128, 16, state_dtype, seed=41)
    output, expected_out, expected_pool = run_mtp_and_reference(case, -5.0)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# More than 512 (seq, head) pairs at > 4 tokens per sequence keeps 4x8 / 4x4
# on the per-row reduction, including continuation chunks.
@pytest.mark.parametrize("layout", ["4x8", "4x4"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
@pytest.mark.parametrize("lower_bound", [None, -5.0],
                         ids=["softplus", "bounded"])
def test_kda_mtp_4row_many_pairs(monkeypatch, layout, state_dtype,
                                 lower_bound):
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", layout)
    seq_lens = [4, 9, 3, 17, 5, 8, 4, 12, 2, 6, 1] * 3
    case = make_mtp_case(seq_lens, 16, 128, 16, state_dtype, seed=31)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, lower_bound)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


@pytest.mark.parametrize("layout", ["4x8", "2x16", "4x4"])
@pytest.mark.parametrize("seq_lens", [[4, 2, 4, 1, 3], [4] * 40],
                         ids=["few-pairs", "many-pairs"])
def test_kda_mtp_d128_no_l2norm_scale(monkeypatch, layout, seq_lens):
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", layout)
    case = make_mtp_case(seq_lens, 16, 128, 3, torch.bfloat16, seed=37)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, -5.0, scale=0.37, use_qk_l2norm=False)
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# exp(A_log) close to the fp32 maximum, with a zero or a tiny gate input on
# the even channels. Zero must give exp(lower_bound / 2), not NaN; 2^-126
# puts exp(A_log) * x near 2, where the bounded gate is far from saturated.
# The other channels saturate. A_log 88 is the last base-2 value, 88.5 takes
# the base-e gate. A unit-scale state and lower_bound = -1 keep the decay
# error above the tolerance.
@pytest.mark.parametrize("path",
                         ["fast-4x8", "fast-2x16", "fast-4x4", "generic"])
@pytest.mark.parametrize("lower_bound", [None, -1.0],
                         ids=["softplus", "bounded"])
@pytest.mark.parametrize("gate_x", [0.0, 2.0**-126], ids=["zero", "tiny"])
@pytest.mark.parametrize("a_log", [88.0, 88.5])
def test_kda_mtp_d128_huge_a_log(monkeypatch, path, lower_bound, gate_x, a_log):
    if path == "generic":
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_FORCE_GENERIC", "1")
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", path.removeprefix("fast-"))
    case = make_mtp_case([4, 2, 4, 1, 3], 16, 128, 3, torch.bfloat16, seed=43)
    case["A_log"].fill_(a_log)
    case["g"][..., ::2] = 0
    case["dt_bias"][:, ::2] = gate_x
    case["state"].mul_(10)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, lower_bound)
    assert torch.isfinite(output).all()
    assert torch.isfinite(case["state"].float()).all()
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# Huge lower_bound. On the even channels a * x puts lower_bound * sigmoid(a * x)
# near -2 (-200 saturates the gate to exactly 1, and with -1.7e38 and -88
# the sigmoid is below the smallest normal fp32); the other channels decay to
# 0. 2^64 is the last base-2 bound, the others take the base-e gate. A
# unit-scale state keeps the decay error above the tolerance.
@pytest.mark.parametrize("lower_bound, gate_x", [(-3e38, -200.0),
                                                 (-2.4e38, -87.25),
                                                 (-1.7e38, -88.0),
                                                 (-2.0**65, -44.2),
                                                 (-2.0**64, -43.5)],
                         ids=["saturated", "overflow", "subnormal-sigmoid",
                              "base-e-edge", "base-2-edge"])
@pytest.mark.parametrize("path",
                         ["fast-4x8", "fast-2x16", "fast-4x4", "generic"])
def test_kda_mtp_d128_huge_lower_bound(monkeypatch, path, lower_bound, gate_x):
    if path == "generic":
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_FORCE_GENERIC", "1")
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", path.removeprefix("fast-"))
    case = make_mtp_case([4, 2, 4, 1, 3], 16, 128, 3, torch.bfloat16, seed=47)
    case["A_log"].fill_(0.0)
    case["g"][..., ::2] = 0
    case["dt_bias"][:, ::2] = gate_x
    case["state"].mul_(10)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, lower_bound)
    assert torch.isfinite(output).all()
    assert torch.isfinite(case["state"].float()).all()
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


# Checked at entry, before the empty-batch return.
@pytest.mark.parametrize("lower_bound", [-1e39, float("-inf"), float("nan")],
                         ids=["beyond-fp32", "inf", "nan"])
@pytest.mark.parametrize("op", ["mtp", "mtp-empty", "decode", "prefill"])
def test_kda_rejects_nonfinite_lower_bound(op, lower_bound):
    case = make_mtp_case([2, 1], 4, 128, 2, torch.bfloat16, seed=53)
    match = f"kda_{op.removesuffix('-empty')}: lower_bound must be finite"
    with pytest.raises(RuntimeError, match=match):
        if op.startswith("mtp"):
            empty = op == "mtp-empty"
            tokens = 0 if empty else case["q"].shape[0]
            kda_mtp(case["q"][:tokens], case["k"][:tokens],
                    case["v"][:tokens], case["g"][:tokens],
                    case["beta"][:tokens], case["state"],
                    case["state_indices"][:0 if empty else None],
                    case["A_log"], case["dt_bias"],
                    cu_seqlens=case["cu_seqlens"][:1 if empty else None],
                    num_accepted_tokens=case["num_accepted"],
                    lower_bound=lower_bound, null_block_id=0)
        elif op == "decode":
            kda_decode(case["q"][:2], case["k"][:2], case["v"][:2],
                       case["g"][:2], case["beta"][:2].float(), case["state"],
                       case["state_indices"][:2, 0], case["A_log"],
                       case["dt_bias"], lower_bound=lower_bound)
        else:
            kda_prefill(case["q"], case["k"], case["v"], case["g"],
                        case["beta"], case["cu_seqlens"], case["A_log"],
                        case["dt_bias"], lower_bound=lower_bound)


def _extreme_qk(case, kind):
    q = torch.zeros_like(case["q"])
    k = torch.zeros_like(case["k"])
    if kind == "sparse-overlap":
        q[..., 0], k[..., 1] = 2.0**-19, 2.0**-19
        q[..., 2], k[..., 2] = 2.0**-76, 2.0**-76
        return q, k
    q.fill_({"huge": 2.0**61, "tiny": 2.0**-80, "unit": 1.0, "four": 4.0}[kind])
    return q, q.clone()


# k.q must come from the normalized, scaled vectors: a raw dot rescaled
# afterwards overflows (huge inputs without l2norm, large scale) or underflows
# (tiny inputs, nearly orthogonal inputs) where the normalized dot is
# representable. With a large scale, q is normalized before scale is applied:
# scale * inv_norm alone overflows for tiny q, and q * scale for large q.
@pytest.mark.parametrize("kind, v_mul, scale, use_qk_l2norm", [
    ("huge", 1e-3, None, False),
    ("tiny", 2.0**120, None, True),
    ("sparse-overlap", 2.0**120, None, True),
    ("unit", 2.0**-120, 2.0**126, True),
    ("tiny", 1.0, 2.0**120, True),
    ("four", 2.0**-120, 2.0**126, True),
], ids=["huge-no-l2norm", "tiny-l2norm", "sparse-overlap-l2norm",
        "large-scale-l2norm", "tiny-large-scale-l2norm",
        "large-q-large-scale-l2norm"])
@pytest.mark.parametrize("path",
                         ["fast-4x8", "fast-2x16", "fast-4x4", "generic"])
def test_kda_mtp_d128_extreme_qk(monkeypatch, path, kind, v_mul, scale,
                                 use_qk_l2norm):
    if path == "generic":
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_FORCE_GENERIC", "1")
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", path.removeprefix("fast-"))
    case = make_mtp_case([1, 1, 1, 1], 4, 128, 1, torch.bfloat16, seed=41)
    q, k = _extreme_qk(case, kind)
    case.update(q=q, k=k, v=case["v"] * v_mul)
    case["state"].zero_()
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, -5.0, scale=scale, use_qk_l2norm=use_qk_l2norm)
    assert torch.isfinite(output).all()
    if use_qk_l2norm:
        assert expected_out.abs().amax() > 1
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


@pytest.mark.parametrize("aligned", [True, False], ids=["fast", "misaligned"])
def test_kda_mtp_strided_inputs_and_out(monkeypatch, aligned):
    seq_lens, heads, dim = [4, 3, 1, 4], 4, 128
    case = make_mtp_case(seq_lens, heads, dim, 3, torch.bfloat16, seed=5)
    total = sum(seq_lens)
    hd = heads * dim
    shift = 0 if aligned else 1
    # q/k/v as column slices of a fused projection, as vLLM passes them.
    qkv = torch.empty((total, 3 * hd + 8), device="xpu", dtype=torch.bfloat16)
    for i, name in enumerate(("q", "k", "v")):
        qkv[:, shift + i * hd:shift + (i + 1) * hd] = case[name].reshape(total, hd)
    q, k, v = (qkv[:, shift + i * hd:shift + (i + 1) * hd].view(total, heads, dim)
               for i in range(3))
    g_buf = torch.zeros((total, hd + 64), device="xpu", dtype=torch.bfloat16)
    g_buf[:, :hd] = case["g"].reshape(total, hd)
    g = g_buf[:, :hd].view(total, heads, dim)
    beta_buf = torch.zeros((total, heads + 3), device="xpu", dtype=torch.bfloat16)
    beta_buf[:, 1:heads + 1] = case["beta"]
    beta = beta_buf[:, 1:heads + 1]
    # State pool with a padded slot stride; the padding must stay untouched.
    state_buf = torch.randn((case["state"].shape[0], 2, heads, dim, dim),
                            device="xpu").to(torch.bfloat16)
    state_buf[:, 0] = case["state"]
    padding = state_buf[:, 1].clone()
    state = state_buf[:, 0]
    out_buf = torch.full((total, 2 * hd), 7.0, device="xpu", dtype=torch.bfloat16)
    out = out_buf[:, :hd].view(total, heads, dim)

    output, expected_out, expected_pool = run_mtp_and_reference(
        case, -5.0, out=out, q=q, k=k, v=v, g=g, beta=beta, state=state,
        A_log=case["A_log"].reshape(1, 1, heads, 1),
        dt_bias=case["dt_bias"].reshape(hd),
    )

    assert output.data_ptr() == out.data_ptr()
    assert_mtp_close(output, expected_out, state, expected_pool)
    torch.testing.assert_close(state_buf[:, 1], padding, rtol=0, atol=0)
    assert torch.all(out_buf[:, hd:] == 7.0)


def test_kda_mtp_transposed_out_odd_offset(monkeypatch):
    # <= 2 tokens per sequence selects the transposed reduction, whose packed
    # dword out store must fall back for a 2-byte aligned out.
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", "4x8")
    seq_lens, heads, dim = [1, 2, 1, 2], 4, 128
    case = make_mtp_case(seq_lens, heads, dim, 1, torch.bfloat16, seed=9)
    total, hd = sum(seq_lens), heads * dim
    out_buf = torch.full((total, hd + 3), 7.0, device="xpu",
                         dtype=torch.bfloat16)
    out = out_buf[:, 1:hd + 1].view(total, heads, dim)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, -5.0, out=out)
    assert output.data_ptr() == out.data_ptr()
    assert_mtp_close(output, expected_out, case["state"], expected_pool)
    assert torch.all(out_buf[:, 0] == 7.0)
    assert torch.all(out_buf[:, hd + 1:] == 7.0)


# A captured graph keeps the host-side choices (layout, transposed or plain
# reduction, launch shape). cu_seqlens, slot indices, accepted counts and the
# state are read on the device, so rewriting them in place between replays
# (same token and sequence counts) must still match the reference. An average
# of 2 tokens takes the transposed reduction, 5 the plain one; H72 with 8
# sequences (576 pairs) takes the default layout (4x4 for a bf16 state, 4x8
# for fp32) with the plain reduction.
_MTP_GRAPH_LENS_T2 = ([1, 2, 3, 2, 1, 3], [2, 2, 2, 2, 2, 2],
                      [3, 1, 1, 3, 2, 2])
_MTP_GRAPH_LENS_T5 = ([4, 5, 6, 4, 5, 6], [5, 5, 5, 5, 5, 5],
                      [6, 4, 5, 6, 5, 4])
_MTP_GRAPH_LENS_H72 = ([3, 4, 2, 3, 3, 4, 2, 3], [4, 4, 4, 4, 2, 2, 2, 2],
                       [1, 4, 3, 4, 4, 2, 3, 3])


@pytest.mark.parametrize("layout, heads, lens", [
    ("4x8", 4, _MTP_GRAPH_LENS_T2),
    ("4x4", 4, _MTP_GRAPH_LENS_T2),
    ("2x16", 4, _MTP_GRAPH_LENS_T2),
    ("4x8", 4, _MTP_GRAPH_LENS_T5),
    ("4x4", 4, _MTP_GRAPH_LENS_T5),
    (None, 72, _MTP_GRAPH_LENS_H72),
], ids=["4x8-transposed", "4x4-transposed", "2x16", "4x8-plain", "4x4-plain",
        "default-h72"])
@pytest.mark.parametrize("state_dtype", [torch.bfloat16, torch.float32],
                         ids=["bf16", "fp32"])
def test_kda_mtp_graph_replay(monkeypatch, layout, heads, lens, state_dtype):
    if layout is not None:
        monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", layout)
    cols = max(max(seq_lens) for seq_lens in lens)
    cases = [make_mtp_case(seq_lens, heads, 128, cols - 1, state_dtype,
                           seed=60 + i) for i, seq_lens in enumerate(lens)]
    live = {key: value.clone() for key, value in cases[0].items()}
    out = torch.empty_like(live["q"])

    def run():
        kda_mtp(live["q"], live["k"], live["v"], live["g"], live["beta"],
                live["state"], live["state_indices"], live["A_log"],
                live["dt_bias"], cu_seqlens=live["cu_seqlens"],
                num_accepted_tokens=live["num_accepted"], lower_bound=-5.0,
                null_block_id=0, out=out)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run()

    for case in cases[1:] + cases[:1]:
        for key, value in case.items():
            live[key].copy_(value)
        expected_out, expected_pool = kda_mtp_reference(
            case["q"], case["k"], case["v"], case["g"], case["beta"],
            case["state"].clone(), case["state_indices"], case["cu_seqlens"],
            case["num_accepted"], case["A_log"], case["dt_bias"], -5.0,
            null_block_id=0)
        out.fill_(7.0)
        graph.replay()
        torch.xpu.synchronize()
        assert_mtp_close(out, expected_out, live["state"], expected_pool)


@pytest.mark.parametrize("head_dim", [16, 128])
def test_kda_mtp_invalid_read_slot_is_zero_and_unchanged(head_dim):
    case = make_mtp_case([3, 2, 2, 2, 3], 2, head_dim, 3, torch.float32, seed=3)
    accepted = case["num_accepted"].clone()
    indices = case["state_indices"].clone()
    pool = case["state"].shape[0]
    indices[0, 1] = 0          # seq 0 reads the null block
    accepted[0] = 2
    indices[1, 0] = pool + 5   # seq 1 reads out of range
    accepted[1] = 1
    accepted[2] = 0            # seq 2 has no accepted token
    accepted[3] = 5            # seq 3 accepted count exceeds the columns
    indices[4, 1] = 0          # seq 4 reads fine but skips the step-1 store
    accepted[4] = 1
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, None, state_indices=indices, num_accepted=accepted,
    )
    # Sequences 0-3 (3 + 2 + 2 + 2 tokens) have invalid read slots.
    assert torch.count_nonzero(output[:9]) == 0
    assert torch.count_nonzero(output[9:]) > 0
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


@pytest.mark.parametrize("head_dim", [16, 128])
def test_kda_mtp_uniform_4d_int64_without_num_accepted(head_dim):
    batch, tokens, heads = 3, 4, 4
    case = make_mtp_case([tokens] * batch, heads, head_dim, tokens - 1,
                         torch.float32, seed=9)
    initial = case["state"].clone()
    expected_out, expected_pool = kda_mtp_reference(
        case["q"], case["k"], case["v"], case["g"], case["beta"], initial,
        case["state_indices"], case["cu_seqlens"], None, case["A_log"],
        case["dt_bias"], -5.0,
    )
    shape4 = (batch, tokens, heads, head_dim)
    output = kda_mtp(
        case["q"].view(shape4), case["k"].view(shape4), case["v"].view(shape4),
        case["g"].view(shape4), case["beta"].view(batch, tokens, heads),
        case["state"], case["state_indices"].long(), case["A_log"],
        case["dt_bias"], lower_bound=-5.0,
    )
    assert output.shape == shape4
    assert_mtp_close(output.reshape(-1, heads, head_dim), expected_out,
                     case["state"], expected_pool)


def test_kda_mtp_int64_cu_seqlens_and_accepted():
    case = make_mtp_case([2, 4, 3], 4, 128, 3, torch.bfloat16, seed=17)
    output, expected_out, expected_pool = run_mtp_and_reference(
        case, -5.0, cu_seqlens=case["cu_seqlens"].long(),
        num_accepted=case["num_accepted"].long(),
        state_indices=case["state_indices"].long(),
    )
    assert_mtp_close(output, expected_out, case["state"], expected_pool)


def test_kda_mtp_single_token_matches_kda_decode():
    seqs, heads, dim = 5, 8, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(seqs, heads, dim)
    state = torch.randn((seqs + 2, heads, dim, dim), device="xpu") * 0.1
    indices = torch.tensor([3, 0, 6, 1, 4], device="xpu", dtype=torch.int32)
    decode_state = state.clone()
    expected = kda_decode(
        q, k, v, g, beta, decode_state, indices, A_log, dt_bias,
        lower_bound=-5.0,
    )
    output = kda_mtp(
        q, k, v, g, beta, state, indices.view(seqs, 1), A_log, dt_bias,
        lower_bound=-5.0,
    )
    torch.testing.assert_close(output, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(state, decode_state, rtol=3e-3, atol=3e-3)


@pytest.mark.parametrize(
    "batch,tokens,heads",
    [(4, 1024, 16), (1, 8192, 96)],
    ids=["b4_t1024_h16_d128", "b1_t8192_h96_d128"],
)
@pytest.mark.usefixtures("default_prefill_backend")
def test_kda_prefill_performance(batch, tokens, heads, monkeypatch):
    if os.getenv("DEEPKLOX_RUN_PERF", "0") != "1":
        pytest.skip("Set DEEPKLOX_RUN_PERF=1 to run performance tests")

    total_tokens = batch * tokens
    q, k, v, g, beta, A_log, dt_bias = make_inputs(total_tokens, heads, 128)
    cu_seqlens = torch.arange(
        0, total_tokens + 1, tokens, device="xpu", dtype=torch.int32
    )
    state = torch.randn(
        (batch, heads, 128, 128), device="xpu", dtype=torch.float32
    )
    initial_state = state.clone()
    state_indices = torch.arange(batch, device="xpu", dtype=torch.int32)

    def run_prefill():
        return kda_prefill(
            q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
            lower_bound=-5.0, initial_state=state,
            state_indices=state_indices,
        )

    def run_reference():
        return kda_torch_ops(
            q, k, v, g, beta, A_log, dt_bias, initial_state, tokens
        )

    pipeline_env = "DEEPKLOX_KDA_DISABLE_UPDATE_FRAGMENT_PIPELINE"
    previous_pipeline_env = os.environ.get(pipeline_env)
    try:
        os.environ[pipeline_env] = "1"
        state.copy_(initial_state)
        baseline_output, returned_state = run_prefill()
        baseline_output = baseline_output.clone()
        baseline_state = state.clone()
        assert baseline_output.shape == (total_tokens, heads, 128)
        assert returned_state.data_ptr() == state.data_ptr()
        assert torch.isfinite(baseline_output).all()
        assert torch.isfinite(baseline_state).all()
    finally:
        if previous_pipeline_env is None:
            os.environ.pop(pipeline_env, None)
        else:
            os.environ[pipeline_env] = previous_pipeline_env
    state.copy_(initial_state)
    output, returned_state = run_prefill()
    assert output.shape == (total_tokens, heads, 128)
    assert returned_state.data_ptr() == state.data_ptr()
    assert torch.isfinite(output).all()
    assert torch.isfinite(state).all()
    repeatability_runs = int(os.getenv(
        "DEEPKLOX_KDA_REPEATABILITY_RUNS",
        "20" if os.getenv("DEEPKLOX_KDA_PROFILE", "0") == "1" else "1",
    ))
    if repeatability_runs < 1:
        raise ValueError("DEEPKLOX_KDA_REPEATABILITY_RUNS must be positive")
    for repeatability_run in range(1, repeatability_runs):
        if not torch.equal(output, baseline_output) or not torch.equal(
            state, baseline_state
        ):
            break
        state.copy_(initial_state)
        output, returned_state = run_prefill()
        assert returned_state.data_ptr() == state.data_ptr()
        if not torch.equal(output, baseline_output) or not torch.equal(
            state, baseline_state
        ):
            print(
                "KDA repeatability stress caught a mismatch at "
                f"run={repeatability_run + 1}/{repeatability_runs}"
            )
            break
    else:
        if repeatability_runs > 1:
            print(
                "KDA repeatability stress passed: "
                f"runs={repeatability_runs}"
            )
    if not torch.equal(output, baseline_output) or not torch.equal(
        state, baseline_state
    ):
        primary_output = output.clone()
        primary_state = state.clone()
        print(
            "KDA repeatability environment: "
            f"{pipeline_env}={os.environ.get(pipeline_env)!r}, "
            "backend_expected=hierarchical_c16"
        )
        report_prefill_repeatability_mismatch(
            "primary vs baseline",
            primary_output,
            baseline_output,
            primary_state,
            baseline_state,
            tokens,
        )
        for rerun in range(3):
            state.copy_(initial_state)
            rerun_output, _ = run_prefill()
            rerun_state = state.clone()
            report_prefill_repeatability_mismatch(
                f"rerun {rerun + 1} vs baseline",
                rerun_output,
                baseline_output,
                rerun_state,
                baseline_state,
                tokens,
            )
            report_prefill_repeatability_mismatch(
                f"rerun {rerun + 1} vs primary",
                rerun_output,
                primary_output,
                rerun_state,
                primary_state,
                tokens,
            )
        previous_probe_env = os.environ.get(pipeline_env)
        try:
            os.environ[pipeline_env] = "1"
            state.copy_(initial_state)
            baseline_mode_output, _ = run_prefill()
            baseline_mode_state = state.clone()
        finally:
            if previous_probe_env is None:
                os.environ.pop(pipeline_env, None)
            else:
                os.environ[pipeline_env] = previous_probe_env
        report_prefill_repeatability_mismatch(
            "baseline-mode rerun vs baseline",
            baseline_mode_output,
            baseline_output,
            baseline_mode_state,
            baseline_state,
            tokens,
        )
        guard_env = "DEEPKLOX_KDA_XE3_CHUNK_SKIP_DECAY_GUARD"
        previous_guard_env = os.environ.get(guard_env)
        try:
            os.environ[guard_env] = "1"
            state.copy_(initial_state)
            forced_chunk_output, _ = run_prefill()
            forced_chunk_state = state.clone()
        finally:
            if previous_guard_env is None:
                os.environ.pop(guard_env, None)
            else:
                os.environ[guard_env] = previous_guard_env
        report_prefill_repeatability_mismatch(
            "forced hierarchical C16 vs primary",
            forced_chunk_output,
            primary_output,
            forced_chunk_state,
            primary_state,
            tokens,
        )
        state.copy_(initial_state)
        torch.xpu.synchronize()
        synchronized_output, _ = run_prefill()
        torch.xpu.synchronize()
        synchronized_state = state.clone()
        report_prefill_repeatability_mismatch(
            "synchronized reset and launch vs primary",
            synchronized_output,
            primary_output,
            synchronized_state,
            primary_state,
            tokens,
        )
        report_prefill_repeatability_mismatch(
            "synchronized reset and launch vs baseline",
            synchronized_output,
            baseline_output,
            synchronized_state,
            baseline_state,
            tokens,
        )
        stage_sync_env = "DEEPKLOX_KDA_XE3_CHUNK_DEBUG_STAGE_SYNC"
        previous_stage_sync_env = os.environ.get(stage_sync_env)
        try:
            os.environ[stage_sync_env] = "1"
            state.copy_(initial_state)
            stage_sync_output, _ = run_prefill()
            stage_sync_state = state.clone()
        finally:
            if previous_stage_sync_env is None:
                os.environ.pop(stage_sync_env, None)
            else:
                os.environ[stage_sync_env] = previous_stage_sync_env
        report_prefill_repeatability_mismatch(
            "host-synchronized chunk stages vs primary",
            stage_sync_output,
            primary_output,
            stage_sync_state,
            primary_state,
            tokens,
        )
        report_prefill_repeatability_mismatch(
            "host-synchronized chunk stages vs baseline",
            stage_sync_output,
            baseline_output,
            stage_sync_state,
            baseline_state,
            tokens,
        )
        state.copy_(primary_state)
    torch.testing.assert_close(output, baseline_output, rtol=0, atol=0)
    torch.testing.assert_close(state, baseline_state, rtol=0, atol=0)
    expected_output, _ = run_reference()
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    state.copy_(initial_state)
    profile_kda_phases(
        f"prefill_b{batch}_t{tokens}_h{heads}",
        run_prefill,
        lambda: state.copy_(initial_state),
    )
    large_case = total_tokens * heads > 100_000
    latency_ms = benchmark_stateful_ms(
        run_prefill, state, initial_state,
        warmup=1 if large_case else 2,
        iters=3 if large_case else 10,
    )

    reference_ms = benchmark_ms(
        run_reference,
        warmup=0 if large_case else 1,
        iters=1 if large_case else 3,
    )
    throughput, tflops, bandwidth = kda_perf_metrics(
        "prefill", total_tokens, batch, heads, 128, latency_ms
    )
    ref_throughput, ref_tflops, ref_bandwidth = kda_perf_metrics(
        "prefill", total_tokens, batch, heads, 128, reference_ms
    )
    internal_traffic_bytes = kda_prefill_internal_traffic_bytes(
        total_tokens, batch, heads, 128
    )
    internal_bandwidth_tbps = internal_traffic_bytes / (latency_ms * 1e-3) / 1e12
    print(
        f"KDA prefill b={batch} t={tokens} h={heads} d=128 | "
        f"kernel: latency={latency_ms:.3f} ms, throughput={throughput:.3f} Mtoken/s, "
        f"compute={tflops:.3f} TFLOPS, bandwidth={bandwidth:.3f} GB/s, "
        f"logical_internal_traffic={internal_traffic_bytes / 1e9:.3f} GB, "
        f"logical_internal_bandwidth={internal_bandwidth_tbps:.3f} TB/s | "
        f"torch: latency={reference_ms:.3f} ms, throughput={ref_throughput:.3f} Mtoken/s, "
        f"compute={ref_tflops:.3f} TFLOPS, bandwidth={ref_bandwidth:.3f} GB/s | "
        f"speedup={reference_ms / latency_ms:.2f}x"
    )


def test_kda_decode_performance():
    if os.getenv("DEEPKLOX_RUN_PERF", "0") != "1":
        pytest.skip("Set DEEPKLOX_RUN_PERF=1 to run performance tests")

    batch, heads, head_dim = 256, 16, 128
    q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, head_dim)
    state = torch.randn(
        (batch, heads, head_dim, head_dim),
        device="xpu",
        dtype=torch.float32,
    )
    initial_state = state.clone()
    state_indices = torch.arange(batch, device="xpu", dtype=torch.int32)
    output = torch.empty_like(q)

    def run_decode():
        return kda_decode(
            q, k, v, g, beta, state, state_indices, A_log, dt_bias,
            lower_bound=-5.0, out=output,
        )

    def run_reference():
        return kda_torch_ops(
            q, k, v, g, beta, A_log, dt_bias, initial_state, 1
        )

    expected_output, expected_state = run_reference()
    state.copy_(initial_state)
    result = run_decode()
    assert result.data_ptr() == output.data_ptr()
    torch.testing.assert_close(result, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(state, expected_state, rtol=3e-3, atol=3e-3)
    state.copy_(initial_state)
    profile_kda_phases(
        f"decode_b{batch}_h{heads}",
        run_decode,
        lambda: state.copy_(initial_state),
    )
    latency_ms = benchmark_stateful_ms(
        run_decode, state, initial_state, warmup=5, iters=20
    )

    reference_ms = benchmark_ms(run_reference, warmup=2, iters=10)
    throughput, tflops, bandwidth = kda_perf_metrics(
        "decode", batch, batch, heads, head_dim, latency_ms
    )
    ref_throughput, ref_tflops, ref_bandwidth = kda_perf_metrics(
        "decode", batch, batch, heads, head_dim, reference_ms
    )
    print(
        f"KDA decode b={batch} h={heads} d={head_dim} | "
        f"kernel: latency={latency_ms:.3f} ms, throughput={throughput:.3f} Mtoken/s, "
        f"compute={tflops:.3f} TFLOPS, bandwidth={bandwidth:.3f} GB/s | "
        f"torch: latency={reference_ms:.3f} ms, throughput={ref_throughput:.3f} Mtoken/s, "
        f"compute={ref_tflops:.3f} TFLOPS, bandwidth={ref_bandwidth:.3f} GB/s | "
        f"speedup={reference_ms / latency_ms:.2f}x"
    )


def run_kda_perf_matrix(*, check_correctness=True, measure_performance=True):
    if os.getenv("DEEPKLOX_RUN_PERF", "0") != "1":
        pytest.skip("Set DEEPKLOX_RUN_PERF=1 to run performance tests")
    if not check_correctness and not measure_performance:
        return []

    repeats = int(os.getenv("DEEPKLOX_KDA_BENCH_REPEATS", "5"))
    if repeats <= 0:
        raise ValueError("DEEPKLOX_KDA_BENCH_REPEATS must be positive")

    head_values = [32, 16, 8]
    decode_batches = [1, 8, 32, 128, 256]
    prefill_cases = [
        ("prefill_b1_1k", 1, 1024),
        ("prefill_b1_4k", 1, 4096),
        ("prefill_b1_8k", 1, 8192),
        ("prefill_b4_2k", 4, 2048),
        ("prefill_b8_1k", 8, 1024),
        ("prefill_b1_1.5k", 1, 1536),
        ("prefill_b1_50k", 1, 50000),
    ]
    run_50k_all_heads = os.getenv("DEEPKLOX_KDA_MATRIX_RUN_50K_ALL", "0") == "1"
    results = []

    if measure_performance:
        print(f"H  case            median_ms   repeat_range_ms ({repeats} repeats)")
    else:
        print("Checking KDA benchmark cases")

    for heads in head_values:
        for batch in decode_batches:
            q, k, v, g, beta, A_log, dt_bias = make_inputs(batch, heads, 128)
            state = torch.randn(
                (batch, heads, 128, 128), device="xpu", dtype=torch.float32
            ) * 0.05
            initial_state = state.clone()
            state_indices = torch.arange(batch, device="xpu", dtype=torch.int32)
            out = torch.empty_like(q)
            cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)

            def run_decode():
                return kda_decode(
                    q, k, v, g, beta, state, state_indices, A_log, dt_bias,
                    lower_bound=-5.0, out=out,
                )

            if check_correctness:
                expected_output, expected_state = kda_reference(
                    q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                    initial_state, -5.0,
                )
                state.copy_(initial_state)
                output = run_decode()
                torch.testing.assert_close(
                    output, expected_output, rtol=3e-2, atol=3e-2
                )
                torch.testing.assert_close(
                    state, expected_state, rtol=3e-3, atol=3e-3
                )
            if not measure_performance:
                continue

            repeat_medians = benchmark_stateful_repeat_medians_ms(
                run_decode, state, initial_state,
                warmup=5, iters=20, repeats=repeats,
            )
            median_ms = statistics.median(repeat_medians)
            print(
                f"{heads:<2} decode_b{batch:<3} {median_ms:10.4f} ms "
                f"[{min(repeat_medians):.4f}, {max(repeat_medians):.4f}]"
            )
            results.append((heads, "decode", batch, 1, median_ms))

        for case_name, batch, tokens in prefill_cases:
            if tokens == 50000 and heads < 32 and not run_50k_all_heads:
                print(f"{heads:<2} {case_name:<15} {'skipped':>10}")
                results.append((heads, "prefill", batch, tokens, None))
                continue

            total_tokens = batch * tokens
            q, k, v, g, beta, A_log, dt_bias = make_inputs(total_tokens, heads, 128)
            cu_seqlens = torch.arange(
                0, total_tokens + 1, tokens, device="xpu", dtype=torch.int32
            )
            state = torch.randn(
                (batch, heads, 128, 128), device="xpu", dtype=torch.float32
            ) * 0.05
            initial_state = state.clone()
            state_indices = torch.arange(batch, device="xpu", dtype=torch.int32)

            def run_prefill():
                return kda_prefill(
                    q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                    lower_bound=-5.0, initial_state=state,
                    state_indices=state_indices,
                )

            if check_correctness:
                expected_output, expected_state = kda_reference(
                    q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                    initial_state, -5.0,
                )
                state.copy_(initial_state)
                output, returned_state = run_prefill()
                assert returned_state.data_ptr() == state.data_ptr()

                def run_additional_diagnostics():
                    diagnose_prefill_prefixes(
                        q, k, v, g, beta, A_log, dt_bias,
                        initial_state, state_indices, batch, tokens,
                    )

                assert_prefill_benchmark_close(
                    output,
                    expected_output,
                    state,
                    expected_state,
                    run_additional_diagnostics,
                )

            if not measure_performance:
                continue

            large_case = total_tokens * heads > 100_000
            repeat_medians = benchmark_stateful_repeat_medians_ms(
                run_prefill,
                state,
                initial_state,
                warmup=1 if large_case else 2,
                iters=3 if large_case else 10,
                repeats=repeats,
            )
            median_ms = statistics.median(repeat_medians)
            print(
                f"{heads:<2} {case_name:<15} {median_ms:10.4f} ms "
                f"[{min(repeat_medians):.4f}, {max(repeat_medians):.4f}]"
            )
            results.append((heads, "prefill", batch, tokens, median_ms))

    if check_correctness and not measure_performance:
        print("KDA benchmark case correctness passed")
    return results


def run_kda_checked_perf_matrix():
    print("=== KDA correctness phase ===")
    run_kda_perf_matrix(check_correctness=True, measure_performance=False)
    torch.xpu.synchronize()
    print("\n=== KDA timing phase ===")
    return run_kda_perf_matrix(
        check_correctness=False, measure_performance=True
    )


def test_kda_perf_matrix_image_shapes():
    run_kda_checked_perf_matrix()


def write_kda_benchmark_figure(results, output_path):
    row_height = 30
    header_height = 78
    width = 760
    height = header_height + row_height * (len(results) + 1) + 24
    columns = (
        ("Heads", 24),
        ("Workload", 112),
        ("Batch", 274),
        ("Sequence length", 374),
        ("Median latency", 548),
    )

    def format_tokens(tokens):
        if tokens >= 1000 and tokens % 1000 == 0:
            return f"{tokens // 1000}k"
        if tokens == 1536:
            return "1.5k"
        return str(tokens)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "text { font-family: 'DejaVu Sans', sans-serif; fill: #17202a; }",
        ".title { font-size: 22px; font-weight: 700; }",
        ".header { font-size: 13px; font-weight: 700; fill: #ffffff; }",
        ".cell { font-size: 13px; }",
        ".latency { font-family: 'DejaVu Sans Mono', monospace; font-weight: 700; }",
        "</style>",
        f'<rect width="{width}" height="{height}" fill="#f4f6f7"/>',
        '<text class="title" x="24" y="34">KDA performance</text>',
        '<text class="cell" x="24" y="57" fill="#566573">D=128; decode sequence length is 1 token</text>',
        f'<rect x="16" y="{header_height}" width="{width - 32}" height="{row_height}" rx="4" fill="#1f4e5f"/>',
    ]
    for label, x in columns:
        lines.append(
            f'<text class="header" x="{x}" y="{header_height + 20}">{label}</text>'
        )

    previous_heads = None
    for index, (heads, workload, batch, tokens, latency_ms) in enumerate(results):
        y = header_height + row_height * (index + 1)
        fill = "#ffffff" if index % 2 == 0 else "#e8eef0"
        if previous_heads is not None and heads != previous_heads:
            lines.append(
                f'<line x1="16" y1="{y}" x2="{width - 16}" y2="{y}" stroke="#1f4e5f" stroke-width="2"/>'
            )
        lines.append(
            f'<rect x="16" y="{y}" width="{width - 32}" height="{row_height}" fill="{fill}"/>'
        )
        values = (
            str(heads), workload, str(batch), format_tokens(tokens),
            "skipped" if latency_ms is None else f"{latency_ms:.4f} ms",
        )
        for (unused_label, x), value in zip(columns, values):
            css_class = "cell latency" if x == columns[-1][1] else "cell"
            lines.append(
                f'<text class="{css_class}" x="{x}" y="{y + 20}">{value}</text>'
            )
        previous_heads = heads

    lines.append("</svg>")
    Path(output_path).write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote KDA benchmark figure to {output_path}")


# FlashKDA-style C=16 Xe3P (CRI) prefill backend, selected with
# DEEPKLOX_KDA_PREFILL_BACKEND=flashkda_fused / flashkda_decomp. An explicit
# backend never falls back: a batch it declines is an error instead of a silent
# fallback to the hierarchical C16 path. Every test runs once per kernel form.

FLASHKDA_FORMS = ["flashkda_fused", "flashkda_decomp"]


def make_flashkda_inputs(seq_lens, heads, seed=7, gate="trained", v_scale=0.2):
    generator = torch.Generator().manual_seed(seed)
    tokens = sum(seq_lens)
    shape = (tokens, heads, 128)

    def randn(*size):
        return torch.randn(*size, generator=generator)

    q = randn(shape).to(torch.bfloat16)
    k = randn(shape).to(torch.bfloat16)
    v = (randn(shape) * v_scale).to(torch.bfloat16)
    if gate == "unit_normal":
        g = randn(shape)
        A_log = torch.rand(heads, generator=generator)
        dt_bias = torch.rand(heads, 128, generator=generator)
    elif gate == "extreme":
        g = randn(shape) * 8.0
        A_log = randn(heads) * 0.1
        dt_bias = randn(heads, 128) * 0.1
    else:
        # Trained sigmoid-gate models sit deep in the retention regime.
        g = randn(shape) * 0.5 - 1.9
        A_log = randn(heads) * 0.1
        dt_bias = randn(heads, 128) * 0.1
    beta = randn(tokens, heads)
    cu_seqlens = torch.tensor(
        [0] + torch.tensor(seq_lens, dtype=torch.int64).cumsum(0).tolist(),
        dtype=torch.int32,
    )
    return {
        "q": q.to("xpu"),
        "k": k.to("xpu"),
        "v": v.to("xpu"),
        "g": g.to(torch.bfloat16).to("xpu"),
        "beta": beta.to("xpu"),
        "A_log": A_log.float().to("xpu"),
        "dt_bias": dt_bias.float().to("xpu"),
        "cu_seqlens": cu_seqlens.to("xpu"),
        "seq_lens": list(seq_lens),
        "heads": heads,
    }


def make_flashkda_state(batches, heads, dtype, seed=11):
    generator = torch.Generator().manual_seed(seed)
    state = torch.randn((batches, heads, 128, 128), generator=generator) * 0.05
    return state.to(dtype).to("xpu")


def run_flashkda_prefill(inputs, lower_bound, state_dtype, **kwargs):
    state = kwargs.pop(
        "initial_state",
        make_flashkda_state(len(inputs["seq_lens"]), inputs["heads"], state_dtype),
    )
    return kda_prefill(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"],
        inputs["cu_seqlens"], inputs["A_log"], inputs["dt_bias"],
        lower_bound=lower_bound, initial_state=state, **kwargs,
    )


def flashkda_reference(inputs, lower_bound, initial_state):
    return kda_reference(
        inputs["q"], inputs["k"], inputs["v"], inputs["g"], inputs["beta"],
        inputs["cu_seqlens"], inputs["A_log"], inputs["dt_bias"],
        initial_state.float(), lower_bound,
    )


def assert_flashkda_matches_reference(inputs, lower_bound, state_dtype):
    initial_state = make_flashkda_state(
        len(inputs["seq_lens"]), inputs["heads"], state_dtype
    )
    expected_output, expected_state = flashkda_reference(
        inputs, lower_bound, initial_state
    )
    output, final_state = run_flashkda_prefill(
        inputs, lower_bound, state_dtype, initial_state=initial_state.clone()
    )
    state_tol = 3e-3 if state_dtype == torch.float32 else 2e-2
    torch.testing.assert_close(
        output.float(), expected_output.float(), rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        final_state.float(), expected_state.float(),
        rtol=state_tol, atol=state_tol,
    )


def select_flashkda_backend(monkeypatch, backend):
    """Select a FlashKDA form, skipping when the backend is unavailable."""
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    inputs = make_flashkda_inputs([16], 1, seed=0)
    try:
        run_flashkda_prefill(inputs, -5.0, torch.float32)
    except RuntimeError as error:
        if "flashkda unavailable" in str(error) or "requires Xe3P" in str(
            error
        ):
            pytest.skip(f"FlashKDA backend unavailable: {error}")
        raise
    return monkeypatch


@pytest.fixture(params=FLASHKDA_FORMS)
def flashkda(request, monkeypatch):
    return select_flashkda_backend(monkeypatch, request.param)


FLASHKDA_REFERENCE_CASES = {
    "probe": dict(seq_lens=[48], heads=2),
    "mini_varlen": dict(seq_lens=[1, 19, 0, 15, 33], heads=2),
    "fixed_b1_s256": dict(seq_lens=[256], heads=4),
    "fixed_b2_s1024": dict(seq_lens=[1024, 1024], heads=4),
    "varlen_tails": dict(
        seq_lens=[1, 2, 15, 16, 0, 19, 1029, 0, 35, 3], heads=4
    ),
    "mixed_decode_prefill": dict(seq_lens=[1, 1, 1, 80, 197], heads=4),
    "unit_normal_gate": dict(
        seq_lens=[144, 73], heads=4, gate="unit_normal", v_scale=1.0
    ),
    "extreme_gate": dict(seq_lens=[144, 73], heads=4, gate="extreme"),
    # N * H > 48 with >= 256 tiles per sequence, and N > 1 with H < 32 so the
    # call is not segmented: K2' takes the 16-row slice route instead of the
    # 8-row one the other cases use.
    "long_many_heads": dict(seq_lens=[4096, 4096], heads=25),
    # N == 1 or H >= 32 with more than 1024 / H tiles: K1' and K2' run once
    # per segment of 1024 / H global tiles, and K2' resumes sequences from
    # the state the previous segment left.
    "mini_segments": dict(seq_lens=[208, 324], heads=32),
    "segments_b1": dict(seq_lens=[1013], heads=64),
    "segments_long": dict(seq_lens=[711, 93], heads=32),
    # N * H > 4854: one 32-tile ring per (sequence, head) would exceed the
    # 2 GiB workspace limit; the fused workspace holds one per work-group.
    "many_seqs_h64": dict(seq_lens=[1, 19, 3, 0] * 20, heads=64),
}


@pytest.mark.parametrize(
    "case", scoped(list(FLASHKDA_REFERENCE_CASES), ["mini_varlen"])
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_flashkda_backend_matches_reference(
    flashkda, case, state_dtype
):
    spec = dict(FLASHKDA_REFERENCE_CASES[case])
    inputs = make_flashkda_inputs(spec.pop("seq_lens"), spec.pop("heads"), **spec)
    assert_flashkda_matches_reference(inputs, -5.0, state_dtype)


@pytest.mark.parametrize("lower_bound", [-2.0, -0.5])
def test_kda_prefill_flashkda_backend_lower_bounds(flashkda, lower_bound):
    inputs = make_flashkda_inputs([100, 37], 4)
    assert_flashkda_matches_reference(inputs, lower_bound, torch.float32)


FLASHKDA_POOL_CASES = {
    "mini": dict(seq_lens=[17, 40, 15, 23, 64], heads=4, pool=8,
                 slots=[6, -1, 0, -1, 3]),
    # Segmented (H = 32, 32-tile segments): boundaries at global tiles 32 and
    # 64 fall inside sequences 5 and 7, around a pad slot and an empty one.
    "segments_varlen": dict(seq_lens=[1, 300, 0, 77, 16, 530, 15, 257],
                            heads=32, pool=10,
                            slots=[9, 0, 7, 3, -1, 5, 1, 8]),
    # Slots >= pool size are invalid and skipped like pad slots.
    "out_of_range": dict(seq_lens=[17, 40, 33], heads=4, pool=2,
                         slots=[1, 2, 7]),
}


@pytest.mark.parametrize("case", list(FLASHKDA_POOL_CASES))
@pytest.mark.parametrize("cu_dtype", [torch.int32, torch.int64])
def test_kda_prefill_flashkda_backend_pool_state_and_pad_slot(
    flashkda, case, cu_dtype
):
    """Pool-indexed state; a -1 or out-of-range slot skips its sequence."""
    spec = FLASHKDA_POOL_CASES[case]
    seq_lens = spec["seq_lens"]
    inputs = make_flashkda_inputs(seq_lens, spec["heads"])
    inputs["cu_seqlens"] = inputs["cu_seqlens"].to(cu_dtype)
    pool = make_flashkda_state(spec["pool"], spec["heads"], torch.float32)
    state_indices = torch.tensor(
        spec["slots"], device="xpu", dtype=cu_dtype
    )
    output, final_pool = run_flashkda_prefill(
        inputs, -5.0, torch.float32,
        initial_state=pool.clone(), state_indices=state_indices,
    )

    pool_size = spec["pool"]
    live = [b for b, slot in enumerate(state_indices.tolist())
            if 0 <= slot < pool_size]
    offsets = inputs["cu_seqlens"].tolist()
    for batch in live:
        begin, end = offsets[batch], offsets[batch + 1]
        slot = state_indices[batch].item()
        sub = {
            key: inputs[key][begin:end]
            for key in ("q", "k", "v", "g", "beta")
        }
        sub.update(
            A_log=inputs["A_log"], dt_bias=inputs["dt_bias"],
            cu_seqlens=torch.tensor([0, end - begin], device="xpu"),
        )
        expected_output, expected_state = flashkda_reference(
            sub, -5.0, pool[slot:slot + 1]
        )
        torch.testing.assert_close(
            output[begin:end], expected_output, rtol=3e-2, atol=3e-2
        )
        torch.testing.assert_close(
            final_pool[slot:slot + 1], expected_state, rtol=3e-3, atol=3e-3
        )
    for batch, slot in enumerate(state_indices.tolist()):
        if not 0 <= slot < pool_size:
            begin, end = offsets[batch], offsets[batch + 1]
            assert torch.count_nonzero(output[begin:end]) == 0
    untouched = [s for s in range(pool.size(0))
                 if s not in state_indices.tolist()]
    torch.testing.assert_close(
        final_pool[untouched], pool[untouched], rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("seq_lens", "heads"),
    [
        ([64, 128, 256], 4),
        ([17, 1031, 0, 33], 4),
        ([1, 300, 0, 77, 16, 530, 15, 257], 32),
    ],
    ids=["pow2", "varlen", "segments_varlen"],
)
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_flashkda_backend_close_to_default(
    flashkda, seq_lens, heads, state_dtype
):
    inputs = make_flashkda_inputs(seq_lens, heads)
    initial_state = make_flashkda_state(len(seq_lens), heads, state_dtype)
    flash_output, flash_state = run_flashkda_prefill(
        inputs, -5.0, state_dtype, initial_state=initial_state.clone()
    )
    flashkda.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "default")
    default_output, default_state = run_flashkda_prefill(
        inputs, -5.0, state_dtype, initial_state=initial_state.clone()
    )
    torch.testing.assert_close(
        flash_output, default_output, rtol=3e-2, atol=3e-2
    )
    torch.testing.assert_close(
        flash_state.float(), default_state.float(), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    ("lower_bound", "kwargs", "reason"),
    [
        pytest.param(None, {}, "softplus", id="softplus-gate"),
        pytest.param(-6.0, {}, "-5 <= lower_bound", id="lower-bound-below-5"),
        pytest.param(-5.0, {"scale": 0.5}, "default D", id="custom-scale"),
        pytest.param(
            -5.0, {"use_qk_l2norm": False}, "L2", id="no-qk-l2norm"
        ),
    ],
)
def test_kda_prefill_flashkda_backend_strict_declines(
    flashkda, lower_bound, kwargs, reason
):
    inputs = make_flashkda_inputs([64, 64], 2)
    with pytest.raises(RuntimeError, match="flashkda"):
        run_flashkda_prefill(inputs, lower_bound, torch.float32, **kwargs)


def test_kda_prefill_flashkda_backend_head_counts(flashkda):
    for heads, seq_lens in ((8, [256]), (32, [64, 200, 17]), (64, [128, 96])):
        assert_flashkda_matches_reference(
            make_flashkda_inputs(seq_lens, heads), -5.0, torch.float32
        )


# The fused kernel runs N * H (sequence, head) items on at most one
# work-group per Xe-core, so with N * H > 32 a work-group chains a
# cost-balanced run of head-major items and prepares the next item's first
# 256-token window while it finishes the current one. Window boundaries,
# empty sequences, a pad slot, skewed lengths and (H = 24) runs crossing
# head boundaries fall inside the chains; H = 128 takes the skewed head
# order (4 heads per work-group). The single-sequence references
# (N * H <= 32) take the one-work-group-per-item fused kernel instead.
FLASHKDA_CHAIN_CASES = {
    "h16_varlen": dict(seq_lens=[257, 0, 1, 512, 15, 300, 0, 16, 770],
                       heads=16, pad=3),
    "h64_b3": dict(seq_lens=[300, 17, 256], heads=64, pad=1),
    "h128_b3": dict(seq_lens=[290, 0, 70], heads=128, pad=2),
    "h8_skew": dict(seq_lens=[1100, 40, 33, 0, 600, 5, 280, 64, 17, 900],
                    heads=8, pad=2),
    "h24_cross": dict(seq_lens=[700, 3, 129, 0, 400], heads=24, pad=4),
}


def slice_flashkda_inputs(inputs, begin, end, h0, h1):
    sub = {
        key: inputs[key][begin:end, h0:h1].contiguous()
        for key in ("q", "k", "v", "g", "beta")
    }
    sub.update(
        A_log=inputs["A_log"][h0:h1].contiguous(),
        dt_bias=inputs["dt_bias"][h0:h1].contiguous(),
        cu_seqlens=torch.tensor(
            [0, end - begin], device="xpu", dtype=torch.int32
        ),
        seq_lens=[end - begin],
        heads=h1 - h0,
    )
    return sub


@pytest.mark.parametrize("case", list(FLASHKDA_CHAIN_CASES))
@pytest.mark.parametrize("pool", [False, True], ids=["identity", "pool"])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_flashkda_backend_fused_chains_match_solo(
    monkeypatch, case, pool, state_dtype
):
    """Chained items are bit-identical to unchained runs of each sequence
    over groups of at most 16 heads."""
    select_flashkda_backend(monkeypatch, "flashkda_fused")
    spec = FLASHKDA_CHAIN_CASES[case]
    seq_lens, heads = spec["seq_lens"], spec["heads"]
    inputs = make_flashkda_inputs(seq_lens, heads)
    values = make_flashkda_state(len(seq_lens), heads, state_dtype)
    if pool:
        slots = [len(seq_lens) - 1 - b for b in range(len(seq_lens))]
        slots[spec["pad"]] = -1
        output, state = run_flashkda_prefill(
            inputs, -5.0, state_dtype, initial_state=values.clone(),
            state_indices=torch.tensor(
                slots, device="xpu", dtype=torch.int32
            ),
        )
        untouched = len(seq_lens) - 1 - spec["pad"]
        assert torch.equal(state[untouched], values[untouched])
    else:
        slots = list(range(len(seq_lens)))
        output, state = run_flashkda_prefill(
            inputs, -5.0, state_dtype, initial_state=values.clone()
        )
    offsets = inputs["cu_seqlens"].tolist()
    for batch, slot in enumerate(slots):
        begin, end = offsets[batch], offsets[batch + 1]
        if slot < 0:
            assert torch.count_nonzero(output[begin:end]) == 0
            continue
        if begin == end:
            assert torch.equal(state[slot], values[slot])
            continue
        for h0 in range(0, heads, 16):
            h1 = min(h0 + 16, heads)
            solo_output, solo_state = run_flashkda_prefill(
                slice_flashkda_inputs(inputs, begin, end, h0, h1), -5.0,
                state_dtype,
                initial_state=values[slot:slot + 1, h0:h1].contiguous(),
            )
            assert torch.equal(output[begin:end, h0:h1], solo_output)
            assert torch.equal(state[slot:slot + 1, h0:h1], solo_state)


@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_unset_backend_runs_flashkda(monkeypatch, state_dtype):
    select_flashkda_backend(monkeypatch, "flashkda")
    # T * H > 4096, so an fp32 state skips the exact small-prefill path.
    inputs = make_flashkda_inputs([1100, 77], 4)
    initial_state = make_flashkda_state(2, 4, state_dtype)
    flash_output, flash_state = run_flashkda_prefill(
        inputs, -5.0, state_dtype, initial_state=initial_state.clone()
    )
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")
    output, state = run_flashkda_prefill(
        inputs, -5.0, state_dtype, initial_state=initial_state.clone()
    )
    assert torch.equal(output, flash_output)
    assert torch.equal(state, flash_state)


# The unset default on the shapes it now takes FlashKDA for (heads, varlen,
# segmented, both state dtypes), checked against the reference. With an fp32
# state, cases with T * H <= 4096 (mini_varlen, mixed_decode_prefill) take
# the exact fp32 path instead; the larger ones cover FlashKDA.
@pytest.mark.parametrize("case", scoped(
    ["mini_varlen", "varlen_tails", "mixed_decode_prefill", "fixed_b2_s1024",
     "long_many_heads", "mini_segments", "segments_b1", "many_seqs_h64"],
    ["mini_varlen"]))
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_unset_backend_matches_reference(monkeypatch, case,
                                                     state_dtype):
    select_flashkda_backend(monkeypatch, "flashkda")
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")
    spec = dict(FLASHKDA_REFERENCE_CASES[case])
    inputs = make_flashkda_inputs(spec.pop("seq_lens"), spec.pop("heads"),
                                  **spec)
    assert_flashkda_matches_reference(inputs, -5.0, state_dtype)


# Inputs FlashKDA declines fall back under the unset default to the
# "default" dispatch (bit-exact) instead of raising.
@pytest.mark.parametrize("declined", ["softplus", "no_l2norm", "scale"])
def test_kda_prefill_unset_backend_declined_falls_back(monkeypatch, declined):
    # Set directly so builds without FlashKDA also cover the fallback.
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda")
    inputs = make_flashkda_inputs([300, 77], 4)
    lower_bound, kwargs = -5.0, {}
    if declined == "softplus":
        lower_bound = None
    elif declined == "no_l2norm":
        # Normalize q/k up front so the unnormalized recurrence stays finite.
        for name in ("q", "k"):
            inputs[name] = F.normalize(inputs[name].float(), dim=-1).to(
                inputs[name].dtype)
        kwargs["use_qk_l2norm"] = False
    else:
        kwargs["scale"] = 0.05
    with pytest.raises(RuntimeError, match="flashkda"):
        run_flashkda_prefill(inputs, lower_bound, torch.bfloat16, **kwargs)
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "default")
    expected = run_flashkda_prefill(inputs, lower_bound, torch.bfloat16,
                                    **kwargs)
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")
    got = run_flashkda_prefill(inputs, lower_bound, torch.bfloat16, **kwargs)
    assert bool(torch.isfinite(expected[0]).all())
    assert torch.equal(got[0], expected[0])
    assert torch.equal(got[1], expected[1])


# The unset default under XPU graph capture: an eligible call (FlashKDA) and
# one FlashKDA declines in flash_kda_xe3 (a state pool that is not 64-byte
# aligned), which falls through to the default dispatch. Each replay gets new
# sequence boundaries, state slots and activations, written in place, and
# must match eager execution from the same initial pool.
@pytest.mark.parametrize("declined", [False, True],
                         ids=["flashkda", "declined"])
def test_kda_prefill_unset_backend_graph_replay(monkeypatch, declined):
    if not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("torch.xpu.XPUGraph unavailable")
    if not declined:
        select_flashkda_backend(monkeypatch, "flashkda")
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    heads = 4
    lower_bound = -5.0
    lengths = [[300, 77], [100, 277], [200, 177]]
    slots = [[0, 1], [2, 0], [1, 2]]
    names = ("q", "k", "v", "g", "beta", "cu_seqlens", "A_log", "dt_bias")

    def make_pool(initial):
        if not declined:
            return initial.clone()
        # Offset by 32 bytes: FlashKDA needs a 64-byte aligned state.
        flat = torch.empty(initial.numel() + 16, dtype=initial.dtype,
                           device=initial.device)
        pool = flat[16:].view(initial.shape)
        pool.copy_(initial)
        return pool

    static = make_flashkda_inputs(lengths[0], heads)
    indices = torch.tensor(slots[0], device="xpu", dtype=torch.int32)
    # BF16 state, so the exact FP32 small-prefill path never applies.
    pool = make_pool(make_flashkda_state(3, heads, torch.bfloat16))
    out = torch.empty_like(static["v"])

    def run(inputs, idx, state, output):
        kda_prefill(
            inputs["q"], inputs["k"], inputs["v"], inputs["g"],
            inputs["beta"], inputs["cu_seqlens"], inputs["A_log"],
            inputs["dt_bias"], lower_bound=lower_bound, initial_state=state,
            state_indices=idx, out=output,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(static, indices, make_pool(pool), out)
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run(static, indices, pool, out)
    for step, (lens, slot) in enumerate(zip(lengths, slots)):
        fresh = make_flashkda_inputs(lens, heads, seed=7 + step)
        initial = make_flashkda_state(3, heads, torch.bfloat16, seed=11 + step)
        for name in names:
            static[name].copy_(fresh[name])
        indices.copy_(torch.tensor(slot, dtype=torch.int32))
        pool.copy_(initial)
        graph.replay()
        torch.xpu.synchronize()
        expected_pool = make_pool(initial)
        expected_out = torch.empty_like(out)
        run(fresh, indices.clone(), expected_pool, expected_out)
        assert torch.equal(out, expected_out), "replay != eager output"
        assert torch.equal(pool, expected_pool), "replay != eager state"


def test_kda_prefill_flashkda_backend_unknown_value_raises(monkeypatch):
    select_flashkda_backend(monkeypatch, FLASHKDA_FORMS[0])
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "nope")
    with pytest.raises(RuntimeError, match="DEEPKLOX_KDA_PREFILL_BACKEND"):
        run_flashkda_prefill(make_flashkda_inputs([16], 1), -5.0, torch.float32)


def _require_flashkda():
    if not (_C.kda_flashkda_built()
            and _C.is_xe3p(torch.xpu.current_device())):
        pytest.skip("needs an Xe3P device and a build with the FlashKDA kernels")


def _require_kda_conv():
    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")


@pytest.mark.parametrize("seq_lens", scoped(
    [[1], [2, 3, 17], [100, 1, 513, 64, 2], [0, 1, 0, 2, 40]],
    [[100, 1, 513, 64, 2]]))
@pytest.mark.parametrize("init", scoped([False, True, None], [True]))
@pytest.mark.parametrize("backend", scoped(
    ["flashkda", "flashkda_fused", "flashkda_decomp"], ["flashkda_fused"]))
@pytest.mark.parametrize("state_dtype", scoped(
    [torch.float32, torch.bfloat16], [torch.float32]))
# fp32 beta logits that bf16 cannot represent: the fused kernels load them as
# fp32, like plain FlashKDA.
@pytest.mark.parametrize("beta_dtype", scoped(
    [torch.bfloat16, torch.float32], [torch.bfloat16]))
@pytest.mark.parametrize("beta_layout", scoped(
    ["contiguous", "strided"], ["strided"]))
def test_kda_prefill_with_conv_matches_separate(seq_lens, init, backend,
                                           state_dtype, beta_dtype,
                                           beta_layout, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D, W = "xpu", 2, 128, 4
    B, N, hd = len(seq_lens), sum(seq_lens), H * D
    cu = torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(),
                      device=dev, dtype=torch.int32)
    # Fused qkv with padded rows: strided q/k/v views, like vLLM's GEMM out.
    qkv = torch.randn(N, 3 * hd + 64, device=dev,
                      dtype=torch.bfloat16)[:, :3 * hd]
    xs = [qkv[:, i * hd:(i + 1) * hd].contiguous() for i in range(3)]
    ws = [torch.randn(hd, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    wt = dk.causal_conv1d_prepare_weight(ws)
    slots = B + 3
    idx = torch.randperm(slots, device=dev)[:B].to(torch.int32)
    conv0 = torch.randn(slots, W - 1, 3 * hd, device=dev,
                        dtype=torch.bfloat16)
    hi = None if init is None else (
        (torch.rand(B, device=dev) < 0.5) if init else torch.zeros(
            B, device=dev, dtype=torch.bool))
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    # Row-strided beta: a column slice of the projection, as in vLLM.
    beta = (torch.rand(N, H + 6, device=dev, dtype=torch.bfloat16)
            if beta_dtype == torch.bfloat16
            else torch.randn(N, H + 6, device=dev) * 2)[:, 3:3 + H]
    if beta_layout == "contiguous":
        beta = beta.contiguous()
    A = torch.randn(H, device=dev, dtype=torch.float32)
    dt = torch.randn(H, D, device=dev, dtype=torch.float32)
    S0 = (torch.randn(slots, H, D, D, device=dev) * 0.1).to(state_dtype)

    conv_ref, S_ref = conv0.clone(), S0.clone()
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *ws, B, 0, 0, hi, cu, None, idx, None, None, None,
        None, N, conv_weight_tap_major=wt)]
    o_ref, _ = kda_prefill(q, k, v, g, beta.contiguous(), cu, A, dt,
                           lower_bound=-5.0, initial_state=S_ref,
                           state_indices=idx)

    conv, S = conv0.clone(), S0.clone()
    out = torch.zeros(N, H, D, device=dev, dtype=torch.bfloat16)
    o = dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx,
                            lower_bound=-5.0, out=out)
    assert o.data_ptr() == out.data_ptr()
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)
    for b, n in enumerate(seq_lens):
        if n == 0:
            torch.testing.assert_close(conv[idx[b]], conv0[idx[b]],
                                       rtol=0, atol=0)


def test_kda_prefill_with_conv_default_long_skips_bad_slots(monkeypatch):
    # Default backend, long enough to fuse; the conv pool is smaller than the
    # recurrent one and some slots fall outside one or both pools.
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    torch.manual_seed(0)
    dev, H, D, W = "xpu", 32, 128, 4
    seq_lens = [700, 1, 600, 300, 1000]
    B, N, hd = len(seq_lens), sum(seq_lens), H * D
    cu = torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(),
                      device=dev, dtype=torch.int32)
    qkv = torch.randn(N, 3 * hd + 64, device=dev,
                      dtype=torch.bfloat16)[:, :3 * hd]
    xs = [qkv[:, i * hd:(i + 1) * hd].contiguous() for i in range(3)]
    ws = [torch.randn(hd, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    wt = dk.causal_conv1d_prepare_weight(ws)
    # Slot 7 is inside the recurrent pool only; -2 is in neither.
    idx = torch.tensor([3, 7, 0, -2, 5], device=dev, dtype=torch.int32)
    kept = torch.tensor([3, -1, 0, -1, 5], device=dev, dtype=torch.int32)
    conv0 = torch.randn(6, W - 1, 3 * hd, device=dev, dtype=torch.bfloat16)
    hi = torch.rand(B, device=dev) < 0.5
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev, dtype=torch.float32)
    dt = torch.randn(H, D, device=dev, dtype=torch.float32)
    S0 = torch.randn(10, H, D, D, device=dev) * 0.1

    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda")
    conv_ref, S_ref = conv0.clone(), S0.clone()
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *ws, B, 0, 0, hi, cu, None, kept, None, None, None,
        None, N, conv_weight_tap_major=wt)]
    o_ref, _ = kda_prefill(q, k, v, g, beta, cu, A, dt, lower_bound=-5.0,
                           initial_state=S_ref, state_indices=kept)
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")

    # A call FlashKDA would decline leaves both pools untouched.
    conv, S = conv0.clone(), S0.clone()
    with pytest.raises(ValueError):
        dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, hi, S,
                                 idx, lower_bound=-6.0)
    assert torch.equal(conv, conv0) and torch.equal(S, S0)

    # Fused route, bit-exact against the conv + FlashKDA reference.
    o = dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, hi, S,
                                 idx, lower_bound=-5.0)
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(S[7], S0[7], rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)


def test_kda_prefill_with_conv_many_short_padded_conv_state(monkeypatch):
    # Many short sequences take the fused two-stage route; the conv-state pool
    # and tap-major weight carry extra channels past 3 * H * D.
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    # The fused route matches FlashKDA's two-stage kernels bit-for-bit, so
    # build the reference with them and run the op under test on the default
    # backend. Plain "flashkda" sends short batches to the streaming kernel.
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda_decomp")
    torch.manual_seed(0)
    dev, H, D, W, B, L, pad = "xpu", 8, 128, 4, 16, 16, 64
    N, hd = B * L, H * D
    cu = torch.arange(0, N + 1, L, device=dev, dtype=torch.int32)
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    ws = [torch.randn(hd, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    wt = dk.causal_conv1d_prepare_weight(ws)
    wt_pad = torch.cat([wt, torch.randn(W, pad, device=dev,
                                        dtype=wt.dtype)], 1)
    idx = torch.arange(B, device=dev, dtype=torch.int32)
    hi = torch.rand(B, device=dev) < 0.5
    conv0 = torch.randn(B, W - 1, 3 * hd + pad, device=dev,
                        dtype=torch.bfloat16)
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev, dtype=torch.float32)
    dt = torch.randn(H, D, device=dev, dtype=torch.float32)
    S0 = torch.randn(B, H, D, D, device=dev) * 0.1

    conv_ref, S_ref = conv0[:, :, :3 * hd].clone(), S0.clone()
    xs = [qkv[:, i * hd:(i + 1) * hd].contiguous() for i in range(3)]
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *ws, B, 0, 0, hi, cu, None, idx, None, None, None,
        None, N, conv_weight_tap_major=wt)]
    o_ref, _ = kda_prefill(q, k, v, g, beta, cu, A, dt, lower_bound=-5.0,
                           initial_state=S_ref, state_indices=idx)

    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")
    conv, S = conv0.clone(), S0.clone()
    o = dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt_pad, conv, hi,
                                 S, idx, lower_bound=-5.0)
    torch.testing.assert_close(o, o_ref, rtol=2e-8, atol=1e-3)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=1e-2)
    torch.testing.assert_close(conv[:, :, :3 * hd], conv_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv[:, :, 3 * hd:], conv0[:, :, 3 * hd:],
                               rtol=0, atol=0)


def test_kda_prefill_with_conv_rejects_bad_state_shape():
    import deepklox as dk
    from deepklox import _C

    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")
    dev, H, D, N = "xpu", 2, 128, 8
    hd = H * D
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16)
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=torch.bfloat16)
    conv0 = conv.clone()
    cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev)
    dt = torch.randn(H, D, device=dev)
    bad = torch.zeros(1, H, 64, D, device=dev)
    with pytest.raises((ValueError, RuntimeError)):
        dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, None, bad,
                            idx, lower_bound=-5.0)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)


def test_kda_prefill_with_conv_rejects_zero_heads():
    import deepklox as dk
    from deepklox import _C

    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")
    dev, D, N = "xpu", 128, 8
    qkv = torch.empty(N, 0, device=dev, dtype=torch.bfloat16)
    wt = torch.empty(4, 0, device=dev, dtype=torch.bfloat16)
    conv = torch.empty(1, 3, 0, device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = torch.empty(N, 0, D, device=dev, dtype=torch.bfloat16)
    beta = torch.empty(N, 0, device=dev, dtype=torch.bfloat16)
    A = torch.empty(0, device=dev)
    dt = torch.empty(0, D, device=dev)
    state = torch.empty(1, 0, D, D, device=dev)
    with pytest.raises(ValueError, match="H must be >= 1"):
        dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, None,
                                 state, idx, lower_bound=-5.0)


# "a_log" with N = 8 takes the unfused route; "weight" is a non-contiguous
# [4, 3*H*D] view.
@pytest.mark.parametrize("bad_input,N", [("state", 2048), ("weight", 2048),
                                         ("a_log", 8)])
@pytest.mark.parametrize("backend", ["flashkda", "flashkda_fused"])
def test_kda_prefill_with_conv_rejects_bad_dtype_before_writing(
        backend, bad_input, N, monkeypatch):
    import deepklox as dk
    from deepklox import _C

    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    dev, H, D = "xpu", 2, 128
    hd = H * D
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16)
    if bad_input == "weight":
        wt = torch.randn(3 * hd, 4, device=dev, dtype=torch.bfloat16).t()
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=torch.bfloat16)
    conv0 = conv.clone()
    cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev,
                    dtype=torch.float64 if bad_input == "a_log" else None)
    dt = torch.randn(H, D, device=dev)
    state = torch.zeros(1, H, D, D, device=dev,
                        dtype=torch.float64 if bad_input == "state" else None)
    with pytest.raises(ValueError):
        dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, None,
                                 state, idx, lower_bound=-5.0)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)


def _offset_view(shape, dtype, dev="xpu"):
    # A contiguous view starting one element into its allocation.
    n = 1
    for x in shape:
        n *= x
    return torch.randn(n + 1, device=dev, dtype=dtype)[1:].view(shape)


# Inputs FlashKDA (or K1) declines only after the conv has run: each must be
# rejected before conv_state changes. N = 8 takes the unfused route unless
# the backend forces fusion.
@pytest.mark.parametrize("bad_input", [
    "lower_bound", "lower_bound_fp32", "state_layout", "g_offset",
    "dt_offset", "out_offset", "weight_offset", "qkv_pitch", "qkv_pitch_int"
])
@pytest.mark.parametrize("backend", ["default", "flashkda", "flashkda_fused"])
def test_kda_prefill_with_conv_rejects_flashkda_input_before_writing(
        backend, bad_input, monkeypatch):
    import deepklox as dk
    from deepklox import _C

    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")
    fused_only = ("weight_offset", "qkv_pitch", "qkv_pitch_int")
    if backend == "default" and not bad_input.startswith(
            ("state_layout", "lower_bound")) or (
            backend == "flashkda" and bad_input in fused_only):
        pytest.skip("the unfused route accepts this input")
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    dev, H, D, N = "xpu", 2, 128, 8
    hd = H * D
    bf = torch.bfloat16
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=bf)
    if bad_input.startswith("qkv_pitch"):
        pitch = 2**23 + 128 if bad_input == "qkv_pitch" else 2**31 + 128
        qkv = torch.randn(3 * hd, device=dev, dtype=bf).as_strided(
            (1, 3 * hd), (pitch, 1))
        N = 1
    wt = (_offset_view((4, 3 * hd), bf) if bad_input == "weight_offset"
          else torch.randn(4, 3 * hd, device=dev, dtype=bf))
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=bf)
    conv0 = conv.clone()
    cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = (_offset_view((N, H, D), bf) if bad_input == "g_offset"
         else torch.randn(N, H, D, device=dev, dtype=bf))
    beta = torch.rand(N, H, device=dev, dtype=bf)
    A = torch.randn(H, device=dev)
    dt = (_offset_view((H, D), torch.float32) if bad_input == "dt_offset"
          else torch.randn(H, D, device=dev))
    out = (_offset_view((N, H, D), bf) if bad_input == "out_offset"
           else None)
    state = torch.zeros(1, H, D, D, device=dev)
    if bad_input == "state_layout":
        state = state.transpose(-1, -2)
    # -1e-50 rounds to -0.0 in fp32.
    lb = {"lower_bound": -6.0, "lower_bound_fp32": -1e-50}.get(bad_input, -5.0)
    with pytest.raises(ValueError):
        dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, None,
                                 state, idx, lower_bound=lb, out=out)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)


# A pitch below H * D (a stride-0 or 8 row of a single token), above the
# block-2D limit, or with H == 1 below the window width (D plus the row's
# offset in its 64-byte line).
@pytest.mark.parametrize("H, pitch", [(2, 0), (2, 8), (2, 2**23 + 128),
                                      (2, 2**31 + 128), (1, 144)])
def test_kda_prefill_with_conv_rejects_bad_pitch(H, pitch, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda_fused")
    dev, D = "xpu", 128
    hd = H * D
    bf = torch.bfloat16
    qkv = torch.randn(3 * hd, device=dev, dtype=bf).as_strided((1, 3 * hd),
                                                               (pitch, 1))
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=bf)
    conv0 = conv.clone()
    with pytest.raises(ValueError, match="pitch"):
        dk.kda_prefill_with_conv(
            qkv, torch.randn(1, H, D, device=dev, dtype=bf),
            torch.rand(1, H, device=dev, dtype=bf),
            torch.tensor([0, 1], device=dev, dtype=torch.int32),
            torch.randn(H, device=dev), torch.randn(H, D, device=dev),
            torch.randn(4, 3 * hd, device=dev, dtype=bf), conv, None,
            torch.zeros(1, H, D, D, device=dev),
            torch.zeros(1, device=dev, dtype=torch.int32), lower_bound=-5.0)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)


# causal_conv1d_varlen needs 64-byte aligned qkv and weight bases; both routes
# reject a misaligned view up front with ValueError.
@pytest.mark.parametrize("backend", ["default", "flashkda_fused"])
@pytest.mark.parametrize("what, offset", [("qkv", 1), ("qkv", 24),
                                          ("weight", 2), ("v_weight", 2)])
def test_kda_prefill_with_conv_rejects_unaligned(backend, what, offset,
                                                 monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    dev, H, D, T = "xpu", 2, 128, 4
    hd = H * D
    bf = torch.bfloat16

    def make(key, rows, cols):
        skip = offset if what == key else 0
        flat = torch.randn(skip + rows * cols, device=dev, dtype=bf)
        return flat[skip:].view(rows, cols)

    qkv = make("qkv", T, 3 * hd)
    weight = make("weight", 4, 3 * hd)
    v_weight = make("v_weight", 4, hd)
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=bf)
    conv0 = conv.clone()
    state = torch.zeros(1, H, D, D, device=dev)
    with pytest.raises(ValueError, match="64-byte aligned"):
        dk.kda_prefill_with_conv(
            qkv, torch.randn(T, H, D, device=dev, dtype=bf),
            torch.rand(T, H, device=dev, dtype=bf),
            torch.tensor([0, T], device=dev, dtype=torch.int32),
            torch.randn(H, device=dev), torch.randn(H, D, device=dev),
            weight, conv, None, state,
            torch.zeros(1, device=dev, dtype=torch.int32), lower_bound=-5.0,
            v_conv_weight_tap_major=v_weight)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)
    assert not state.any()


# A single-slot pool skips the slot/tap overlap bound, so the tap stride
# needs its own limit before the conv kernels narrow it.
@pytest.mark.parametrize("backend", ["default", "flashkda_fused"])
def test_kda_prefill_with_conv_rejects_wide_tap_stride(backend, monkeypatch):
    _require_kda_conv()
    if backend != "default":
        _require_flashkda()
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    c = _conv_case([16], H=8)
    width = c["conv"].shape[-1]
    tap = 2**23
    buf = torch.zeros(2 * tap + width, device="xpu", dtype=torch.bfloat16)
    conv = buf.as_strided((1, 3, width), (32, tap, 1))
    with pytest.raises(ValueError, match="tap pitch"):
        _run_with_conv(c, conv, c["S"])
    assert not buf.any()


# Slots past INT32_MAX are dropped even when the pool bound admits them.
def test_kda_mask_state_indices_wide_slots():
    if not _C.is_xe3p(torch.xpu.current_device()):
        pytest.skip("needs an Xe3P device")
    idx = torch.tensor([2**32 + 1, 1, -1, 2**31 - 1, 2**31], device="xpu")
    masked = _C.kda_mask_state_indices(idx, 2**32 + 2)
    assert masked.dtype == torch.int32
    assert masked.tolist() == [-1, 1, -1, 2**31 - 1, -1]


# The two-stage workspace grows with T and is checked before the conv runs.
def test_kda_prefill_with_conv_rejects_large_workspace(monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda_decomp")
    dev, B, T, H, D = "xpu", 2, 160000, 16, 128
    hd = H * D
    bf = torch.bfloat16
    conv = torch.randn(B, 3, 3 * hd, device=dev, dtype=bf)
    conv0 = conv.clone()
    with pytest.raises(ValueError, match="workspace"):
        dk.kda_prefill_with_conv(
            torch.empty(T, 3 * hd, device=dev, dtype=bf),
            torch.empty(T, H, D, device=dev, dtype=bf),
            torch.empty(T, H, device=dev, dtype=bf),
            torch.tensor([0, T // 2, T], device=dev, dtype=torch.int32),
            torch.zeros(H, device=dev), torch.zeros(H, D, device=dev),
            torch.randn(4, 3 * hd, device=dev, dtype=bf), conv, None,
            torch.zeros(B, H, D, D, device=dev),
            torch.arange(B, device=dev, dtype=torch.int32), lower_bound=-5.0)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)


def _conv_case(seq_lens, H=2, slots=None, dev="xpu", D=128):
    import deepklox as dk

    W, hd = 4, H * D
    B, N = len(seq_lens), sum(seq_lens)
    slots = slots or B
    ws = [torch.randn(hd, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    return dict(
        qkv=torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16),
        g=torch.randn(N, H, D, device=dev, dtype=torch.bfloat16),
        beta=torch.rand(N, H, device=dev, dtype=torch.bfloat16),
        cu=torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(),
                        device=dev, dtype=torch.int32),
        A=torch.randn(H, device=dev), dt=torch.randn(H, D, device=dev),
        ws=ws, wt=dk.causal_conv1d_prepare_weight(ws),
        conv=torch.randn(slots, W - 1, 3 * hd, device=dev,
                         dtype=torch.bfloat16),
        hi=torch.rand(B, device=dev) < 0.5,
        S=torch.randn(slots, H, D, D, device=dev) * 0.1,
        idx=torch.arange(B, device=dev, dtype=torch.int32),
    )


def _run_with_conv(c, conv, S, out=None):
    import deepklox as dk

    return dk.kda_prefill_with_conv(c["qkv"], c["g"], c["beta"], c["cu"],
                                    c["A"], c["dt"], c["wt"], conv, c["hi"],
                                    S, c["idx"], lower_bound=-5.0, out=out)


# Rejected before either route touches conv_state: int64 cu_seqlens,
# non-integer slots, a state pool whose slots overlap (expanded from one
# slot), a conv pool whose taps or slots overlap (also through a tap's
# padding), a head dim KDA does not support, H * D not a multiple of the
# conv's 32-channel blocks, a FlashKDA backend for a shape FlashKDA declines,
# an output that overlaps any other tensor, a pool that overlaps an input,
# and a conv pool inside the state pool.
# The fused case (16 sequences x 8 heads of 16 tokens) takes the fused route
# by shape, so its FlashKDA-decline case reaches the fused-route check.
@pytest.mark.parametrize("seq_lens", [[16], [16] * 16], ids=["unfused",
                                                             "fused"])
@pytest.mark.parametrize("bad", [
    "int64_cu", "float_indices", "expanded_pool", "conv_taps_overlap",
    "conv_slots_overlap", "conv_padded_taps_overlap", "conv_tap_unaligned",
    "conv_slot_unaligned", "conv_base_unaligned", "head_dim",
    "channels_not_32", "flashkda_declines",
    "out_overlaps_qkv", "out_overlaps_conv", "out_overlaps_state",
    "out_overlaps_g", "out_overlaps_beta", "out_overlaps_weight",
    "state_overlaps_g", "conv_in_state"
])
def test_kda_prefill_with_conv_rejects_before_writing(seq_lens, bad,
                                                      monkeypatch):
    _require_kda_conv()
    torch.manual_seed(0)
    D = {"head_dim": 512, "channels_not_32": 2,
         "flashkda_declines": 64}.get(bad, 128)
    c = _conv_case(seq_lens, H=8, slots=len(seq_lens) + 1, D=D)
    conv, S = c["conv"], c["S"]
    if bad == "int64_cu":
        c["cu"] = c["cu"].long()
    elif bad == "float_indices":
        c["idx"] = c["idx"].float()
    elif bad == "expanded_pool":
        S = S[:1].expand(S.shape)
    elif bad == "conv_padded_taps_overlap":
        # Rows padded by 32 channels past the tap stride: each tap's padding
        # is the next tap's first live channels.
        slots, taps, width = conv.shape
        slot = taps * width + 64
        conv = torch.randn(slots * slot, device=conv.device,
                           dtype=conv.dtype).as_strided(
                               (slots, taps, width + 32), (slot, width, 1))
    elif bad in ("conv_tap_unaligned", "conv_slot_unaligned",
                 "conv_base_unaligned"):
        # Padded rows the conv cannot read: a tap pitch of 3 H D + 1
        # elements, a slot pitch of 3 (3 H D + 8) elements, or a base 16
        # bytes into a 64-byte line.
        slots, taps, width = conv.shape
        pad, off = {"conv_tap_unaligned": (1, 0), "conv_slot_unaligned": (8, 0),
                    "conv_base_unaligned": (0, 8)}[bad]
        buf = torch.randn(off + slots * taps * (width + pad), device=conv.device,
                          dtype=conv.dtype)
        conv = buf[off:].view(slots, taps, width + pad)[:, :, :width]
    elif bad.startswith("conv_"):
        slots, taps, width = conv.shape
        tap, slot = ((width // 2, taps * width) if bad == "conv_taps_overlap"
                     else (width, width))
        conv = conv.as_strided((slots, taps, width), (slot, tap, 1))
    elif bad == "flashkda_declines":
        # FlashKDA needs D = 128; a selected FlashKDA backend never falls
        # back to the other kernels.
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "flashkda")
    out = None
    N, H = c["g"].shape[:2]
    if bad == "out_overlaps_qkv":
        out = c["qkv"].view(-1)[:N * H * D].view(N, H, D)
    elif bad == "out_overlaps_conv":
        # out ends one row into conv_state.
        n = N * H * D
        buf = torch.empty(n - D + conv.numel(), device=conv.device,
                          dtype=conv.dtype)
        out = buf[:n].view(N, H, D)
        conv = buf[n - D:].view(conv.shape).copy_(conv)
    elif bad == "out_overlaps_state":
        out = S.view(-1).view(torch.bfloat16)[:N * H * D].view(N, H, D)
    elif bad == "out_overlaps_g":
        out = c["g"]
    elif bad in ("out_overlaps_beta", "out_overlaps_weight"):
        key = "beta" if bad == "out_overlaps_beta" else "wt"
        out = torch.empty(N, H, D, device=conv.device, dtype=torch.bfloat16)
        x = c[key]
        c[key] = out.view(-1).view(x.dtype)[:x.numel()].view(x.shape)
        c[key].copy_(x)
    elif bad == "state_overlaps_g":
        g = c["g"]
        c["g"] = S.view(-1).view(g.dtype)[:g.numel()].view(g.shape).copy_(g)
    elif bad == "conv_in_state":
        conv = S.view(-1).view(conv.dtype)[:conv.numel()].view(
            conv.shape).copy_(conv)
    pool0, state0 = conv.clone(), S.clone()
    with pytest.raises(ValueError):
        _run_with_conv(c, conv, S, out)
    torch.testing.assert_close(conv, pool0, rtol=0, atol=0)
    torch.testing.assert_close(S, state0, rtol=0, atol=0)


# conv_state and initial_state as interleaved views of one cache page per
# slot: disjoint pages match separate pools, and a conv row reaching 64 bytes
# into its slot's state is rejected before either pool is written. With the
# backend unset, 16 sequences x 8 heads of 16 tokens take the fused
# two-stage route; one sequence runs unfused.
@pytest.mark.parametrize("seq_lens", [[16], [16] * 16], ids=["unfused",
                                                             "fused"])
@pytest.mark.parametrize("overlap", [False, True])
def test_kda_prefill_with_conv_interleaved_pools(seq_lens, overlap,
                                                 monkeypatch):
    _require_kda_conv()
    if len(seq_lens) > 1:
        _require_flashkda()
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    torch.manual_seed(0)
    c = _conv_case(seq_lens, H=8, slots=len(seq_lens) + 1)
    conv0, S0 = c["conv"], c["S"]
    slots, taps, width = conv0.shape
    state_bytes = S0[0].numel() * S0.element_size()
    page = state_bytes + conv0[0].numel() * conv0.element_size()
    buf = torch.zeros(slots * page // 2, device="xpu", dtype=torch.bfloat16)
    S = buf.view(torch.float32).as_strided(S0.shape,
                                           (page // 4, *S0.stride()[1:]))
    off = (state_bytes - (64 if overlap else 0)) // 2
    conv = buf.as_strided(conv0.shape, (page // 2, width, 1), off)
    S.copy_(S0)
    conv.copy_(conv0)
    if overlap:
        before = buf.clone()
        with pytest.raises(ValueError, match="must not overlap"):
            _run_with_conv(c, conv, S)
        # Bitwise: the fp32 state halves can decode as bf16 NaN.
        assert torch.equal(buf.view(torch.int16), before.view(torch.int16))
        return
    conv_ref, S_ref = conv0.clone(), S0.clone()
    out_ref = _run_with_conv(c, conv_ref, S_ref)
    out, kernels = run_with_kernel_names(_run_with_conv, c, conv, S)
    # Only the fused route commits the q/k conv state in its own kernel.
    fused = any("KdaConvStateCommitKernel" in k for k in kernels)
    assert fused == (len(seq_lens) > 1), kernels
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)


def _with_conv_torch_tolerance(flashkda):
    """(output, state) tolerances of kda_prefill_with_conv against the
    plain-torch reference, which takes the same bf16 conv output (q / k / v
    rounded to bf16 as the kernels see them) and runs the recurrence in fp32.

    - Default route on these small fp32-state prefills (T * H <= 4096):
      kda_prefill's exact fp32 recurrence. The output only adds its bf16
      rounding, at most half an ulp: rtol = 2^-8 (one ulp), with
      atol = 1e-4 for outputs near zero. The fp32 state accumulates over
      at most 40 tokens of 128-key products: rtol = 1e-3, atol = 5e-4.
    - FlashKDA (fused two-stage / persistent): the chunked GEMMs take bf16
      operands (8 mantissa bits, fp32 accumulation over 128 keys and a
      16-token tile), so errors grow to a few bf16 ulps of the output:
      output rtol = 2^-8, atol = 1e-3; state rtol = atol = 1e-2.
    """
    if flashkda:
        return dict(rtol=2**-8, atol=1e-3), dict(rtol=1e-2, atol=1e-2)
    return dict(rtol=2**-8, atol=1e-4), dict(rtol=1e-3, atol=5e-4)


# FlashKDA and kda_prefill index the recurrent pool with int32, so a larger
# pool (an expanded view here) is rejected before the conv writes anything.
def test_kda_prefill_with_conv_rejects_int32_state_pool():
    _require_kda_conv()
    torch.manual_seed(0)
    c = _conv_case([16], H=8, slots=2)
    conv, S = c["conv"], c["S"]
    big = S[:1].expand(2**31, *S.shape[1:])
    conv0, S0 = conv.clone(), S.clone()
    with pytest.raises(ValueError, match="INT32_MAX"):
        _run_with_conv(c, conv, big)
    torch.testing.assert_close(conv, conv0, rtol=0, atol=0)
    torch.testing.assert_close(S, S0, rtol=0, atol=0)


# Pools with unequal slot pitches that interleave without touching: one fp32
# state slot per 67,840-byte page and a conv slot in the last 2,304 bytes of
# every other page. They match separate pools on both routes. Moved 64 bytes
# into the state slots, the conv slots overlap them and are rejected before
# either pool is written.
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint",
                                                        "overlap"])
@pytest.mark.parametrize("seq_lens", [[16], [16] * 128], ids=["unfused",
                                                              "fused"])
def test_kda_prefill_with_conv_unequal_pitch_pools(seq_lens, overlap,
                                                   monkeypatch):
    _require_kda_conv()
    if len(seq_lens) > 1:
        _require_flashkda()
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    torch.manual_seed(0)
    B = len(seq_lens)
    c = _conv_case(seq_lens, H=1, slots=B + 1)
    conv0, S0 = c["conv"], c["S"]
    slots, taps, width = conv0.shape
    state_bytes = S0[0].numel() * S0.element_size()
    conv_bytes = conv0[0].numel() * conv0.element_size()
    page = state_bytes + conv_bytes
    buf = torch.zeros(2 * slots * page // 4, device="xpu")
    S = buf.as_strided((2 * slots, *S0.shape[1:]), (page // 4, *S0.stride()[1:]))
    conv = buf.view(torch.bfloat16).as_strided(
        conv0.shape, (2 * page // 2, width, 1),
        (state_bytes - 64 * overlap) // 2)
    S[:slots].copy_(S0)
    conv.copy_(conv0)
    if overlap:
        before = buf.clone()
        with pytest.raises(ValueError, match="must not overlap"):
            _run_with_conv(c, conv, S)
        assert torch.equal(buf, before)
        return
    conv_ref, S_ref = conv0.clone(), S0.clone()
    out_ref = _run_with_conv(c, conv_ref, S_ref)
    out = _run_with_conv(c, conv, S)
    torch.testing.assert_close(out, out_ref, rtol=0, atol=0)
    torch.testing.assert_close(S[:slots], S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)


# Checked against plain torch (conv1d taps + SiLU, then kda_reference)
# rather than the kernels the routes call. The fused cases pin their backend
# (two-stage and persistent conv kernels); the others take the default route
# (kda_prefill's exact fp32 recurrence for these small fp32-state prefills).
@pytest.mark.parametrize("seq_lens,backend", [
    ([16], None),
    ([16] * 16, "flashkda_decomp"),
    ([16, 16, 16, 16, 40], "flashkda_fused"),
    ([5, 0, 40, 1], None),
], ids=["unfused", "two_stage", "persistent", "ragged"])
def test_kda_prefill_with_conv_matches_torch_reference(seq_lens, backend,
                                                       monkeypatch):
    _require_kda_conv()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        _require_flashkda()
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    W = 4
    c = _conv_case(seq_lens, H=8, slots=len(seq_lens) + 2)
    B, (N, H, D) = len(seq_lens), c["g"].shape
    c["idx"] = torch.randperm(B + 2, device="xpu")[:B].to(torch.int32)
    conv, S = c["conv"].clone(), c["S"].clone()
    out = _run_with_conv(c, conv, S)

    x = c["qkv"].float()
    w = torch.cat(c["ws"]).float()
    conv_ref = c["conv"].float()
    y = torch.empty_like(x)
    offsets, slots = c["cu"].tolist(), c["idx"].tolist()
    for b, (begin, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        hist = (conv_ref[slots[b]] if c["hi"][b] else
                torch.zeros(W - 1, x.size(1), device=x.device))
        xx = torch.cat([hist, x[begin:end]])
        acc = sum(xx[j:j + end - begin] * w[:, j] for j in range(W))
        y[begin:end] = F.silu(acc)
        if end > begin:
            conv_ref[slots[b]] = xx[-(W - 1):]
    q, k, v = y.bfloat16().view(N, 3, H, D).unbind(1)
    o_ref, S_seq = kda_reference(q, k, v, c["g"], c["beta"], c["cu"], c["A"],
                                 c["dt"], c["S"][c["idx"].long()], -5.0)
    S_ref = c["S"].clone()
    S_ref[c["idx"].long()] = S_seq

    out_tol, state_tol = _with_conv_torch_tolerance(backend is not None)
    torch.testing.assert_close(out, o_ref, **out_tol)
    torch.testing.assert_close(S, S_ref, **state_tol)
    torch.testing.assert_close(conv, conv_ref.bfloat16(), rtol=0, atol=0)


# The generic recurrence (D = 64, or a small D = 128 prefill with an fp32
# state) reads fp32 beta logits without rounding them to bf16.
@pytest.mark.parametrize("head_dim", [64, 128])
def test_kda_prefill_generic_keeps_fp32_beta(head_dim, monkeypatch):
    # A FlashKDA backend or a forced fast prefill would skip the generic
    # recurrence.
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "default")
    monkeypatch.delenv("DEEPKLOX_KDA_FORCE_FAST_PREFILL", raising=False)
    tokens, heads = 24, 4
    q, k, v, g, _, A_log, dt_bias = make_inputs(tokens, heads, head_dim)
    beta = torch.randn(tokens, heads, device="xpu") * 4
    cu_seqlens = torch.tensor([0, 10, tokens], device="xpu",
                              dtype=torch.int32)
    S0 = torch.randn(2, heads, head_dim, head_dim, device="xpu") * 0.05
    _, S_ref = kda_reference(q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                             S0, -5.0)
    _, S = kda_prefill(q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                       lower_bound=-5.0, initial_state=S0.clone())
    _, S_bf16 = kda_prefill(q, k, v, g, beta.bfloat16(), cu_seqlens, A_log,
                            dt_bias, lower_bound=-5.0,
                            initial_state=S0.clone())
    torch.testing.assert_close(S, S_ref, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(S_bf16, S_ref, rtol=1e-4, atol=1e-5)


# The generic decode kernel (D != 128) reads fp32 beta the same way.
def test_kda_decode_generic_keeps_fp32_beta():
    batch, heads, head_dim = 4, 4, 64
    q, k, v, g, _, A_log, dt_bias = make_inputs(batch, heads, head_dim)
    beta = torch.randn(batch, heads, device="xpu") * 4
    state0 = torch.randn(batch, heads, head_dim, head_dim, device="xpu") * 0.05
    indices = torch.arange(batch, device="xpu", dtype=torch.int32)
    cu_seqlens = torch.arange(batch + 1, device="xpu", dtype=torch.int32)
    _, S_ref = kda_reference(q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                             state0, -5.0)
    S, S_bf16 = state0.clone(), state0.clone()
    kda_decode(q, k, v, g, beta, S, indices, A_log, dt_bias, lower_bound=-5.0)
    kda_decode(q, k, v, g, beta.bfloat16(), S_bf16, indices, A_log, dt_bias,
               lower_bound=-5.0)
    torch.testing.assert_close(S, S_ref, rtol=1e-4, atol=1e-5)
    assert not torch.allclose(S_bf16, S_ref, rtol=1e-4, atol=1e-5)


# With the backend unset, a call that takes the fused route by shape but that
# FlashKDA declines (here D = 64) runs the conv and kda_prefill instead;
# "default" never runs FlashKDA, so it takes that route directly.
@pytest.mark.parametrize("backend", [None, "default"], ids=["unset", "default"])
def test_kda_prefill_with_conv_default_falls_back(backend, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    seq_lens = [16] * 16
    c = _conv_case(seq_lens, H=8, slots=len(seq_lens) + 1, D=64)
    N, hd = c["qkv"].shape[0], c["qkv"].shape[1] // 3
    H, D = c["g"].shape[1:]
    conv_ref, S_ref = c["conv"].clone(), c["S"].clone()
    xs = [c["qkv"][:, i * hd:(i + 1) * hd].contiguous() for i in range(3)]
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *c["ws"], len(seq_lens), 0, 0, c["hi"], c["cu"],
        None, c["idx"], None, None, None, None, N,
        conv_weight_tap_major=c["wt"])]
    o_ref, _ = kda_prefill(q, k, v, c["g"], c["beta"], c["cu"], c["A"],
                           c["dt"], lower_bound=-5.0, initial_state=S_ref,
                           state_indices=c["idx"])
    conv, S = c["conv"].clone(), c["S"].clone()
    o = _run_with_conv(c, conv, S)
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)


# The default backend's route by shape (conv_fuse_route): the fused route
# commits the q/k conv state with its own kernel and runs the persistent or
# the two-stage FlashKDA kernels; the unfused one does neither.
@pytest.mark.parametrize("H,B,T,route", [
    (64, 1, 512, "persistent"),
    (32, 1, 2048, "persistent"),
    (16, 2, 1024, "unfused"),
    (8, 64, 256, "persistent"),
    (8, 16, 64, "two_stage"),
    (16, 160, 64, "two_stage"),
    (32, 80, 64, "unfused"),
    (8, 8, 64, "unfused"),
    (8, 2, 1024, "unfused"),
    (16, 16, 384, "unfused"),
])
def test_kda_prefill_with_conv_default_route(H, B, T, route, monkeypatch):
    _require_kda_conv()
    _require_flashkda()
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    c = _conv_case([T] * B, H=H)
    _, kernels = run_with_kernel_names(_run_with_conv, c, c["conv"].clone(),
                                       c["S"].clone())
    # (kernel, index of its FusedConv template argument)
    fused = {
        "persistent": ("FlashKdaFusedPersistentKernel<", 2),
        "two_stage": ("FlashKdaK1Kernel<", 4),
    }
    ran = {
        r for r, (name, i) in fused.items() for k in kernels
        if name in k and k.split(name, 1)[1].split(", ")[i].startswith("true")
    }
    committed = any("KdaConvStateCommitKernel" in k for k in kernels)
    if route == "unfused":
        assert not committed and not ran, kernels
    else:
        assert committed and ran == {route}, kernels


# DEEPKLOX_KDA_PREFILL_BACKEND=default never runs FlashKDA, so a shape that
# fuses with the backend unset runs the conv and the default dispatch.
def test_kda_prefill_with_conv_default_backend_never_fuses(monkeypatch):
    _require_kda_conv()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", "default")
    c = _conv_case([512], H=64)
    _, kernels = run_with_kernel_names(_run_with_conv, c, c["conv"].clone(),
                                       c["S"].clone())
    assert not any("FlashKda" in k or "KdaConvStateCommit" in k
                   for k in kernels), kernels


# Capture once per route (unfused, persistent fused, two-stage fused) and
# replay with new sequence boundaries and fresh history in the same buffers.
@pytest.mark.parametrize("backend,seq_lens", [
    ("flashkda", [300, 212]),
    ("flashkda_fused", [300, 212]),
    ("flashkda_decomp", [300, 212]),
    (None, [16] * 16),
], ids=["unfused", "fused", "decomp", "two_stage"])
def test_kda_prefill_with_conv_graph_replay(backend, seq_lens, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    if not hasattr(torch.xpu, "XPUGraph"):
        pytest.skip("torch.xpu.XPUGraph unavailable")
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    H = 8 if backend is None else 2
    c = _conv_case(seq_lens, H=H)
    N, B = sum(seq_lens), len(seq_lens)
    conv, S = c["conv"].clone(), c["S"].clone()
    out = torch.empty(N, H, 128, device="xpu", dtype=torch.bfloat16)
    _run_with_conv(c, conv, S, out)
    torch.xpu.synchronize()
    graph = torch.xpu.XPUGraph()
    # Host-side scalars must stay on the CPU under an XPU default device.
    torch.set_default_device("xpu")
    try:
        with torch.xpu.graph(graph):
            _run_with_conv(c, conv, S, out)
    finally:
        torch.set_default_device(None)
    for step in range(3):
        cuts = sorted(torch.randint(0, N + 1, (B - 1, )).tolist())
        c["cu"].copy_(torch.tensor([0] + cuts + [N], dtype=torch.int32))
        c["hi"].copy_(torch.rand(B, device="xpu") < 0.5)
        conv0 = torch.randn_like(conv)
        S0 = torch.randn_like(S) * 0.1
        conv.copy_(conv0)
        S.copy_(S0)
        graph.replay()
        torch.xpu.synchronize()
        # Reference: the separate conv + kda_prefill ops.
        conv_ref, S_ref = conv0.clone(), S0.clone()
        xs = [c["qkv"][:, i * H * 128:(i + 1) * H * 128].contiguous()
              for i in range(3)]
        q, k, v = [y.view(N, H, 128) for y in dk.kda_causal_conv1d(
            *xs, conv_ref, *c["ws"], B, 0, 0, c["hi"], c["cu"], None,
            c["idx"], None, None, None, None, N,
            conv_weight_tap_major=c["wt"])]
        # Plain "flashkda" sends short batches to the streaming kernel, so
        # the two-stage case takes its reference from the decomp kernels.
        with monkeypatch.context() as m:
            m.setenv("DEEPKLOX_KDA_PREFILL_BACKEND",
                     "flashkda" if backend else "flashkda_decomp")
            o_ref, _ = kda_prefill(q, k, v, c["g"], c["beta"], c["cu"],
                                   c["A"], c["dt"], lower_bound=-5.0,
                                   initial_state=S_ref,
                                   state_indices=c["idx"])
        if backend is not None:
            torch.testing.assert_close(out, o_ref, rtol=0, atol=0)
            torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
        else:
            torch.testing.assert_close(out, o_ref, rtol=2e-8, atol=1e-3)
            torch.testing.assert_close(S, S_ref, rtol=0, atol=1e-2)
        torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("backend", ["flashkda_fused", "flashkda_decomp"])
def test_kda_prefill_with_conv_skips_invalid_slots(backend, idx_dtype,
                                                   monkeypatch):
    # Padding (-1) and out-of-pool slots must leave both pools untouched and
    # must not change the other sequences.
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D, slots = "xpu", 2, 128, 3
    hd = H * D
    seq_lens = [40, 17, 64, 9]
    N = sum(seq_lens)
    cu = torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(),
                      device=dev, dtype=torch.int32)
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16) * 0.3
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev)
    dt = torch.randn(H, D, device=dev)
    hi = torch.ones(len(seq_lens), device=dev, dtype=torch.bool)
    # One extra conv slot so an out-of-pool recurrent slot still has a conv
    # row that must stay untouched.
    conv0 = torch.randn(slots + 1, 3, 3 * hd, device=dev, dtype=torch.bfloat16)
    S0 = torch.randn(slots, H, D, D, device=dev) * 0.1

    def run(slot_list):
        conv, S = conv0.clone(), S0.clone()
        idx = torch.tensor(slot_list, device=dev, dtype=idx_dtype)
        o = dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, hi, S,
                                     idx, lower_bound=-5.0)
        return o, conv, S

    o_ref, conv_ref, S_ref = run([0, 1, 2, -1])
    # An int64 slot that wraps to slot 1 when truncated to int32.
    far = 2**32 + 1 if idx_dtype == torch.int64 else slots
    o, conv, S = run([0, -1, 2, far])
    for b in (0, 2):
        rows = slice(int(cu[b]), int(cu[b + 1]))
        torch.testing.assert_close(o[rows], o_ref[rows], rtol=0, atol=0)
    torch.testing.assert_close(S[0], S_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(conv[0], conv_ref[0], rtol=0, atol=0)
    torch.testing.assert_close(S[1], S0[1], rtol=0, atol=0)
    torch.testing.assert_close(conv[1], conv0[1], rtol=0, atol=0)
    torch.testing.assert_close(conv[slots, :, :2 * hd],
                               conv0[slots, :, :2 * hd], rtol=0, atol=0)


# B * H = 2 keeps the unset backend on the unfused route (which always makes
# beta contiguous), so the forced fused backends exercise the in-place read
# and its layout check.
@pytest.mark.parametrize("backend", [None, "flashkda_fused", "flashkda_decomp"],
                         ids=["unset", "fused", "decomp"])
def test_kda_prefill_with_conv_strided_g_beta(backend, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        _require_flashkda()
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D = "xpu", 2, 128
    hd = H * D
    for N in (8, 2048):
        qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
        wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16) * 0.3
        cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
        idx = torch.zeros(1, device=dev, dtype=torch.int32)
        gb = torch.randn(N, H * D + H, device=dev, dtype=torch.bfloat16)
        g, beta = gb[:, :hd].view(N, H, D), gb[:, hd:]
        A = torch.randn(H, device=dev)
        dt = torch.randn(H, D, device=dev)
        bf = torch.randn(N, H + 3, device=dev)[:, :H]
        cases = (
            ((g, beta), (g.contiguous(), beta.contiguous())),
            # fp32 row-strided beta, read in place by the fused route.
            ((g, bf), (g, bf.contiguous())),
            # Column-major beta is made contiguous on every route.
            ((g, beta.t().contiguous().t()), (g, beta.contiguous())),
        )
        for case in cases:
            outs = []
            for gg, bb in case:
                conv = torch.zeros(1, 3, 3 * hd, device=dev,
                                   dtype=torch.bfloat16)
                S = torch.zeros(1, H, D, D, device=dev)
                o = dk.kda_prefill_with_conv(qkv, gg, bb, cu, A, dt, wt, conv,
                                             None, S, idx, lower_bound=-5.0)
                outs.append((o, conv, S))
            for a, b in zip(*outs):
                torch.testing.assert_close(a, b, rtol=0, atol=0)


# Native entry: the exact fp32 path never reads the checkpoint grid, so a
# direct _C call must reject partial checkpoint arguments before routing.
@pytest.mark.parametrize("partial", ["grid", "period"])
def test_kda_prefill_native_checkpoint_args_go_together(partial):
    from deepklox import _C
    q, k, v, g, beta, A_log, dt_bias = make_inputs(32, 1, 128)
    cu_seqlens = torch.tensor([0, 32], device="xpu", dtype=torch.int32)
    state = torch.zeros((1, 1, 128, 128), device="xpu")
    grid = torch.zeros(2, device="xpu", dtype=torch.int32)
    if partial == "grid":
        args, match = (None, grid, grid, 0), "go together"
    else:
        args, match = (None, None, None, 16), "needs checkpoint_state"
    with pytest.raises(RuntimeError, match=match):
        _C.kda_prefill(q, k, v, g, beta, cu_seqlens, A_log, dt_bias, -5.0,
                       None, state, None, True, None, *args)


# The checkpoint arguments are optional in the native binding, so a direct
# _C call written before they existed still works and matches the wrapper.
def test_kda_prefill_with_conv_native_without_checkpoint_args():
    import deepklox as dk
    from deepklox import _C

    _require_kda_conv()
    torch.manual_seed(0)
    dev, H, D, N = "xpu", 2, 128, 64
    hd = H * D
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16) * 0.3
    cu = torch.tensor([0, N], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.randn(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev)
    dt = torch.randn(H, D, device=dev)
    outs = []
    for native in (True, False):
        conv = torch.zeros(1, 3, 3 * hd, device=dev, dtype=torch.bfloat16)
        S = torch.zeros(1, H, D, D, device=dev)
        if native:
            o = _C.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv,
                                         None, S, idx, -5.0, None, None)
        else:
            o = dk.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv,
                                         None, S, idx, lower_bound=-5.0)
        outs.append((o, conv, S))
    for a, b in zip(*outs):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_kda_prefill_checkpoint_grid_rejects_int64(monkeypatch):
    with monkeypatch.context() as probe:
        select_flashkda_backend(probe, "flashkda")
    q, k, v, g, beta, A_log, dt_bias = make_inputs(16, 1, 128)
    cu_seqlens = torch.tensor([0, 16], device="xpu", dtype=torch.int32)
    checkpoint = torch.zeros((1, 1, 128, 128), device="xpu")
    with pytest.raises(RuntimeError, match="int32"):
        kda_prefill(
            q, k, v, g, beta, cu_seqlens, A_log, dt_bias, lower_bound=-5.0,
            initial_state=torch.zeros_like(checkpoint),
            checkpoint_state=checkpoint,
            checkpoint_cu_starts=torch.tensor([0, 1], device="xpu"),
            checkpoint_indices=torch.tensor([1 << 32], device="xpu"),
            checkpoint_every_n_tokens=16,
        )


def _grid_call(monkeypatch, checkpoint=None, cu_starts=None, indices=None,
               every=16, state_dtype=torch.float32, out=None, a_log=None,
               beta=None, cu_seqlens=None, pool=None):
    select_flashkda_backend(monkeypatch, "flashkda")
    q, k, v, g, beta_in, A_log, dt_bias = make_inputs(48, 1, 128)
    if a_log is not None:
        A_log = a_log
    if beta is None:
        beta = beta_in
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, 48], device="xpu", dtype=torch.int32)
    if pool is None:
        pool = torch.zeros((1, 1, 128, 128), device="xpu", dtype=state_dtype)
    if checkpoint is None:
        checkpoint = torch.full((2, 1, 128, 128), 7.0, device="xpu",
                                dtype=state_dtype)
    if cu_starts is None:
        cu_starts = torch.tensor([0, 3], device="xpu", dtype=torch.int32)
    if indices is None:
        indices = torch.tensor([0, -1, 1], device="xpu", dtype=torch.int32)
    kda_prefill(q, k, v, g, beta, cu_seqlens,
                A_log, dt_bias, lower_bound=-5.0, initial_state=pool,
                state_indices=torch.zeros(1, device="xpu", dtype=torch.int32),
                checkpoint_state=checkpoint, checkpoint_cu_starts=cu_starts,
                checkpoint_indices=indices, checkpoint_every_n_tokens=every,
                out=out)
    return checkpoint


# Caller grid entries outside the checkpoint rows, or past the sequence's
# span / the index vector, are skipped instead of written. Indices are a
# prefix view of a longer buffer: an entry read past the view would name a
# valid row (0) and overwrite it.
@pytest.mark.parametrize("cu_starts,indices,used", [
    ([0, 3], [2, -5, 2**31 - 1], 3),
    ([0, 1], [-1, 0, 1], 3),
    ([0, 3], [-1, -1, 0], 2),
    ([2**31 - 1, 2**31 - 1], [0, -1, 1], 3),
], ids=["row_out_of_range", "past_span", "past_indices", "extreme_start"])
def test_kda_prefill_checkpoint_grid_skips_bad_entries(cu_starts, indices,
                                                       used, monkeypatch):
    big = torch.tensor(indices, device="xpu", dtype=torch.int32)
    checkpoint = _grid_call(
        monkeypatch,
        cu_starts=torch.tensor(cu_starts, device="xpu", dtype=torch.int32),
        indices=big[:used])
    assert bool((checkpoint == 7.0).all())


def _xz(*shape, dtype=torch.float32):
    return torch.zeros(shape, device="xpu", dtype=dtype)


def _out_in_checkpoint():
    # out is a bfloat16 view of the second checkpoint row.
    checkpoint = _xz(2, 1, 128, 128, dtype=torch.bfloat16)
    return dict(checkpoint=checkpoint, state_dtype=torch.bfloat16,
                out=checkpoint[1].view(-1)[:48 * 128].view(48, 1, 128))


def _indices_in_checkpoint():
    # The checkpoint indices are an int32 view of the last checkpoint row.
    checkpoint = _xz(2, 1, 128, 128)
    return dict(checkpoint=checkpoint,
                indices=checkpoint.view(-1).view(torch.int32)[-3:])


def _a_log_in_checkpoint():
    # A_log is a view of the last checkpoint row.
    checkpoint = _xz(2, 1, 128, 128)
    return dict(checkpoint=checkpoint, a_log=checkpoint.view(-1)[-1:])


def _beta_in_checkpoint():
    # A bfloat16 beta (converted to an fp32 copy before FlashKDA) is a view
    # of the last checkpoint row.
    checkpoint = _xz(2, 1, 128, 128)
    return dict(checkpoint=checkpoint,
                beta=checkpoint.view(-1).view(torch.bfloat16)[-48:].view(
                    48, 1))


def _cu_seqlens_in_checkpoint():
    # An int64 cu_seqlens (converted to an int32 copy) is a view of the last
    # checkpoint row.
    checkpoint = _xz(2, 1, 128, 128)
    cu_seqlens = checkpoint.view(-1).view(torch.int64)[-2:]
    cu_seqlens.copy_(torch.tensor([0, 48]))
    return dict(checkpoint=checkpoint, cu_seqlens=cu_seqlens)


def _indices_in_out():
    # The checkpoint indices are an int32 view of out.
    out = _xz(48, 1, 128, dtype=torch.bfloat16)
    return dict(out=out, indices=out.view(-1).view(torch.int32)[:3])


def _cu_starts_in_pool():
    # The checkpoint starts are an int32 view of the state pool.
    pool = _xz(1, 1, 128, 128)
    cu_starts = pool.view(-1).view(torch.int32)[:2]
    cu_starts.copy_(torch.tensor([0, 3]))
    return dict(pool=pool, cu_starts=cu_starts)


# Each rejected grid argument raises natively (built on the device so views
# keep their strides).
@pytest.mark.parametrize("bad,match", [
    (lambda: dict(every=0), "positive multiple of 16"),
    (lambda: dict(every=24), "positive multiple of 16"),
    (lambda: dict(every=-16), "positive multiple of 16"),
    (lambda: dict(every=2**31), "fits in int32"),
    (lambda: dict(checkpoint=_xz(2, 2, 128, 128)), r"\[N, H, V, K\]"),
    (lambda: dict(checkpoint=_xz(2, 1, 128, 128, dtype=torch.bfloat16)),
     "typed like"),
    (lambda: dict(checkpoint=_xz(2, 1, 128, 256)[..., :128]), "contiguous"),
    (lambda: dict(checkpoint=_xz(1, 1, 128, 128).expand(2, 1, 128, 128)),
     "overlap"),
    (lambda: dict(checkpoint=_xz(2 * 128 * 128 + 1)[1:].view(
        2, 1, 128, 128)), "64-byte"),
    (lambda: dict(cu_starts=torch.tensor([0, 1, 3], device="xpu",
                                         dtype=torch.int32)), r"B \+ 1"),
    (lambda: dict(indices=torch.tensor([0, 1], device="xpu")), "int32"),
    (lambda: _out_in_checkpoint(), "must not overlap out"),
    (lambda: _indices_in_checkpoint(), "or the inputs"),
    (lambda: _a_log_in_checkpoint(), "or the inputs"),
    (lambda: _beta_in_checkpoint(), "or the inputs"),
    (lambda: _cu_seqlens_in_checkpoint(), "or the inputs"),
    (lambda: _indices_in_out(), "overlap out or the state pool"),
    (lambda: _cu_starts_in_pool(), "overlap out or the state pool"),
], ids=["every0", "every24", "every_neg", "every_wide", "state_shape",
        "state_dtype", "state_rows", "state_overlap", "state_align",
        "cu_starts_len", "indices_dtype", "out_overlap", "input_overlap",
        "a_log_overlap", "bf16_beta_overlap", "int64_cu_overlap",
        "grid_in_out", "grid_in_pool"])
def test_kda_prefill_checkpoint_grid_rejects_bad_args(bad, match,
                                                      monkeypatch):
    with pytest.raises(RuntimeError, match=match):
        _grid_call(monkeypatch, **bad())


def _select_checkpoint_backend(monkeypatch, backend):
    # "default": no backend selected; checkpoints still force FlashKDA.
    select_flashkda_backend(
        monkeypatch, "flashkda" if backend == "default" else backend)
    if backend == "default":
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND")


def _reference_grid_states(q, k, v, g, beta, A_log, dt_bias, bounds, every,
                           wanted, initial):
    """kda_reference state after ``j * every`` tokens of sequence ``b`` for
    every ``(b, j)`` in ``wanted``, in one pass per sequence; ``initial(b)``
    is the sequence's fp32 ``[1, H, D, D]`` start state."""
    states = {}
    for b in sorted({b for b, _ in wanted}):
        state, done = initial(b), 0
        for j in sorted(j for seq, j in wanted if seq == b):
            start, end = bounds[b] + done, bounds[b] + j * every
            _, state = kda_reference(
                q[start:end], k[start:end], v[start:end], g[start:end],
                beta[start:end],
                torch.tensor([0, end - start], device="xpu",
                             dtype=torch.int32),
                A_log, dt_bias, state, -5.0,
            )
            states[(b, j)], done = state, j * every
    return states


# With "default", the fp32 batch (T * H <= 4096) would take the exact fp32
# prefill without checkpoints.
@pytest.mark.parametrize("backend", scoped(
    ["default", "flashkda", "flashkda_fused", "flashkda_decomp"],
    ["flashkda_fused", "flashkda_decomp"]))
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_checkpoint_grid(state_dtype, backend, monkeypatch):
    # SGLang / FlashInfer layout: one entry per 32-token grid point.
    _select_checkpoint_backend(monkeypatch, backend)
    every = 32
    lengths = [64, 40, 150, 16, 1100]
    heads = 2
    q, k, v, g, beta, A_log, dt_bias = make_inputs(sum(lengths), heads, 128)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    cu_seqlens = torch.tensor(bounds, device="xpu", dtype=torch.int32)
    state_indices = torch.tensor([3, 0, 1, 2, 4], device="xpu",
                                 dtype=torch.int32)
    pool = torch.randn((5, heads, 128, 128), device="xpu",
                       dtype=state_dtype) * 0.05
    pool_before = pool.clone()
    expected_pool = pool.clone()
    expected_output, _ = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias, lower_bound=-5.0,
        initial_state=expected_pool, state_indices=state_indices,
    )
    # (sequence, grid point j >= 1) -> checkpoint row; others stay -1.
    wanted = {(0, 1): 0, (0, 2): 1, (2, 4): 2, (4, 34): 3}
    cu_starts = [0]
    for length in lengths:
        cu_starts.append(cu_starts[-1] + length // every)
    indices = [-1] * cu_starts[-1]
    for (b, j), row in wanted.items():
        indices[cu_starts[b] + j - 1] = row
    checkpoint = torch.full((5, heads, 128, 128), 7.0, device="xpu",
                            dtype=state_dtype)

    output, _ = kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias, lower_bound=-5.0,
        initial_state=pool, state_indices=state_indices,
        checkpoint_state=checkpoint,
        checkpoint_cu_starts=torch.tensor(cu_starts, device="xpu",
                                          dtype=torch.int32),
        checkpoint_indices=torch.tensor(indices, device="xpu",
                                        dtype=torch.int32),
        checkpoint_every_n_tokens=every,
    )

    tolerance = 2e-2 if state_dtype == torch.bfloat16 else 3e-3
    torch.testing.assert_close(output, expected_output, rtol=3e-2, atol=3e-2)
    torch.testing.assert_close(pool, expected_pool, rtol=tolerance,
                               atol=tolerance)
    assert bool((checkpoint[4] == 7.0).all())
    slots = state_indices.tolist()
    expected_states = _reference_grid_states(
        q, k, v, g, beta, A_log, dt_bias, bounds, every, wanted,
        lambda b: pool_before[slots[b]:slots[b] + 1].float())
    for (b, j), row in wanted.items():
        expected = expected_states[(b, j)]
        torch.testing.assert_close(checkpoint[row:row + 1],
                                   expected.to(state_dtype), rtol=tolerance,
                                   atol=tolerance)


# A captured call replays on replay-time activations, pool and grid
# indices, matching an eager run.
@pytest.mark.skipif(not hasattr(torch.xpu, "XPUGraph"),
                    reason="torch.xpu graph capture unavailable")
@pytest.mark.parametrize("backend", ["default", "flashkda_fused",
                                     "flashkda_decomp"])
def test_kda_prefill_checkpoint_grid_graph_replay(backend, monkeypatch):
    _select_checkpoint_backend(monkeypatch, backend)
    lengths, heads = [40, 23, 33], 2
    q, k, v, g, beta, A_log, dt_bias = make_inputs(sum(lengths), heads, 128)
    cu_seqlens = torch.tensor([0, 40, 63, 96], device="xpu",
                              dtype=torch.int32)
    state_indices = torch.tensor([2, 0, 1], device="xpu", dtype=torch.int32)
    init = torch.randn((3, heads, 128, 128), device="xpu") * 0.05
    pool = init.clone()
    # Grid points (every 16): two, one and two per sequence.
    cu_starts = torch.tensor([0, 2, 3, 5], device="xpu", dtype=torch.int32)
    indices = torch.tensor([0, 1, 2, 3, 4], device="xpu", dtype=torch.int32)
    checkpoint = torch.zeros((5, heads, 128, 128), device="xpu")
    out = torch.empty_like(v)

    def run():
        pool.copy_(init)
        kda_prefill(q, k, v, g, beta, cu_seqlens, A_log, dt_bias,
                    lower_bound=-5.0, initial_state=pool,
                    state_indices=state_indices, out=out,
                    checkpoint_state=checkpoint,
                    checkpoint_cu_starts=cu_starts,
                    checkpoint_indices=indices, checkpoint_every_n_tokens=16)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run()

    for new in ([4, -1, 2, 0, 1], [1, 3, -1, 4, 0], [-1, 2, 0, 1, 3]):
        for t in (q, k, v, g, beta):
            t.copy_(torch.randn_like(t))
        indices.copy_(torch.tensor(new, dtype=torch.int32))
        checkpoint.zero_()
        graph.replay()
        torch.xpu.synchronize()
        got = (out.clone(), pool.clone(), checkpoint.clone())
        checkpoint.zero_()
        run()
        torch.xpu.synchronize()
        for actual, expected in zip(got, (out, pool, checkpoint)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# B * H >= 128 with long sequences and no segments: the 16-row K2' loads Kr
# at the chunk start. Only the first and last sequences are checked, which
# keeps the reference short.
_CHECKPOINT_PATH_CASES = {
    **FLASHKDA_REFERENCE_CASES,
    "kr_at_chunk_start": dict(seq_lens=[4096] * 5, heads=26, checked=[0, 4]),
}


# Checkpoints on the segmented decomp (mini_segments, segments_b1), 16-row K2
# (long_many_heads, kr_at_chunk_start) and persistent fused (many_seqs_h64)
# paths.
@pytest.mark.parametrize("case,backend", [
    ("mini_segments", "flashkda_decomp"),
    ("segments_b1", "flashkda_decomp"),
    ("long_many_heads", "flashkda_decomp"),
    ("kr_at_chunk_start", "flashkda_decomp"),
    ("many_seqs_h64", "flashkda_fused"),
])
@pytest.mark.parametrize("state_dtype", STATE_DTYPES)
def test_kda_prefill_checkpoint_kernel_paths(state_dtype, case, backend,
                                             monkeypatch):
    select_flashkda_backend(monkeypatch, backend)
    spec = _CHECKPOINT_PATH_CASES[case]
    lengths, heads = list(spec["seq_lens"]), spec["heads"]
    checked = set(spec.get("checked", range(len(lengths))))
    every = 16 if case == "many_seqs_h64" else 64
    q, k, v, g, beta, A_log, dt_bias = make_inputs(sum(lengths), heads, 128)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    B = len(lengths)
    cu_seqlens = torch.tensor(bounds, device="xpu", dtype=torch.int32)
    state_indices = torch.arange(B, device="xpu", dtype=torch.int32)
    pool = torch.randn((B, heads, 128, 128), device="xpu",
                       dtype=state_dtype) * 0.05
    pool_before = pool.clone()

    # Up to three grid points per sequence: first, middle and last.
    cu_starts = [0]
    for length in lengths:
        cu_starts.append(cu_starts[-1] + length // every)
    indices = [-1] * cu_starts[-1]
    wanted = {}
    for b, length in enumerate(lengths):
        points = length // every if b in checked else 0
        for j in sorted({1, (points + 1) // 2, points}) if points else []:
            wanted[(b, j)] = len(wanted)
            indices[cu_starts[b] + j - 1] = wanted[(b, j)]
    checkpoint = torch.zeros((len(wanted), heads, 128, 128), device="xpu",
                             dtype=state_dtype)

    kda_prefill(
        q, k, v, g, beta, cu_seqlens, A_log, dt_bias, lower_bound=-5.0,
        initial_state=pool, state_indices=state_indices,
        checkpoint_state=checkpoint,
        checkpoint_cu_starts=torch.tensor(cu_starts, device="xpu",
                                          dtype=torch.int32),
        checkpoint_indices=torch.tensor(indices, device="xpu",
                                        dtype=torch.int32),
        checkpoint_every_n_tokens=every,
    )

    tolerance = 2e-2 if state_dtype == torch.bfloat16 else 5e-3
    expected_states = _reference_grid_states(
        q, k, v, g, beta, A_log, dt_bias, bounds, every, wanted,
        lambda b: pool_before[b:b + 1].float())
    for (b, j), row in wanted.items():
        expected = expected_states[(b, j)]
        torch.testing.assert_close(checkpoint[row:row + 1],
                                   expected.to(state_dtype), rtol=tolerance,
                                   atol=tolerance)


# kda_prefill_with_conv exposes the same FlashInfer checkpoint grid as
# kda_prefill. The reference is independent of the fused route: it convolves
# with kda_causal_conv1d and runs kda_prefill's (already tested) grid stores,
# so the checkpoints below compare route-to-route.
def _with_conv_grid_setup(dev, H, D, W, seq_lens, state_dtype):
    import deepklox as dk

    B, N, hd = len(seq_lens), sum(seq_lens), H * D
    cu = torch.tensor([0] + torch.tensor(seq_lens).cumsum(0).tolist(),
                      device=dev, dtype=torch.int32)
    qkv = torch.randn(N, 3 * hd, device=dev, dtype=torch.bfloat16)
    ws = [torch.randn(H * D, W, device=dev, dtype=torch.bfloat16) * 0.3
          for _ in range(3)]
    wt = dk.causal_conv1d_prepare_weight(ws)
    slots = B + 3
    idx = torch.randperm(slots, device=dev)[:B].to(torch.int32)
    conv0 = torch.randn(slots, W - 1, 3 * hd, device=dev,
                        dtype=torch.bfloat16)
    hi = torch.zeros(B, device=dev, dtype=torch.bool)
    g = torch.randn(N, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(N, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev, dtype=torch.float32)
    dt = torch.randn(H, D, device=dev, dtype=torch.float32)
    S0 = (torch.randn(slots, H, D, D, device=dev) * 0.1).to(state_dtype)
    return B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0


# Persistent fused, two-stage fused, and the unfused route (unset: two items
# are too few to fuse; "default" never fuses). The fused routes run the conv
# bit-exactly like kda_causal_conv1d and the same FlashKDA mode as the
# reference kda_prefill, so everything matches exactly.
# Checkpoint grids per case: H, sequence lengths, period, grid rows per
# sequence, and whether the rows are free slots of the state pool itself
# (vLLM stores checkpoints straight into their pool slots). "tail" ends every
# sequence on a partial chunk and skips one grid entry with -1.
_CONV_CKPT_CASES = {
    "basic": (1, [48, 32], 16, [3, 2], False),
    "tail": (2, [40, 33, 17], 16, [2, 2, 1], False),
    "pool": (1, [48, 32], 32, [1, 1], True),
}


# Persistent fused, two-stage fused, and the unfused route (unset: two items
# are too few to fuse; "default" never fuses), with an fp32 and a bf16 state.
# The fused routes run the conv bit-exactly like kda_causal_conv1d and the
# same FlashKDA mode as the reference kda_prefill, so everything matches
# exactly.
# The ci scope keeps the persistent fused kernel with checkpoints (the
# Ckpt && FusedConv specialization) and the unfused route, fp32 state, on the
# basic grid and the in-pool layout.
@pytest.mark.parametrize("backend", scoped(
    [pytest.param("flashkda_fused", id="persistent"),
     pytest.param("flashkda_decomp", id="two_stage"),
     pytest.param(None, id="unset"), pytest.param("default", id="default")],
    [pytest.param("flashkda_fused", id="persistent"),
     pytest.param(None, id="unset")]))
@pytest.mark.parametrize("state_dtype", scoped(
    [pytest.param(torch.float32, id="fp32"),
     pytest.param(torch.bfloat16, id="bf16")],
    [pytest.param(torch.float32, id="fp32")]))
@pytest.mark.parametrize("case", scoped(list(_CONV_CKPT_CASES),
                                        ["basic", "pool"]))
def test_kda_prefill_with_conv_checkpoint_grid(backend, state_dtype, case,
                                               monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    H, lens, every, rows, in_pool = _CONV_CKPT_CASES[case]
    dev, D, W = "xpu", 128, 4
    B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, lens, state_dtype))
    M = sum(rows)
    cu_starts = torch.tensor([0] + torch.tensor(rows).cumsum(0).tolist(),
                             device=dev, dtype=torch.int32)
    if in_pool:
        # Distinct slots outside the batch: sequences store concurrently.
        live = set(idx.tolist())
        indices = torch.tensor([s for s in range(slots) if s not in live][:M],
                               device=dev, dtype=torch.int32)
    else:
        indices = torch.arange(M, device=dev, dtype=torch.int32)
        if case == "tail":
            indices[1] = -1
    conv, S = conv0.clone(), S0.clone()
    ckpt = S if in_pool else torch.full((M, H, D, D), 7.0, device=dev,
                                        dtype=state_dtype)
    o = dk.kda_prefill_with_conv(
        qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx, lower_bound=-5.0,
        checkpoint_state=ckpt, checkpoint_cu_starts=cu_starts,
        checkpoint_indices=indices, checkpoint_every_n_tokens=every)
    xs = [qkv[:, i * H * D:(i + 1) * H * D].contiguous() for i in range(3)]
    conv_ref, S_ref = conv0.clone(), S0.clone()
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *ws, B, 0, 0, hi, cu, None, idx, None, None, None,
        None, N, conv_weight_tap_major=wt)]
    ckpt_ref = S_ref if in_pool else torch.full(
        (M, H, D, D), 7.0, device=dev, dtype=state_dtype)
    o_ref, _ = kda_prefill(q, k, v, g, beta, cu, A, dt, lower_bound=-5.0,
                           initial_state=S_ref, state_indices=idx,
                           checkpoint_state=ckpt_ref,
                           checkpoint_cu_starts=cu_starts,
                           checkpoint_indices=indices,
                           checkpoint_every_n_tokens=every)
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)
    torch.testing.assert_close(ckpt, ckpt_ref, rtol=0, atol=0)
    if not in_pool:
        # Every row but the skipped one was written.
        written = [r for r in range(M) if not (case == "tail" and r == 1)]
        assert not (ckpt[written] == 7.0).all(dim=(1, 2, 3)).any()
        if case == "tail":
            assert (ckpt[1] == 7.0).all()


# A captured kda_prefill_with_conv call with checkpoints replays on new
# sequence lengths, checkpoint grids, activations, and pools on both routes.
@pytest.mark.skipif(not hasattr(torch.xpu, "XPUGraph"),
                    reason="torch.xpu graph capture unavailable")
@pytest.mark.parametrize("backend", ["flashkda_fused", "flashkda_decomp", None],
                         ids=["persistent", "two_stage", "unset"])
def test_kda_prefill_with_conv_checkpoint_grid_graph_replay(backend,
                                                            monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D, W, every = "xpu", 2, 128, 4, 16
    lens = [40, 23, 33]
    B, N, cu, qkv, wt, ws, _slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, lens, torch.float32))
    M = 5
    cu_starts = torch.tensor([0, 2, 3, 5], device=dev, dtype=torch.int32)
    indices = torch.arange(M, device=dev, dtype=torch.int32)
    conv, S = conv0.clone(), S0.clone()
    ckpt = torch.full((M, H, D, D), 7.0, device=dev)
    out = torch.zeros(N, H, D, device=dev, dtype=torch.bfloat16)

    def run():
        dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx, lower_bound=-5.0,
            out=out, checkpoint_state=ckpt, checkpoint_cu_starts=cu_starts,
            checkpoint_indices=indices, checkpoint_every_n_tokens=every)

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        run()

    replays = (
        ([0, 40, 63, 96], [0, 2, 3, 5], [4, -1, 2, 0, 1]),
        ([0, 17, 50, 96], [0, 1, 3, 5], [1, 3, -1, 4, 0]),
        ([0, 32, 80, 96], [0, 2, 5, 5], [-1, 2, 0, 1, 3]),
    )
    for new_cu, new_starts, new_idx in replays:
        qkv.copy_(torch.randn_like(qkv))
        g.copy_(torch.randn_like(g))
        beta.copy_(torch.rand_like(beta))
        hi.copy_(torch.rand(B, device=dev) < 0.5)
        cu.copy_(torch.tensor(new_cu, device=dev, dtype=torch.int32))
        cu_starts.copy_(torch.tensor(new_starts, device=dev,
                                     dtype=torch.int32))
        indices.copy_(torch.tensor(new_idx, device=dev, dtype=torch.int32))
        conv_step = torch.randn_like(conv0)
        S_step = torch.randn_like(S0) * 0.1
        conv.copy_(conv_step)
        S.copy_(S_step)
        ckpt.fill_(7.0)
        graph.replay()
        torch.xpu.synchronize()
        got = (out.clone(), S.clone(), conv.clone(), ckpt.clone())

        conv_ref, S_ref = conv_step.clone(), S_step.clone()
        ckpt_ref = torch.full_like(ckpt, 7.0)
        out_ref = torch.zeros_like(out)
        dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt, conv_ref, hi, S_ref, idx,
            lower_bound=-5.0, out=out_ref, checkpoint_state=ckpt_ref,
            checkpoint_cu_starts=cu_starts, checkpoint_indices=indices,
            checkpoint_every_n_tokens=every)
        torch.xpu.synchronize()
        for actual, expected in zip(got, (out_ref, S_ref, conv_ref, ckpt_ref)):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


# With the backend unset and checkpoints requested, a call that only the
# fused route declines (here a conv weight row of odd length, which FlashKDA's
# conv reads with 4-byte loads) runs unfused and still stores the
# checkpoints; one plain FlashKDA declines (D = 64) raises before any write.
@pytest.mark.parametrize("decline", ["fused_only", "flashkda"])
def test_kda_prefill_with_conv_checkpoint_decline(decline, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    torch.manual_seed(0)
    dev, W, every = "xpu", 4, 16
    # 128 sequences of 32 tokens, one head: the many-short fused route.
    H, D, lens = (1, 128, [32] * 128) if decline == "fused_only" else (
        2, 64, [48, 32])
    B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, lens, torch.float32))
    rows = [n // every for n in lens]
    M = sum(rows)
    cu_starts = torch.tensor([0] + torch.tensor(rows).cumsum(0).tolist(),
                             device=dev, dtype=torch.int32)
    indices = torch.arange(M, device=dev, dtype=torch.int32)
    hd = H * D
    wt_odd = torch.cat([wt, torch.zeros(W, 1, device=dev,
                                        dtype=wt.dtype)], dim=1)
    conv, S = conv0.clone(), S0.clone()
    ckpt = torch.full((M, H, D, D), 7.0, device=dev)

    def call():
        return dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt_odd if decline == "fused_only" else wt,
            conv, hi, S, idx, lower_bound=-5.0, checkpoint_state=ckpt,
            checkpoint_cu_starts=cu_starts, checkpoint_indices=indices,
            checkpoint_every_n_tokens=every)

    if decline == "flashkda":
        with pytest.raises(ValueError, match="flashkda"):
            call()
        assert torch.equal(conv, conv0) and torch.equal(S, S0)
        assert (ckpt == 7.0).all()
        return
    o = call()
    xs = [qkv[:, i * hd:(i + 1) * hd].contiguous() for i in range(3)]
    conv_ref, S_ref = conv0.clone(), S0.clone()
    q, k, v = [y.view(N, H, D) for y in dk.kda_causal_conv1d(
        *xs, conv_ref, *ws, B, 0, 0, hi, cu, None, idx, None, None, None,
        None, N, conv_weight_tap_major=wt)]
    ckpt_ref = torch.full((M, H, D, D), 7.0, device=dev)
    o_ref, _ = kda_prefill(q, k, v, g, beta, cu, A, dt, lower_bound=-5.0,
                           initial_state=S_ref, state_indices=idx,
                           checkpoint_state=ckpt_ref,
                           checkpoint_cu_starts=cu_starts,
                           checkpoint_indices=indices,
                           checkpoint_every_n_tokens=every)
    torch.testing.assert_close(o, o_ref, rtol=0, atol=0)
    torch.testing.assert_close(S, S_ref, rtol=0, atol=0)
    torch.testing.assert_close(conv, conv_ref, rtol=0, atol=0)
    torch.testing.assert_close(ckpt, ckpt_ref, rtol=0, atol=0)


# One rejection per checkpoint overlap check, before any write on either
# route: checkpoint_state against conv_state (row by row), out and an input,
# and the grid tensors against either pool, checkpoint_state and out.
@pytest.mark.parametrize("backend", ["flashkda_fused", None],
                         ids=["fused", "unset"])
@pytest.mark.parametrize("bad", [
    "ckpt_overlaps_conv", "ckpt_overlaps_out", "ckpt_overlaps_g",
    "grid_overlaps_conv", "grid_overlaps_state", "grid_overlaps_ckpt",
    "grid_overlaps_out",
])
def test_kda_prefill_with_conv_checkpoint_overlap_rejected(backend, bad,
                                                           monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D, W, every = "xpu", 1, 128, 4, 16
    B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, [48, 32], torch.float32))
    M = 5
    cu_starts = torch.tensor([0, 3, 5], device=dev, dtype=torch.int32)
    indices = torch.arange(M, device=dev, dtype=torch.int32)
    # Spare rows past the grid's M hold the views made below.
    ckpt = torch.full((M + 8, H, D, D), 7.0, device=dev)
    conv, S = conv0.clone(), S0.clone()
    out = torch.zeros(N, H, D, device=dev, dtype=torch.bfloat16)

    def inside(t, like):
        return t.view(-1).view(like.dtype)[-like.numel():].view(
            like.shape).copy_(like)

    if bad == "ckpt_overlaps_conv":
        conv = inside(ckpt, conv)
    elif bad == "ckpt_overlaps_out":
        out = inside(ckpt, out)
    elif bad == "ckpt_overlaps_g":
        g = inside(ckpt, g)
    elif bad == "grid_overlaps_conv":
        indices = inside(conv, indices)
    elif bad == "grid_overlaps_state":
        indices = inside(S, indices)
    elif bad == "grid_overlaps_ckpt":
        indices = inside(ckpt, indices)
    elif bad == "grid_overlaps_out":
        cu_starts = inside(out, cu_starts)
    conv_before, S_before, ckpt_before = conv.clone(), S.clone(), ckpt.clone()
    grid_before = (cu_starts.clone(), indices.clone())
    with pytest.raises(ValueError, match="overlap"):
        dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx, lower_bound=-5.0,
            out=out, checkpoint_state=ckpt[:M + 8],
            checkpoint_cu_starts=cu_starts, checkpoint_indices=indices,
            checkpoint_every_n_tokens=every)
    assert torch.equal(conv, conv_before) and torch.equal(S, S_before)
    assert torch.equal(ckpt, ckpt_before)
    assert torch.equal(cu_starts, grid_before[0])
    assert torch.equal(indices, grid_before[1])


# A checkpoint_state that is not [M, H, D, D] with initial_state's dtype and
# contiguous slots is rejected with ValueError before the overlap checks read
# it, on both routes.
@pytest.mark.parametrize("backend", ["flashkda_fused", None],
                         ids=["fused", "unset"])
@pytest.mark.parametrize("bad", ["rank3", "heads", "dtype", "strided_slot"])
def test_kda_prefill_with_conv_checkpoint_bad_shape(backend, bad,
                                                    monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    torch.manual_seed(0)
    dev, H, D, W, every = "xpu", 1, 128, 4, 16
    B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, [48, 32], torch.float32))
    ckpt = {"rank3": torch.zeros(5, D, D, device=dev),
            "heads": torch.zeros(5, H + 1, D, D, device=dev),
            "dtype": torch.zeros(5, H, D, D, device=dev,
                                 dtype=torch.bfloat16),
            "strided_slot": torch.zeros(5, H, D, 2 * D, device=dev)[..., ::2]}[
                bad]
    conv, S = conv0.clone(), S0.clone()
    with pytest.raises(ValueError, match="checkpoint_state"):
        dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx, lower_bound=-5.0,
            checkpoint_state=ckpt,
            checkpoint_cu_starts=torch.tensor([0, 3, 5], device=dev,
                                              dtype=torch.int32),
            checkpoint_indices=torch.arange(5, device=dev, dtype=torch.int32),
            checkpoint_every_n_tokens=every)
    assert torch.equal(conv, conv0) and torch.equal(S, S0)


# A bad grid (here a period that is not a multiple of 16) is rejected before
# the conv kernels write conv_state, on every route.
@pytest.mark.parametrize("backend", ["flashkda_fused", None],
                         ids=["fused", "unset"])
def test_kda_prefill_with_conv_bad_checkpoint_grid_writes_nothing(
        backend, monkeypatch):
    import deepklox as dk

    _require_kda_conv()
    _require_flashkda()
    if backend is None:
        monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    else:
        monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND", backend)
    dev, H, D, W = "xpu", 1, 128, 4
    B, N, cu, qkv, wt, ws, slots, idx, conv0, hi, g, beta, A, dt, S0 = (
        _with_conv_grid_setup(dev, H, D, W, [48, 32], torch.float32))
    cu_starts = torch.tensor([0, 3, 5], device=dev, dtype=torch.int32)
    indices = torch.arange(5, device=dev, dtype=torch.int32)
    ckpt = torch.zeros(5, H, D, D, device=dev)
    conv, S = conv0.clone(), S0.clone()
    with pytest.raises(ValueError, match="multiple of 16"):
        dk.kda_prefill_with_conv(
            qkv, g, beta, cu, A, dt, wt, conv, hi, S, idx, lower_bound=-5.0,
            checkpoint_state=ckpt, checkpoint_cu_starts=cu_starts,
            checkpoint_indices=indices, checkpoint_every_n_tokens=8)
    assert torch.equal(conv, conv0) and torch.equal(S, S0)
    assert not ckpt.any()


@pytest.mark.parametrize("partial", ["grid", "every"])
def test_kda_prefill_with_conv_native_checkpoint_args_go_together(partial):
    from deepklox import _C

    if not hasattr(_C, "kda_prefill_with_conv"):
        pytest.skip("needs kda and causal_conv1d kernels")
    dev, H, D = "xpu", 1, 128
    hd = H * D
    qkv = torch.randn(32, 3 * hd, device=dev, dtype=torch.bfloat16)
    wt = torch.randn(4, 3 * hd, device=dev, dtype=torch.bfloat16)
    conv = torch.randn(1, 3, 3 * hd, device=dev, dtype=torch.bfloat16)
    cu = torch.tensor([0, 32], device=dev, dtype=torch.int32)
    idx = torch.zeros(1, device=dev, dtype=torch.int32)
    g = torch.randn(32, H, D, device=dev, dtype=torch.bfloat16)
    beta = torch.rand(32, H, device=dev, dtype=torch.bfloat16)
    A = torch.randn(H, device=dev, dtype=torch.float32)
    dt = torch.randn(H, D, device=dev, dtype=torch.float32)
    state = torch.zeros(1, H, D, D, device=dev)
    grid = torch.zeros(2, device=dev, dtype=torch.int32)
    if partial == "grid":
        args, match = (None, grid, grid, 0), "go together"
    else:
        args, match = (None, None, None, 16), "needs checkpoint_state"
    with pytest.raises(Exception, match=match):
        _C.kda_prefill_with_conv(qkv, g, beta, cu, A, dt, wt, conv, None,
                                 state, idx, -5.0, None, None, *args)


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("seq_lens", [[2, 0, 3, 1], [10, 0, 4, 12]])
def test_kda_short_prefill_bands_and_boundaries(monkeypatch, state_dtype, seq_lens):
    """Covers both short-prefill layouts (2x16 for avg<=3, 4x8 above),
    empty sequences, ragged chunk crossings, invalid slots, misaligned
    dt_bias/out fallback, out==q aliasing, and non-finite kq without l2norm."""
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    device = "xpu"
    torch.manual_seed(123)
    B, H, D = len(seq_lens), 8, 128
    T = sum(seq_lens)
    cu = torch.tensor([0] + list(itertools.accumulate(seq_lens)),
                      device=device, dtype=torch.int32)
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    k = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    g = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    beta = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H, D, device=device, dtype=torch.float32) * 0.1
    pool_size = B + 2
    init_pool = torch.randn(pool_size, H, D, D, device=device,
                            dtype=state_dtype) * 0.1
    indices = torch.tensor([1, -1, 3, pool_size], device=device, dtype=torch.int32)

    pool = init_pool.clone()
    out, _ = kda_prefill(
        q, k, v, g, beta, cu, A_log, dt_bias, lower_bound=-5.0,
        initial_state=pool, state_indices=indices)
    valid_init = torch.stack([
        init_pool[s] if 0 <= s < pool_size else torch.zeros(H, D, D, device=device, dtype=state_dtype)
        for s in indices.tolist()
    ])
    ref_out, ref_state = kda_reference(
        q, k, v, g, beta, cu, A_log, dt_bias, valid_init.float(), lower_bound=-5.0)
    tol = 2e-2 if state_dtype == torch.bfloat16 else 5e-3
    for b, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        slot = int(indices[b].item())
        if 0 <= slot < pool_size:
            if e > s:
                torch.testing.assert_close(out[s:e].float(), ref_out[s:e].float(), atol=tol, rtol=tol)
            torch.testing.assert_close(
                pool[slot].float(), ref_state[b].to(state_dtype).float(), atol=tol, rtol=tol)
        else:
            if e > s:
                assert torch.equal(out[s:e], torch.zeros_like(out[s:e]))
    # Unreferenced pool slots stay untouched.
    assert torch.equal(pool[0], init_pool[0])
    assert torch.equal(pool[2], init_pool[2])

    # out == q aliasing must match non-aliased output.
    q_alias = q.clone()
    pool_alias = init_pool.clone()
    out_alias, _ = kda_prefill(
        q_alias, k, v, g, beta, cu, A_log, dt_bias, lower_bound=-5.0,
        initial_state=pool_alias, state_indices=indices, out=q_alias)
    torch.testing.assert_close(out_alias.float(), out.float(), atol=1e-3, rtol=1e-3)

    # Misaligned dt_bias (offset 1 float) and out (offset 1 bf16) fall back safely.
    dt_buf = torch.zeros(H * D + 1, device=device, dtype=torch.float32)
    dt_buf[1:].copy_(dt_bias.reshape(-1))
    dt_mis = dt_buf[1:].view(H, D)
    out_buf = torch.zeros(T * H * D + 1, device=device, dtype=torch.bfloat16)
    out_mis = out_buf[1:].view(T, H, D)
    pool_mis = init_pool.clone()
    out_m, _ = kda_prefill(
        q, k, v, g, beta, cu, A_log, dt_mis, lower_bound=-5.0,
        initial_state=pool_mis, state_indices=indices, out=out_mis)
    for b, (s, e) in enumerate(zip(cu[:-1].tolist(), cu[1:].tolist())):
        slot = int(indices[b].item())
        if 0 <= slot < pool_size and e > s:
            torch.testing.assert_close(out_m[s:e].float(), ref_out[s:e].float(), atol=tol, rtol=tol)

    # Overflowing kq with use_qk_l2norm=False and zero v/state must return 0, not NaN.
    if state_dtype == torch.float32 and seq_lens == [2, 0, 3, 1]:
        q_big = torch.full((2, 4, D), 2.0**70, device=device, dtype=torch.bfloat16)
        k_big = torch.full((2, 4, D), 2.0**70, device=device, dtype=torch.bfloat16)
        v_zero = torch.zeros(2, 4, D, device=device, dtype=torch.bfloat16)
        g_zero = torch.zeros(2, 4, D, device=device, dtype=torch.bfloat16)
        b_zero = torch.zeros(2, 4, device=device, dtype=torch.float32)
        cu_big = torch.tensor([0, 2], device=device, dtype=torch.int32)
        out_big, st_big = kda_prefill(
            q_big, k_big, v_zero, g_zero, b_zero, cu_big,
            torch.zeros(4, device=device, dtype=torch.float32),
            torch.zeros(4, D, device=device, dtype=torch.float32),
            lower_bound=-5.0, use_qk_l2norm=False)
        assert torch.isfinite(out_big).all() and torch.equal(out_big, torch.zeros_like(out_big))
        assert torch.isfinite(st_big).all()

        # L2-normalized cancellation case: updated-state dot must preserve ~0.0625.
        q_c = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        q_c[0, 0, 0] = 1.0
        q_c[0, 0, 1] = 1.0
        k_c = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        k_c[0, 0, 0] = 1.0
        v_c = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        g_c = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        b_c = torch.full((1, 1), 100.0, device=device, dtype=torch.float32)
        cu_c = torch.tensor([0, 1], device=device, dtype=torch.int32)
        st_c = torch.zeros(1, 1, D, D, device=device, dtype=torch.float32)
        st_c[0, 0, 0, 0] = 2.0**26
        st_c[0, 0, 0, 1] = 1.0
        a_c = torch.full((1,), -100.0, device=device, dtype=torch.float32)
        dt_c = torch.zeros(1, D, device=device, dtype=torch.float32)
        out_c, _ = kda_prefill(
            q_c, k_c, v_c, g_c, b_c, cu_c, a_c, dt_c,
            lower_bound=None, initial_state=st_c.clone(), use_qk_l2norm=True)
        ref_c, _ = kda_reference(
            q_c, k_c, v_c, g_c, b_c, cu_c, a_c, dt_c, st_c.clone(),
            lower_bound=None, use_qk_l2norm=True)
        torch.testing.assert_close(out_c.float(), ref_c.float(), atol=1e-3, rtol=1e-2)

        # Output view aliasing dt_bias storage must still match non-aliased output.
        dt_shared = dt_bias.clone()
        out_dt_alias = dt_shared.view(torch.bfloat16).reshape(2, H, D)
        q_2, k_2, v_2, g_2, beta_2 = q[:2], k[:2], v[:2], g[:2], beta[:2]
        cu_2 = torch.tensor([0, 2], device=device, dtype=torch.int32)
        out_dt_ref, _ = kda_prefill(
            q_2, k_2, v_2, g_2, beta_2, cu_2, A_log, dt_bias, lower_bound=-5.0)
        out_dt_got, _ = kda_prefill(
            q_2, k_2, v_2, g_2, beta_2, cu_2, A_log, dt_shared, lower_bound=-5.0,
            out=out_dt_alias)
        torch.testing.assert_close(out_dt_got.float(), out_dt_ref.float(), atol=1e-3, rtol=1e-3)

        # Unbounded gate negative tail amplified by exp(A_log=20): decay ~ exp(-1).
        q_t = torch.ones(1, 1, D, device=device, dtype=torch.bfloat16)
        k_t = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        v_t = torch.zeros(1, 1, D, device=device, dtype=torch.bfloat16)
        g_t = torch.full((1, 1, D), -20.0, device=device, dtype=torch.bfloat16)
        b_t = torch.zeros(1, 1, device=device, dtype=torch.float32)
        cu_t = torch.tensor([0, 1], device=device, dtype=torch.int32)
        st_t = torch.ones(1, 1, D, D, device=device, dtype=torch.float32)
        a_t = torch.full((1,), 20.0, device=device, dtype=torch.float32)
        dt_t = torch.zeros(1, D, device=device, dtype=torch.float32)
        out_t, final_t = kda_prefill(
            q_t, k_t, v_t, g_t, b_t, cu_t, a_t, dt_t,
            lower_bound=None, initial_state=st_t.clone())
        expected_decay = math.exp(-math.exp(20.0) * math.log1p(math.exp(-20.0)))
        torch.testing.assert_close(
            final_t, torch.full_like(final_t, expected_decay), atol=1e-3, rtol=1e-2)
        assert torch.isfinite(out_t).all()


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("avg_tokens", [2, 6])
def test_kda_short_prefill_graph_replay(monkeypatch, state_dtype, avg_tokens):
    """XPUGraph capture/replay for short prefill across both 2x16 and 4x8
    layouts, rewriting cu_seqlens (with empty and cross-chunk sequences) and
    state_indices between replays."""
    monkeypatch.delenv("DEEPKLOX_KDA_PREFILL_BACKEND", raising=False)
    device = "xpu"
    torch.manual_seed(456)
    B, H, D = 4, 8, 128
    T = B * avg_tokens
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    k = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    g = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    beta = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H, D, device=device, dtype=torch.float32) * 0.1
    pool_orig = torch.randn(B + 2, H, D, D, device=device, dtype=state_dtype) * 0.1
    pool = pool_orig.clone()
    cu = torch.arange(0, T + 1, avg_tokens, device=device, dtype=torch.int32)
    indices = torch.arange(B, device=device, dtype=torch.int32)
    out = torch.empty_like(q)

    for _ in range(2):
        kda_prefill(q, k, v, g, beta, cu, A_log, dt_bias, lower_bound=-5.0,
                    initial_state=pool, state_indices=indices, out=out)
    torch.xpu.synchronize()
    stream = torch.xpu.Stream()
    stream.wait_stream(torch.xpu.current_stream())
    graph = torch.xpu.XPUGraph()
    with torch.xpu.stream(stream), torch.xpu.graph(graph, stream=stream):
        kda_prefill(q, k, v, g, beta, cu, A_log, dt_bias, lower_bound=-5.0,
                    initial_state=pool, state_indices=indices, out=out)
    torch.xpu.current_stream().wait_stream(stream)

    tol = 2e-2 if state_dtype == torch.bfloat16 else 5e-3
    new_lens = [0, T - 2, 2, 0] if avg_tokens == 2 else [10, 0, T - 13, 3]
    cu.copy_(torch.tensor([0] + list(itertools.accumulate(new_lens)),
                          device=device, dtype=torch.int32))
    indices.copy_(torch.tensor([3, 1, 5, 0], device=device, dtype=torch.int32))
    pool.copy_(pool_orig)
    graph.replay()
    torch.xpu.synchronize()

    ref_init = torch.stack([pool_orig[s] for s in indices.tolist()])
    ref_out, ref_state = kda_reference(
        q, k, v, g, beta, cu, A_log, dt_bias, ref_init.float(), lower_bound=-5.0)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=tol, rtol=tol)
    for b, slot in enumerate(indices.tolist()):
        torch.testing.assert_close(
            pool[slot].float(), ref_state[b].to(state_dtype).float(), atol=tol, rtol=tol)


def test_kda_new_decode_mtp_bands(monkeypatch):
    """Covers the new decode Rows8/Rows16 bands (B*H=64, 128) and MTP 4x16 +
    mixed store policy against kda_reference."""
    device = "xpu"
    torch.manual_seed(789)
    D = 128
    # Decode Rows8 (B*H=64) and Rows16 (B*H=128)
    for B, H in [(1, 64), (2, 64)]:
        q = torch.randn(B, H, D, device=device, dtype=torch.bfloat16) * 0.3
        k = torch.randn(B, H, D, device=device, dtype=torch.bfloat16) * 0.3
        v = torch.randn(B, H, D, device=device, dtype=torch.bfloat16) * 0.3
        g = torch.randn(B, H, D, device=device, dtype=torch.bfloat16) * 0.3
        beta = torch.randn(B, H, device=device, dtype=torch.bfloat16) * 0.5
        A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
        dt_bias = torch.randn(H, D, device=device, dtype=torch.float32) * 0.1
        pool = torch.randn(B + 1, H, D, D, device=device, dtype=torch.float32) * 0.1
        idx = torch.arange(B, device=device, dtype=torch.int32)
        ref_out, ref_state = kda_reference(
            q, k, v, g, beta, torch.arange(0, B + 1, device=device, dtype=torch.int32),
            A_log, dt_bias, pool[:B].clone(), lower_bound=-5.0)
        out = kda_decode(q, k, v, g, beta, pool, idx, A_log, dt_bias, lower_bound=-5.0)
        torch.testing.assert_close(out.float(), ref_out.float(), atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(pool[:B].float(), ref_state.float(), atol=5e-3, rtol=5e-3)

    # MTP 4x16 + mixed store
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_LAYOUT", "4x16")
    monkeypatch.setenv("DEEPKLOX_KDA_MTP_STORE", "mixed")
    B, T_req, H = 2, 4, 16
    T = B * T_req
    q = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    k = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    v = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    g = torch.randn(T, H, D, device=device, dtype=torch.bfloat16) * 0.3
    beta = torch.randn(T, H, device=device, dtype=torch.bfloat16) * 0.5
    A_log = torch.randn(H, device=device, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H, D, device=device, dtype=torch.float32) * 0.1
    cu = torch.arange(0, T + 1, T_req, device=device, dtype=torch.int32)
    pool = torch.randn(1 + T, H, D, D, device=device, dtype=torch.float32) * 0.1
    spec_idx = torch.arange(1, 1 + T, device=device, dtype=torch.int32).view(B, T_req)
    init_st = torch.stack([pool[spec_idx[b, 0]] for b in range(B)])
    ref_out, ref_state = kda_reference(
        q, k, v, g, beta, cu, A_log, dt_bias, init_st, lower_bound=-5.0)
    out = kda_mtp(q, k, v, g, beta, pool, spec_idx, A_log, dt_bias,
                  cu_seqlens=cu, lower_bound=-5.0)
    torch.testing.assert_close(out.float(), ref_out.float(), atol=5e-3, rtol=5e-3)
    for b in range(B):
        torch.testing.assert_close(pool[spec_idx[b, -1]].float(), ref_state[b].float(), atol=5e-3, rtol=5e-3)


# DEEPKLOX_KERNEL_TEST_SCOPE=ci collects only these smoke tests, with their
# ci-scope parameters: default D128 prefill, FlashKDA prefill, decode, MTP
# and the fused-conv prefill.
# Every other test runs in the full scope only. They are left uncollected
# rather than skipped because the CI script starts one pytest process per
# collected case.
CI_SCOPE_TESTS = {
    "test_kda_prefill_d128_varlen_boundaries",
    "test_kda_prefill_flashkda_backend_matches_reference",
    "test_kda_decode_fused_d128_matches_reference",
    "test_kda_mtp_varlen_matches_reference",
    "test_kda_prefill_with_conv_matches_separate",
    "test_kda_prefill_checkpoint_grid",
    "test_kda_decode_d128_strided_inputs",
    "test_kda_mtp_d128_paths",
    "test_kda_mtp_strided_inputs_and_out",
    "test_kda_decode_rejects_overlapping_out",
    "test_kda_int64_slot_out_of_int32_is_skipped",
    "test_kda_prefill_unset_backend_runs_flashkda",
    "test_kda_prefill_unset_backend_matches_reference",
    "test_kda_prefill_unset_backend_declined_falls_back",
    "test_kda_prefill_unset_backend_graph_replay",
    "test_kda_prefill_with_conv_checkpoint_grid",
    "test_kda_prefill_with_conv_bad_checkpoint_grid_writes_nothing",
    "test_kda_short_prefill_bands_and_boundaries",
    "test_kda_short_prefill_graph_replay",
    "test_kda_new_decode_mtp_bands",
    "test_kda_prefill_with_conv_many_short_padded_conv_state",
    "test_kda_prefill_with_conv_graph_replay",
}
if CI_SCOPE:
    for _name, _test in list(globals().items()):
        if _name.startswith("test_") and _name not in CI_SCOPE_TESTS:
            _test.__test__ = False

if __name__ == "__main__":
    if "--bench" in sys.argv:
        os.environ["DEEPKLOX_RUN_PERF"] = "1"
        os.environ.pop("DEEPKLOX_KDA_PROFILE", None)
        benchmark_results = run_kda_checked_perf_matrix()
        write_kda_benchmark_figure(benchmark_results, "kda_benchmark.svg")
        sys.exit(0)
    if "--profile" in sys.argv:
        os.environ["DEEPKLOX_KDA_PROFILE"] = "1"
    run_perf_matrix = "--perf-matrix" in sys.argv
    if ("--perf" in sys.argv or "--profile" in sys.argv or
            os.getenv("DEEPKLOX_RUN_PERF", "0") == "1"):
        os.environ["DEEPKLOX_RUN_PERF"] = "1"
        for perf_shape in ((4, 1024, 16), (1, 8192, 96)):
            with pytest.MonkeyPatch.context() as perf_monkeypatch:
                # Direct calls bypass the default_prefill_backend fixture.
                perf_monkeypatch.setenv("DEEPKLOX_KDA_PREFILL_BACKEND",
                                        "default")
                test_kda_prefill_performance(*perf_shape, perf_monkeypatch)
        test_kda_decode_performance()
        if run_perf_matrix:
            test_kda_perf_matrix_image_shapes()
    else:
        pytest.main([__file__, "-v", "-s", "-k", "not performance"])
