# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""What the GDN benchmarks share: list arguments, OOM detection, the --e2e
timer, kernel attribution for the kernels column and the conv backend it shows,
the head shape, and the device-memory pieces of their SKIP_MEM estimates.

Timing itself is ``benchmarks.utils.bench_gpu_time``.
"""

from __future__ import annotations

import os
import re
import time
from functools import partial

import torch

try:
    from benchmarks.utils import flush_l2_cache, quantiles, settle_device
except ModuleNotFoundError:
    from utils import flush_l2_cache, quantiles, settle_device

__all__ = ["quantiles"]  # re-exported for the GDN scripts


def verify_slots(B, width, HV, V, device):
    """The index tensors and log of a gated_delta_rule_verify call over B
    sequences of up to `width` tokens on pool rows 0 .. B - 1: state_slots
    [B, width] (column 0 the sequence's row, no checkpoint slots), and for
    width > 1 the log of B * (width - 1) entries, log_slots [B, width - 1] and
    num_replay [B] (zero: nothing to replay); else None for those three."""
    from deepklox.gdn_interface import gated_delta_rule_prepare_verify_tensor

    i32 = partial(torch.arange, dtype=torch.int32, device=device)
    slots = torch.full((B, width), -1, dtype=torch.int32, device=device)
    slots[:, 0] = i32(B)
    if width == 1:
        return slots, None, None, None
    log = gated_delta_rule_prepare_verify_tensor(B * (width - 1), HV, V, device=device)
    log_slots = i32(B * (width - 1)).view(B, width - 1)
    replay = torch.zeros(B, dtype=torch.int32, device=device)
    return slots, log, log_slots, replay


CHUNK = 64

# Kernel-name fragments of the sycl-tla conv front-end on Xe3p. ConvQkPrologue:
# the fused prefill op's conv inside the chunk kernels (the generic "Conv" hint
# also matches their NoConvPrologue / NoConvVSource defaults, so it cannot tell).
XE3P_CONV_KERNELS = (
    "ChunkConv",
    "ConvUpdatePlain",
    "CausalConv1dUpdateKernel",
    "CausalConv1dFwdSingleTokenKernel",
    "ConvQkPrologue",
    "mtp_detail::",
)
CONV_KERNEL_HINTS = ("Conv", "conv")

# Left out of the estimates: offsets, gate parameters, index arrays.
SMALL_TENSOR_BYTES = 1 << 20

# The caching allocator keeps a block's unused tail of up to 1 MiB, so a tensor
# over 1 MiB can count up to 1 MiB more than its size.
BLOCK_TAIL_BYTES = 1 << 20


def int_list(s):
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def str_list(s):
    return [x.strip() for x in str(s).split(",") if x.strip() != ""]


def is_oom(exc):
    return "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()


def e2e_calls(fn, iters, device, l2_flush_mode="dirty", cold_l2=True):
    """--e2e: per call, the round trip and the host issue time (us) on the host
    clock, each call after a synchronize and, with ``cold_l2``, a cold-L2 sweep.
    Settles the device clock first, as bench_gpu_time does."""
    flush = (lambda: flush_l2_cache(l2_flush_mode, device)) if cold_l2 else None
    with torch.xpu.device(device):
        settle_device(fn, flush)
    perf_counter = time.perf_counter
    e2e, host = [], []
    for _ in range(iters):
        if flush:
            flush()
        torch.xpu.synchronize(device)
        t0 = perf_counter()
        fn()
        t1 = perf_counter()  # the call returned
        torch.xpu.synchronize(device)
        t2 = perf_counter()  # its kernels finished
        e2e.append((t2 - t0) * 1e6)
        host.append((t1 - t0) * 1e6)
    return e2e, host


def profile_kernels(fn, device, l2_flush_mode="dirty", match=None):
    """Kernel attribution of one call: ``[(kernel name, device us)]`` of every XPU
    kernel ``fn`` launches (summed per name), heaviest first, after a cold-L2
    sweep. With ``match``, only kernels whose name contains it. Not a timing
    method: use ``bench_gpu_time`` for the time of the call."""
    from torch.profiler import ProfilerActivity, profile

    flush_l2_cache(l2_flush_mode, device)
    torch.xpu.synchronize(device)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
        fn()
        torch.xpu.synchronize(device)
    per_name = {}
    for ev in prof.key_averages():
        if ev.device_type.name == "XPU" and ev.self_device_time_total > 0:
            if match is None or match in ev.key:
                per_name[ev.key] = per_name.get(ev.key, 0.0) + ev.self_device_time_total
    return sorted(per_name.items(), key=lambda kv: -kv[1])


def conv_backend(kernels):
    """sycl-tla, native or "-" (no conv kernel), from (name, us) pairs."""
    names = [k for k, _ in kernels]
    if any(h in n for n in names for h in XE3P_CONV_KERNELS):
        return "sycl-tla"
    if any(h in n for n in names for h in CONV_KERNEL_HINTS):
        return "native"
    return "-"


class Shape:
    def __init__(self, H, HV, K, V, W):
        self.H, self.HV, self.K, self.V, self.W = H, HV, K, V, W
        self.dim = 2 * H * K + HV * V

    def head_kwargs(self):
        return dict(
            num_q_heads=self.H,
            num_k_heads=self.H,
            num_v_heads=self.HV,
            head_q_dim=self.K,
            head_k_dim=self.K,
            head_v_dim=self.V,
        )

    def split(self, y):
        """[B, dim] or [B, T, dim] -> contiguous q/k/v [B, T, heads, head dim]."""
        B, qd = y.size(0), self.H * self.K
        q, k, v = y.split([qd, qd, self.HV * self.V], dim=-1)
        return (
            q.reshape(B, -1, self.H, self.K).contiguous(),
            k.reshape(B, -1, self.H, self.K).contiguous(),
            v.reshape(B, -1, self.HV, self.V).contiguous(),
        )


def device_memory(device):
    return torch.xpu.get_device_properties(torch.device(device)).total_memory


def blocks(*sizes):
    """The most tensors of these sizes can count as allocated."""
    return sum(n + (BLOCK_TAIL_BYTES if n > BLOCK_TAIL_BYTES else 0) for n in sizes)


# The op's measured tiny-route cutoffs (prefill_recurrent_max_tokens in
# csrc/gdn/xe_3/gdn_prefill_xe3.cpp): up to RECURRENT_TOTAL_HEADS_BUCKETS[i]
# total v heads (sequences x v heads) take at most the i-th entry's tokens per
# sequence; the last entry covers every larger count. Each table holds
# (fp32 state, bf16 state). The op picks one by gating, by whether there is an
# initial state and, under fused gating, by the chunked path's launch mode.
RECURRENT_TOTAL_HEADS_BUCKETS = (32, 64, 128, 256, 512, 1024, 2048, 4096)
FUSED_SINGLE_LAUNCH_MAX_TOKENS = (
    (3, 3, 3, 6, 4, 4, 4, 4, 4),
    (8, 8, 8, 9, 8, 8, 8, 8, 8),
)
FUSED_TWO_LAUNCH_MAX_TOKENS = (
    (12, 7, 7, 9, 6, 2, 7, 8, 8),
    (14, 8, 8, 11, 9, 8, 8, 8, 8),
)
FUSED_TWO_LAUNCH_NO_INITIAL_STATE_MAX_TOKENS = (
    (11, 6, 7, 10, 8, 6, 6, 5, 1),
    (13, 8, 8, 11, 8, 8, 8, 8, 8),
)
PRECOMPUTED_GATES_MAX_TOKENS = (
    (15, 8, 7, 9, 7, 7, 9, 9, 10),
    (14, 8, 8, 12, 10, 9, 9, 9, 9),
)
PRECOMPUTED_GATES_NO_INITIAL_STATE_MAX_TOKENS = (
    (14, 8, 8, 10, 8, 6, 7, 6, 6),
    (14, 8, 8, 12, 9, 8, 8, 8, 8),
)


def xe3p_prefill_recurrent_max_tokens(
    total_heads, state_dtype=torch.float32, fused_gating=True
):
    """The most tokens per sequence the op surely routes to the recurrent (MTP)
    kernel (prefill_recurrent_max_tokens in csrc/gdn/xe_3/gdn_prefill_xe3.cpp),
    by total v heads, state dtype and gating. The op's cutoff also depends on
    whether there is an initial state and, under fused gating, on the chunked
    path's launch mode, which this does not model: it returns the smallest of
    those tables, so a workspace estimate never undercounts.
    DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T sets one cutoff, clamped to [0, 64]
    (0 = never route)."""
    env = os.environ.get("DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T", "")
    if not env:
        bucket = sum(total_heads > b for b in RECURRENT_TOTAL_HEADS_BUCKETS)
        tables = (
            (
                FUSED_SINGLE_LAUNCH_MAX_TOKENS,
                FUSED_TWO_LAUNCH_MAX_TOKENS,
                FUSED_TWO_LAUNCH_NO_INITIAL_STATE_MAX_TOKENS,
            )
            if fused_gating
            else (
                PRECOMPUTED_GATES_MAX_TOKENS,
                PRECOMPUTED_GATES_NO_INITIAL_STATE_MAX_TOKENS,
            )
        )
        dtype_index = 1 if state_dtype == torch.bfloat16 else 0
        return min(t[dtype_index][bucket] for t in tables)
    m = re.match(r"\s*[+-]?\d+", env)
    return min(max(int(m.group()) if m else 0, 0), 64)


def xe3p_prefill_workspace_bytes(
    T,
    B,
    s,
    e,
    max_seqlen=None,
    recurrent=True,
    state_dtype=torch.float32,
    fused_gating=True,
):
    """The workspace chunk_gated_delta_rule allocates per call on Xe3p
    (launch_gdn_prefill, sized by deepklox::gdn::get_workspace_sizes):
    A and o2 in q's dtype, the fp32 gate cumsum, beta and q/k norm factors, the
    sequence table and, for sequences of at least 2 x 128 chunks, the launch-2
    split's state slots; every sequence padded to whole chunks, each piece
    256-byte aligned. Zero when the call routes to the recurrent kernel
    (sequences of at most xe3p_prefill_recurrent_max_tokens(B * s.HV, state_dtype, fused_gating)
    tokens, K in {32, 64, 128}); recurrent=False for a call that never routes there
    (chunk_gated_delta_rule_with_conv)."""
    if max_seqlen is None:
        max_seqlen = T // B
    if (
        recurrent
        and 1
        <= max_seqlen
        <= xe3p_prefill_recurrent_max_tokens(B * s.HV, state_dtype, fused_gating)
        and s.K in (32, 64, 128)
    ):
        return 0
    rows = (T + B * (CHUNK - 1)) // CHUNK * CHUNK
    split = -(-max_seqlen // CHUNK) >= 2 * 128  # kCpMinSegmentChunks
    pieces = (
        s.HV * rows * CHUNK * e,
        s.H * rows * CHUNK * e,
        s.HV * rows * 4,
        2 * s.H * rows * 4,
        2 * B * s.HV * s.V * s.K * 4 if split else 0,
        3 * (B + 1) * 4,
        s.HV * rows * 4,
    )
    return sum(-(-p // 256) * 256 for p in pieces)
