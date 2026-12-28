# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""GDN op benchmark: the causal conv1d front-end, the gated delta rule, and both
as one layer, with the gating fused into the kernel (default) or precomputed
(--gdn-core). One row per case: time, bandwidth, reference check, memory.

  phase       op     call
  prefill     conv   causal_conv1d_fn (SiLU, q/k/v split)
              gdn    chunk_gated_delta_rule
              layer  conv, then gdn
  decode      conv   causal_conv1d_update (SiLU)
              gdn    gated_delta_rule_decode
              layer  conv, then gdn
              with_conv  gated_delta_rule_decode_with_conv (--ops with_conv)
  decode_mtp  conv   causal_conv1d_update, speculative (B sequences x T tokens)
              gdn    gated_delta_rule_mtp (B sequences x T tokens)
              verify gated_delta_rule_verify (B sequences x T tokens; --ops verify)

Fused (default): raw a/b in, g and beta formed in the kernel (A_log = dt_bias = 0),
q/k L2-normalized in the GDN kernel (--l2norm gdn) or in the conv (--l2norm conv).
Conv inputs use vLLM's layouts; conv_backend says which conv kernel ran. The
conv-state pool is in the activation dtype or, with --conv-state-dtype float32,
float32 (Xe3p, bfloat16 input); a conv call the op declines for that pool is
UNSUPPORTED. The MTP conv state has taps + T - 1 columns, the previous step
having accepted one token.
--gdn-core (Xe3p): gdn and verify only, the recurrence alone. g = exp(-softplus(a)) and
beta = sigmoid(b) in float32 and unit-norm q/k are made before the call; decode
and MTP update a pool-mode state in place. A recurrent kernel without the
precomputed gate policy fails the run (FUSED_KERNEL).
--state-dtype bfloat16: the recurrent state in bf16 (prefill's initial and final
state, the decode / MTP pool), as vLLM's --mamba-ssm-cache-dtype bfloat16 keeps
it; the check's reference starts from the same rounded values.
--ops verify: the speculative verify op with its replay log, packed as vLLM
calls it (one varlen sequence, cu_seqlens); a pool slot per sequence, no
checkpoint slots, a log entry per draft token. Each timed call first replays
the T - 1 entries the call before it logged (every draft accepted, the most log
reading a step does). Fused gating, or --gdn-core's precomputed gates; bfloat16
q/k/v, K 128, T 2 to 8.
Decode passes its state as a serving engine does (--decode-state pool, the
default): a pool and int32 slot ids made once; --decode-state direct passes the
dense state= form instead.

Gates of the prefill gdn and layer rows (--gate-mode, a list; decode, MTP and conv
rows take none and say "-"): raw (default) is the gating above, about 51 nats of
decay per 64-token chunk, which keeps every chunk on the Xe3p chunk kernel's
factored decay path. pregen draws float32 gates
g_log = -scale * U[0, 1) (--pregen-gate-scale, default 5) and beta = U[0, 1),
and passes g = exp(g_log) with the gating off (gating column: precomputed): about
157 nats per chunk at scale 5, so nearly every chunk takes the exact path, which
costs more. An exact chunk uses block pivots while none of its 16-token blocks decays
by more than 80 nats (about 37 a block at scale 5), else the per-element mask (from
about scale 11). d_p50_nats and exact_pct report what the kernel was given: the median
chunk decay D = a[0] - g_last (the log-gates of a chunk's tokens after the first,
summed) and the share of (chunk, v-head) pairs with D > 128, the exact path's
threshold. They stay empty on a failed row and on a row whose call runs no kernel
with these paths (another backend, the recurrent kernel for short sequences, or the
single-launch prefill). To time the exact path alone, run --gdn-core --gate-mode
raw,pregen on a shape with the columns filled: both rows then make the same call on
the same shapes, with different gates. Without --gdn-core the
raw row also forms its gates in the kernel, which the pregen row does not.

Shapes: one by default (--HV, --prefill-T, --decode-num-seqs, --decode-tokens).
--sweep: Hk 16, Hv 32/48/128, prefill B 1-64 x S 1-32768, decode B 1-1024.
--gdn-core --sweep: Hk 8, Hv 24/32, prefill B 1/8 x S 1024-102400, decode and
--decode-tokens MTP at B 1-1024. K = V = 128.

Timing: the call's device time through ``benchmarks.utils.bench_gpu_time``
(``--timer profiler`` by default: the span of every kernel it launches), median /
p20 / p80 of --iters calls, each after a cold-L2 sweep (``--l2-flush``). Opt-in
--e2e adds the host-clock round trip (e2e_us) and issue time (host_us) of
--e2e-iters calls, measured for every case before the first profile.
With ``--l2-flush clean``, writeback_us is the write-back of what the call itself
left dirty in L2, which the kernels after it pay in a model: the median over
untimed calls after the timed ones (``benchmarks.utils.writeback_calls``). Empty
with the dirty sweep, where the timed call already pays for the dirty lines it
evicts. A row costs a model between median_us and median_us + writeback_us.

Checks: GDN against an FP32 Triton recurrence, conv against a torch reference,
in pieces of --check-piece-mb (--no-check, --check-max-tokens). A case whose
estimated footprint exceeds --mem-fraction of device memory is SKIP_MEM.

Usage:
  python benchmarks/benchmark_op_gdn.py
  python benchmarks/benchmark_op_gdn.py --sweep --csv fused.csv
  python benchmarks/benchmark_op_gdn.py --gdn-core --sweep --csv gdn_core.csv
  python benchmarks/benchmark_op_gdn.py --gdn-core --sweep --scenario decode --num-v-heads 32
  python benchmarks/benchmark_op_gdn.py --sweep --scenario decode --state-dtype bfloat16
  python benchmarks/benchmark_op_gdn.py --scenario decode --decode-tokens 1 --e2e
  python benchmarks/benchmark_op_gdn.py --gdn-core --scenario prefill --gate-mode raw,pregen
  python benchmarks/benchmark_op_gdn.py --scenario decode --decode-tokens 1 --ops conv --conv-state-dtype float32
  python benchmarks/benchmark_op_gdn.py --scenario decode --decode-tokens 4 --decode-num-seqs 16 --mtp-verify
  python benchmarks/benchmark_op_gdn.py --sweep --scenario decode --ops verify --decode-tokens 4
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from functools import partial
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

try:
    from benchmarks.gdn_bench_common import (
        e2e_calls,
        profile_kernels,
        verify_slots,
        xe3p_prefill_recurrent_max_tokens,
        xe3p_prefill_workspace_bytes,
    )
    from benchmarks.regression import reporter
    from benchmarks.utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        get_l2_flush_size,
        l2_state,
        quantiles as _quantiles,
        writeback_bytes,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
except ModuleNotFoundError:
    from gdn_bench_common import (
        e2e_calls,
        profile_kernels,
        verify_slots,
        xe3p_prefill_recurrent_max_tokens,
        xe3p_prefill_workspace_bytes,
    )
    from regression import reporter
    from utils import (
        add_bench_args,
        bench_gpu_time,
        bench_kwargs,
        bench_mode_line,
        get_l2_flush_size,
        l2_state,
        quantiles as _quantiles,
        writeback_bytes,
        writeback_calls,
        writeback_cell,
        writeback_median,
    )
from deepklox.gdn_interface import (
    _prefill_backend,
    causal_conv1d_fn,
    causal_conv1d_update,
    chunk_gated_delta_rule,
    gated_delta_rule_decode,
    gated_delta_rule_mtp,
    gated_delta_rule_verify,
    gated_delta_rule_verify_state_size,
    prepack_causal_conv1d_weight,
)

L2NORM_EPS = 1e-6
CHUNK = 64

# --sweep grid: Hk 16, K = V = 128, d_conv 4.
_SWEEP_NUM_K_HEADS = 16
_SWEEP_HEAD_K_DIM = 128
_SWEEP_HEAD_V_DIM = 128
_SWEEP_D_CONV = 4
_SWEEP_NUM_V_HEADS = [32, 48, 128]
_SWEEP_PREFILL_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64]
_SWEEP_PREFILL_SEQ_LENS = [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
]
_SWEEP_DECODE_BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# --gdn-core --sweep grid: Hk 8, K = V = 128.
_GDN_CORE_NUM_K_HEADS = 8
_GDN_CORE_NUM_V_HEADS = [24, 32]
_GDN_CORE_PREFILL_BATCH_SIZES = [1, 8]
_GDN_CORE_PREFILL_SEQ_LENS = [
    1024,
    2048,
    2458,
    4096,
    8192,
    16384,
    19661,
    32768,
    76800,
    102400,
]
_GDN_CORE_DECODE_BATCH_SIZES = [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024]

# --gdn-core: every recurrent GDN kernel in the trace must carry this gate policy
# (the chunked prefill kernels take the gates as a runtime argument).
_RECURRENT_KERNEL = "RecurrentGdn"
_PRECOMPUTED_GATES = "GatesTokenMajorPrecomputedFp32"
# Launch 2 of the Xe3p two-launch prefill, the kernel with the factored and exact
# decay paths; the single-launch prefill applies every decay per element.
_DECAY_PATH_KERNEL = "ChunkFwdOKernel"

# Kernel-name fragments of the sycl-tla conv front-end on Xe3p: the chunked
# prefill, the shared conv1d update and single-token kernels, and the conv MTP
# kernel (its namespace holds no GDN kernel).
_XE3P_CONV_KERNELS = (
    "ChunkConv",
    "ConvUpdatePlain",
    "CausalConv1dUpdateKernel",
    "CausalConv1dFwdSingleTokenKernel",
    "gdn::mtp_detail::Kernel",
)

# The op's messages for a conv call it does not serve with a float32 pool
# (csrc/gdn/common/gdn_conv.cpp): the dtype rule and the Xe3p capability checks.
_CONV_DECLINED = (
    "conv_state must have the same dtype as x",
    "conv_states must have the same dtype as x",
    "causal_conv1d_update on Xe3p supports bf16 x",
    "causal_conv1d_fn on Xe3p supports bf16 x",
)
_CONV_KERNEL_HINTS = ("Conv", "conv")


def _int_list(s):
    return [int(x) for x in str(s).split(",") if x.strip() != ""]


def _str_list(s):
    return [x.strip() for x in str(s).split(",") if x.strip() != ""]


def _is_oom(exc):
    return "OutOfMemory" in type(exc).__name__ or "out of memory" in str(exc).lower()


class FusedKernel(RuntimeError):
    """--gdn-core: the trace shows a recurrent kernel that forms the gates itself."""


# ----------------------------------------------------------------------------
# Triton reference: token-by-token recurrence, state kept in FP32 registers.
# Layouts: q/k [T,H,K], v [T,HV,V], g/beta [T,HV] fp32, h0/ht [N,HV,K,V] fp32.
# ----------------------------------------------------------------------------
@triton.jit
def gdn_recurrent_ref_kernel(
    q,
    k,
    v,
    g,
    beta,
    h0,
    o,
    ht,
    cu_seqlens,
    scale,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    USE_L2NORM: tl.constexpr,
    EPS: tl.constexpr,
):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    i_n = i_nh // HV
    i_hv = i_nh % HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    eos = tl.load(cu_seqlens + i_n + 1).to(tl.int64)

    o_k = tl.arange(0, BK)
    o_v = i_v * BV + tl.arange(0, BV)
    m_k = o_k < K
    m_v = o_v < V
    m_h = m_k[:, None] & m_v[None, :]
    p_h = i_nh.to(tl.int64) * K * V + o_k[:, None] * V + o_v[None, :]
    b_h = tl.load(h0 + p_h, mask=m_h, other=0.0).to(tl.float32)

    for t in range(bos, eos):
        b_q = tl.load(q + (t * H + i_h) * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_k = tl.load(k + (t * H + i_h) * K + o_k, mask=m_k, other=0.0).to(tl.float32)
        b_v = tl.load(v + (t * HV + i_hv) * V + o_v, mask=m_v, other=0.0).to(tl.float32)
        b_g = tl.load(g + t * HV + i_hv).to(tl.float32)
        b_beta = tl.load(beta + t * HV + i_hv).to(tl.float32)
        if USE_L2NORM:
            b_q = b_q / tl.sqrt(tl.sum(b_q * b_q) + EPS)
            b_k = b_k / tl.sqrt(tl.sum(b_k * b_k) + EPS)
        b_q = b_q * scale
        b_h = b_h * tl.exp(b_g)
        b_v = b_beta * (b_v - tl.sum(b_h * b_k[:, None], 0))
        b_h = b_h + b_k[:, None] * b_v[None, :]
        b_o = tl.sum(b_h * b_q[:, None], 0)
        tl.store(o + (t * HV + i_hv) * V + o_v, b_o, mask=m_v)

    tl.store(ht + p_h, b_h, mask=m_h)


def gdn_recurrent_ref(q, k, v, g, beta, h0, cu_seqlens, scale, use_l2norm, ht=None):
    """Returns (o [T,HV,V] fp32, ht [N,HV,K,V] fp32). `ht` may be given, h0
    itself included: each program reads its block of h0 before it writes the
    same block of ht, so the state then advances in place."""
    T, H, K = q.shape
    HV, V = v.shape[1], v.shape[2]
    N = cu_seqlens.numel() - 1
    assert HV % H == 0
    o = torch.empty(T, HV, V, dtype=torch.float32, device=q.device)
    if ht is None:
        ht = torch.empty(N, HV, K, V, dtype=torch.float32, device=q.device)
    assert ht.dtype == torch.float32 and ht.is_contiguous()
    BK = triton.next_power_of_2(K)
    BV = min(32, triton.next_power_of_2(V))
    grid = (triton.cdiv(V, BV), N * HV)
    gdn_recurrent_ref_kernel[grid](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.float().contiguous(),
        beta.float().contiguous(),
        h0.float().contiguous(),
        o,
        ht,
        cu_seqlens.contiguous(),
        scale,
        H=H,
        HV=HV,
        K=K,
        V=V,
        BK=BK,
        BV=BV,
        USE_L2NORM=use_l2norm,
        EPS=L2NORM_EPS,
    )
    return o, ht


def conv_ref(x, state, weight, silu=True, with_state=True, history_dtype=None):
    """Causal depthwise conv in float32: x [..., dim, T], state [..., dim, taps],
    weight [dim, W] -> (y [..., T, dim], the last taps inputs, or None without
    `with_state`); leading dims are sequences. Windows chained through that
    state give the same y. `history_dtype`: the state is read rounded to it, as
    the Xe3p kernel reads a float32 pool for bf16 x; taps carried into the
    returned state keep their value."""
    hist = torch.cat([state.float(), x.float()], dim=-1)
    if history_dtype is not None:
        taps = state.size(-1)
        hist[..., :taps] = hist[..., :taps].to(history_dtype)
    T, W = x.size(-1), weight.size(1)
    w = weight.float()
    y = w[:, :1] * hist[..., :T]
    for j in range(1, W):
        y += w[:, j : j + 1] * hist[..., j : j + T]
    if silu:
        y = F.silu(y)
    last = hist[..., hist.size(-1) - (W - 1) :].clone() if with_state else None
    if with_state and history_dtype is not None and T < taps:
        last[..., : taps - T] = state[..., T:]
    return y.transpose(-1, -2), last


def gate_from_raw(a, A_log, dt_bias):
    """g_log = -exp(A_log) * softplus(a + dt_bias), as computed in-kernel."""
    return -A_log.float().exp() * F.softplus(a.float() + dt_bias.float())


def precomputed_gates(a, b):
    """--gdn-core: the fused kernel's gates at A_log = dt_bias = 0, float32:
    g = exp(-softplus(a)) (exp space) and beta = sigmoid(b)."""
    return torch.exp(-F.softplus(a.float())).contiguous(), torch.sigmoid(
        b.float()
    ).contiguous()


def pregen_gates(shape, HV, device, scale):
    """--gate-mode pregen: float32 gates g_log = -scale * U[0, 1) (log space)
    and beta = U[0, 1) (post-sigmoid)."""
    g_log = torch.rand(*shape, HV, dtype=torch.float32, device=device).mul_(-scale)
    beta = torch.rand(*shape, HV, dtype=torch.float32, device=device)
    return g_log, beta


def log_gates(a, A_log, dt_bias):
    """The reference's log-space g from the op's gate input: raw a, or the
    precomputed exp-space g when A_log is None."""
    if A_log is None:
        return a.float().log()
    return gate_from_raw(a, A_log, dt_bias)


def ref_gates(a, b, A_log, dt_bias):
    """The reference's log-space g and beta from the op's inputs: raw a/b, or
    the precomputed g/beta when A_log is None (--gdn-core, --gate-mode pregen)."""
    beta = b.float() if A_log is None else b.float().sigmoid()
    return log_gates(a, A_log, dt_bias), beta


# The chunk decay (nats) past which the Xe3p chunk kernel's launch 2 leaves the
# factored path for the exact one (kFactoredDecayMax). An exact chunk then uses
# block pivots while no 16-token block decays by more than 80 nats, else the
# per-element mask; exact_pct counts both. tests/gdn/test_gdn_prefill_exact_path.py
# checks this value and CHUNK against the kernel sources.
EXACT_DECAY_NATS = 128.0
# --pregen-gate-scale's limit: the Xe3p chunk kernel raises a precomputed gate
# below kGateFloor = 1e-30 (e^-69.08) to that floor before taking its log, so past
# a scale of 69 the kernel and the reference would run on different gates. The
# exact-path test checks this value against kGateFloor too.
MAX_PREGEN_GATE_SCALE = 69.0


def chunk_decay_stats(a, A_log, dt_bias, B, S):
    """(median D, percent of D > EXACT_DECAY_NATS) over every (chunk, v-head) of
    B sequences of S tokens, D = a[0] - g_last the chunk's decay in nats: minus
    the log-gates of its tokens after the first. A sequence is chunked from its
    own first token. A short last chunk counts as well: the kernel runs it on a
    decay path too (a 1-token tail has D = 0, factored). The exact-path test's
    _chunk_paths leaves it out, since only a full chunk's path follows from the
    bounds of its gates."""
    g = log_gates(a, A_log, dt_bias).view(B, S, -1)  # [B, S, HV]
    full = S // CHUNK
    decays = []  # summed, then negated: no [T, HV] copy
    if full:
        decays.append(
            g[:, : full * CHUNK].reshape(B, full, CHUNK, -1)[:, :, 1:].sum(2).neg_()
        )
    if S % CHUNK:
        decays.append(g[:, full * CHUNK + 1 :].sum(1, keepdim=True).neg_())
    d = torch.cat(decays, dim=1).flatten()
    p50, exact = torch.stack(
        [d.median(), (d > EXACT_DECAY_NATS).float().mean()]
    ).tolist()
    return p50 + 0.0, 100.0 * exact  # + 0.0: no "-0" for D = 0


def l2norm(x):
    x = x.float()
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + L2NORM_EPS)


def check_piece_bytes(total, row, piece):
    """The fp32 bytes of the largest piece Check.add compares at once, of a
    `total`-byte comparison whose dim-0 rows are `row` bytes."""
    row = max(1, row)
    return min(total, max(1, piece // row) * row)


def state_check_bytes(total, row, piece, state_dtype):
    """What Check.add holds at once when it compares a state: the difference
    piece and, for a state that is not float32, the fp32 copy of the op's piece."""
    piece_bytes = check_piece_bytes(total, row, piece)
    return blocks(*(piece_bytes,) * (1 if state_dtype == torch.float32 else 2))


class Check:
    """err_ratio (RMS(ref - out) / RMS(ref)) and max |ref - out| of one output,
    fed with add() and compared in dim-0 pieces of at most `piece` fp32 bytes."""

    def __init__(self, name, piece):
        self.name, self.piece = name, piece
        self.sq_err = self.sq_ref = self.max_abs = 0.0
        self.n = 0

    def add(self, ref, out):
        rows = max(1, self.piece // (4 * max(1, math.prod(ref.shape[1:]))))
        for i in range(0, ref.size(0), rows):
            r = ref[i : i + rows].float()
            d = r - out[i : i + rows].float()
            self.sq_err += torch.linalg.vector_norm(d).item() ** 2
            self.sq_ref += torch.linalg.vector_norm(r).item() ** 2
            m = torch.linalg.vector_norm(d, ord=math.inf).item()
            if m != m or m > self.max_abs:  # a NaN stays
                self.max_abs = m
            self.n += d.numel()
            del r, d  # before the next piece's

    def report(self, tol):
        n = max(self.n, 1)
        ratio = math.sqrt(self.sq_err / n) / (math.sqrt(self.sq_ref / n) + 1e-12)
        ok = math.isfinite(self.max_abs) and ratio <= tol
        print(
            f"          check {self.name:<6} err_ratio {ratio:.3e} max_abs "
            f"{self.max_abs:.3e} (tol {tol:.0e}) {'PASS' if ok else 'FAIL'}"
        )
        return ok


def report_check(args, name, ref, out, tol):
    check = Check(name, args.check_piece_mb << 20)
    check.add(ref, out)
    return check.report(tol)


# ----------------------------------------------------------------------------
# Min-IO byte models
# ----------------------------------------------------------------------------
def gdn_io_bytes(T, H, HV, K, V, N, dtype, gate_dtype, state_dtype=torch.float32):
    """q,k,v,o (activation dtype) + a,b (gate_dtype) + state read + write
    (state_dtype)."""
    e = torch.finfo(dtype).bits // 8
    ge = torch.finfo(gate_dtype).bits // 8
    se = torch.finfo(state_dtype).bits // 8
    return (
        2 * T * H * K * e
        + 2 * T * HV * V * e
        + 2 * T * HV * ge
        + 2 * N * HV * K * V * se
    )


def conv_io_bytes(T, dim, W, N, dtype, read_seqs, state_dtype, write_cols=None):
    """x read + y write + weights + the conv state write of N sequences and the
    read of the `read_seqs` that continue a history, the state in `state_dtype`:
    the taps (W - 1) columns are read, `write_cols` (default the taps) written."""
    e = torch.finfo(dtype).bits // 8
    se = torch.finfo(state_dtype).bits // 8
    taps = W - 1
    cols = taps if write_cols is None else write_cols
    return 2 * T * dim * e + dim * W * e + (N * cols + read_seqs * taps) * dim * se


# ----------------------------------------------------------------------------
# Timing
# ----------------------------------------------------------------------------
def conv_backend(kernels):
    names = [k for k, _ in kernels]
    if any(h in n for n in names for h in _XE3P_CONV_KERNELS):
        return "sycl-tla"
    if any(h in n for n in names for h in _CONV_KERNEL_HINTS):
        return "native"
    return "-"


def assert_gdn_core(names):
    fused = [k for k in names if _RECURRENT_KERNEL in k and _PRECOMPUTED_GATES not in k]
    if fused:
        raise FusedKernel(
            f"a recurrent kernel without precomputed gates ran: {fused[0][:160]}"
        )


def finish(row, fn, args, nbytes, ntok, timing):
    """Time one case: "device" times the call with bench_gpu_time into median_us /
    p20_us / p80_us (prefill: launch 1 + launch 2); "e2e" (the --e2e pass) fills
    e2e_us / e2e_p20_us / e2e_p80_us and host_us."""
    fn()  # a shape's first launch stays untimed
    torch.xpu.synchronize(args.device)
    if timing == "e2e":
        e2e, host = e2e_calls(
            fn, args.e2e_iters, args.device, args.l2_flush, cold_l2=not args.hot_l2
        )
        med, p20, p80 = _quantiles(e2e)
        row.update(
            e2e_us=med, e2e_p20_us=p20, e2e_p80_us=p80, host_us=_quantiles(host)[0]
        )
        return row
    kernels = profile_kernels(fn, args.device, args.l2_flush)
    if args.gdn_core:
        assert_gdn_core([k for k, _ in kernels])
    if "d_p50_nats" in row and not any(_DECAY_PATH_KERNEL in k for k, _ in kernels):
        del row["d_p50_nats"], row["exact_pct"]  # no decay path ran
    med, p20, p80 = (
        ms * 1e3 for ms in _quantiles(bench_gpu_time(fn, **bench_kwargs(args)))
    )
    writeback = writeback_calls(fn, args, args.device, args.iters)
    row.update(
        timer=args.timer,
        status="CHECK_FAIL" if row.get("check") == "FAIL" else "OK",
        median_us=med,
        p20_us=p20,
        p80_us=p80,
        writeback_us=writeback_median(writeback),
        mtok_s=ntok / med,
        io_mib=nbytes / 2**20,
        bw_gbs=nbytes / med / 1e3,
        kernels="; ".join(
            f"{k[:60]}={us:.1f}" for k, us in kernels[: args.top_kernels]
        ),
    )
    if row["op"] not in ("gdn", "verify"):
        row["conv_backend"] = conv_backend(kernels)
    return row


# ----------------------------------------------------------------------------
# Shapes and tensors
# ----------------------------------------------------------------------------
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
        """[B, dim] -> contiguous q/k/v [B, 1, H, D]."""
        qd = self.H * self.K
        q, k, v = y.split([qd, qd, self.HV * self.V], dim=-1)
        return (
            q.reshape(-1, 1, self.H, self.K).contiguous(),
            k.reshape(-1, 1, self.H, self.K).contiguous(),
            v.reshape(-1, 1, self.HV, self.V).contiguous(),
        )


def conv_state_cols(s, T):
    """Conv-state columns: the taps (W - 1), plus T - 1 of rollback room for an
    MTP step of T tokens."""
    return s.W - 2 + T


def dtype_name(dtype):
    return str(dtype).removeprefix("torch.")


def vllm_conv_state(pool, s, dtype, device, random=False, cols=None):
    """Logical [pool, dim, cols] view of a dense [pool, cols, dim] allocation;
    cols defaults to the taps (W - 1)."""
    make = torch.randn if random else torch.zeros
    cols = s.W - 1 if cols is None else cols
    return make(pool, cols, s.dim, dtype=dtype, device=device).transpose(1, 2)


def gate_inputs(shape, HV, device, a_scale=1.0):
    a = torch.randn(*shape, HV, dtype=torch.float32, device=device) * a_scale
    b = torch.rand(*shape, HV, dtype=torch.float32, device=device)
    A_log = torch.zeros(HV, dtype=torch.float32, device=device)
    dt_bias = torch.zeros(HV, dtype=torch.float32, device=device)
    return a, b, A_log, dt_bias


def device_memory(device):
    return torch.xpu.get_device_properties(torch.device(device)).total_memory


# fp32 size of one piece of a reference check (--check-piece-mb).
CHECK_PIECE_MB = 256

# Left out of the estimates: offsets, gate parameters, index arrays, allocator rounding.
SMALL_TENSOR_BYTES = 1 << 20

# The caching allocator keeps a block's unused tail of up to 1 MiB, so a tensor
# over 1 MiB can count up to 1 MiB more than its size.
BLOCK_TAIL_BYTES = 1 << 20


def blocks(*sizes):
    """The most tensors of these sizes can count as allocated."""
    return sum(n + (BLOCK_TAIL_BYTES if n > BLOCK_TAIL_BYTES else 0) for n in sizes)


def xe3p_prefill_routes_to_recurrent(B, max_seqlen, s, state_dtype, fused_gating):
    """Whether the op surely sends a prefill of B sequences of at most max_seqlen
    tokens to the recurrent kernel instead of the chunk kernel
    (can_run_chunk_gated_delta_rule_recurrent in csrc/gdn/xe_3/gdn_prefill_xe3.cpp)."""
    cutoff = xe3p_prefill_recurrent_max_tokens(B * s.HV, state_dtype, fused_gating)
    return 1 <= max_seqlen <= cutoff and s.K in (32, 64, 128)


def runs_chunk_kernel(B, S, s, device, state_dtype, fused_gating, host_offsets=True):
    """Whether a prefill of B sequences of S tokens can run the Xe3p chunk kernel,
    the one with the factored and exact decay paths: not on another backend, and
    not when the op surely routes it to the recurrent kernel (never a batch of two
    or more without `host_offsets`). Whether the single launch or the recurrent
    kernel took it shows only in the trace (finish)."""
    if _prefill_backend(device) != "xe3p":
        return False
    if not host_offsets and B > 1:
        return True
    return not xe3p_prefill_routes_to_recurrent(B, S, s, state_dtype, fused_gating)


def prefill_check_window(B, S, s, piece):
    """Tokens of each sequence one window of the prefill GDN check covers, all
    B sequences at once: the window's fp32 reference o fills at most `piece`
    bytes (one token at least)."""
    return max(1, min(S, piece // (B * s.HV * s.V * 4)))


def conv_check_window(S, s, piece):
    """Tokens one window of the prefill conv check covers, one sequence at a
    time: the window's fp32 conv output fills at most `piece` bytes."""
    return max(1, min(S, piece // (s.dim * 4)))


def prefill_gdn_check_bytes(B, S, s, e, piece, state_dtype=torch.float32):
    """What check_prefill_gdn adds at its peak on top of the case and h0: per
    window, copies of q/k/v and the gates (unless the window is contiguous), the
    fp32 gates, the reference o and one Check piece; then the state comparison."""
    n = prefill_check_window(B, S, s, piece)
    copy = B > 1 and n < S
    gate = B * n * s.HV * 4
    ow = B * n * s.HV * s.V * 4
    qkv = (B * n * s.H * s.K * e,) * 2 + (B * n * s.HV * s.V * e,) if copy else ()
    state = B * s.HV * s.K * s.V * 4
    po = check_piece_bytes(ow, n * s.HV * s.V * 4, piece)
    return max(
        blocks(*(gate,) * (3 if copy else 2)),  # a, a + dt_bias, softplus
        blocks(*qkv, gate, gate, ow),  # the reference running
        blocks(gate, ow, po, po),
        state_check_bytes(state, s.HV * s.K * s.V * 4, piece, state_dtype),
    )


def prefill_mem_bytes(
    B,
    S,
    s,
    dtype,
    ops,
    check=False,
    conv_norm=False,
    piece=CHECK_PIECE_MB << 20,
    state_dtype=torch.float32,
    conv_state_dtype=None,
    fused_gating=True,
    host_offsets=True,
):
    """Peak device bytes of prefill_case for `ops` ({op}): its tensors, the q/k/v
    a conv call returns, the Xe3p workspace, the check's temporaries (`check`)
    and normalizing q/k before the call (`conv_norm`: --l2norm conv or
    --gdn-core). The conv state is in `conv_state_dtype` (default `dtype`).
    Without `host_offsets` a batch of two or more sequences never takes the
    tiny route, so it always needs the workspace. The caller adds the flush
    buffer (2x L2); est_gib is compared with peak_gib."""
    T = B * S
    e = torch.finfo(dtype).bits // 8
    se = torch.finfo(conv_state_dtype or dtype).bits // 8
    state = B * s.HV * s.K * s.V * 4  # h0, the reference's fp32 state
    op_state = state * torch.finfo(state_dtype).bits // 32
    qk32 = T * s.H * s.K * 4  # q or k in fp32
    need = run = 0
    if ops & {"conv", "layer"}:
        # The [dim, T] input, the weight and its prepacked copy, the conv state,
        # and the q/k/v each call returns.
        need += 2 * T * s.dim * e + 2 * s.dim * s.W * e + B * (s.W - 1) * s.dim * se
        if check and "conv" in ops:
            # The fp32 conv states per sequence, plus the larger of one window
            # (conv_ref's history, output and product, or a reference q/k/v and
            # a Check piece) and the final conv-state comparison.
            n = conv_check_window(S, s, piece)
            y = n * s.dim * 4
            qd, vd = n * s.H * s.K * 4, n * s.HV * s.V * 4
            win = max(
                blocks((n + s.W - 1) * s.dim * 4, y, y),
                blocks(y, *(qd,) * (3 if conv_norm else 2)),
                blocks(y, vd, vd),
            )
            cs = B * (s.W - 1) * s.dim * 4
            pc = check_piece_bytes(cs, (s.W - 1) * s.dim * 4, piece)
            need += cs + max(win, blocks(cs, pc, pc))
    if ops & {"gdn", "layer"}:
        # fp32 a/b, the state in and out, o; the op's workspace while it runs,
        # or, if larger, the fp32 h0 next to the state in before ht exists
        # (state - op_state above the two: none for a float32 state).
        need += 2 * T * s.HV * 4 + 2 * op_state + T * s.HV * s.V * e
        run = max(
            xe3p_prefill_workspace_bytes(
                T,
                B,
                s,
                e,
                recurrent=host_offsets or B == 1,
                state_dtype=state_dtype,
                fused_gating=fused_gating,
            ),
            state - op_state,
        )
    if "gdn" in ops:
        need += (2 * T * s.H * s.K + T * s.HV * s.V) * e  # independent q/k/v
        if check:
            # h0, kept through the call; then the larger of the workspace, freed
            # when the call returns, and the check, which advances h0 in place.
            run = state + max(
                run, prefill_gdn_check_bytes(B, S, s, e, piece, state_dtype)
            )
        if conv_norm:
            # Normalizing q, then k, before the first call: fp32 temporaries
            # next to q/k (and h0 for the check), before the workspace exists.
            run = max(run, 2 * qk32 + T * s.H * 4 + (state if check else 0))
    return need + run + SMALL_TENSOR_BYTES


def decode_mem_bytes(
    B,
    T,
    s,
    dtype,
    op,
    check,
    conv_norm=False,
    piece=CHECK_PIECE_MB << 20,
    state_dtype=torch.float32,
    conv_state_dtype=None,
):
    """Peak device bytes of decode_case (op conv / gdn / layer / with_conv, T == 1; conv
    also T > 1, MTP) or mtp_case (op "mtp"): q/k/v, o, the gates, the state and
    decode's conv tensors (the conv state of taps + T - 1 columns in
    `conv_state_dtype`, default `dtype`), plus the largest transient: h0 (kept for a
    GDN check), the check's temporaries (`check`), or normalizing q/k
    (`conv_norm`: --l2norm conv or --gdn-core). The caller adds the flush buffer
    (2x L2)."""
    e = torch.finfo(dtype).bits // 8
    se = torch.finfo(conv_state_dtype or dtype).bits // 8
    n = B * T
    cols = conv_state_cols(s, T)
    state = B * s.HV * s.K * s.V * 4
    op_state = state * torch.finfo(state_dtype).bits // 32
    keep_h0 = check and op in ("gdn", "mtp")
    need = run = 0
    if op != "conv":  # the conv alone has no GDN tensors
        need = (
            n * (2 * s.H * s.K + 2 * s.HV * s.V) * e
            + 2 * n * s.HV * (4 + e)
            + op_state
            + (state if keep_h0 else 0)
        )
        run = 0 if keep_h0 else state  # h0 until the state is made
    if op != "mtp":
        need += (n + 2 * s.W) * s.dim * e + B * cols * s.dim * se
        if op != "gdn":
            # The conv output, and its contiguous q/k/v split for layer.
            need += (2 if op == "layer" else 1) * n * s.dim * e
    if keep_h0:
        # The reference state and o, plus the larger of its fp32 gates and a
        # Check piece of o or of the state.
        ow = n * s.HV * s.V * 4
        po = check_piece_bytes(ow, s.HV * s.V * 4, piece)
        run = blocks(state, ow) + max(
            blocks(n * s.HV * 4, n * s.HV * 4),
            blocks(po, po),
            state_check_bytes(state, s.HV * s.K * s.V * 4, piece, state_dtype),
        )
    elif check and op == "conv":
        # The fp32 initial conv state, the history (one column more) and the
        # reference output, then the larger of x in fp32, one tap's product or
        # the SiLU output, and the compared outputs: their copies (q/k/v, or q/k
        # normalized with --l2norm conv, and their fp32 temporaries) and a
        # Check piece pair. The expected state replaces the history.
        cs = B * cols * s.dim * 4
        y = n * s.dim * 4
        compare = max(
            check_piece_bytes(cs, cols * s.dim * 4, piece),
            check_piece_bytes(y, T * s.dim * 4, piece),
        )
        qk = (n * s.H * s.K * 4,) * 2 if conv_norm else ()
        run = max(
            run,
            blocks(cs, cs + B * s.dim * 4, y)
            + max(blocks(y), blocks(y, *qk, compare, compare)),
        )
        if conv_state_dtype == torch.float32 and dtype != torch.float32:
            # conv_ref rounds the fp32 history to x's dtype (history_dtype): that
            # temporary of the taps columns is live next to the initial state
            # and the history, before the reference output exists.
            run = max(run, blocks(cs, cs + B * s.dim * 4, B * (s.W - 1) * s.dim * e))
    elif check and op == "with_conv":
        # Both pools before and after the op, its output, and the chain's
        # conv output.
        cs = B * cols * s.dim * se
        run = max(
            run,
            blocks(op_state, op_state, cs, cs, n * s.HV * s.V * e, n * s.dim * e),
        )
    if conv_norm and op in ("gdn", "mtp"):
        # Normalizing q, then k, before the first call, as in prefill.
        run = max(run, 2 * n * s.H * s.K * 4 + n * s.H * 4)
    return need + run + SMALL_TENSOR_BYTES


def verify_mem_bytes(
    B,
    T,
    s,
    dtype,
    check,
    piece=CHECK_PIECE_MB << 20,
    state_dtype=torch.float32,
    gate_dtype=None,
):
    """Peak device bytes of verify_case: q/k/v, o, the gates in `gate_dtype`
    (None: q's dtype, the float32 ones they come from freed before the state
    exists), the pool,
    the log of B * (T - 1) entries and, with `check`, the fp32 state the
    reference advances in place, plus the largest transient: h0 before the pool
    holds it, or the check's float32 gates and reference output with the larger
    of a reference call's gathered inputs and the compared pieces (never live
    together). The caller adds the flush buffer (2x L2)."""
    e = torch.finfo(dtype).bits // 8
    n = B * T
    state = B * s.HV * s.K * s.V * 4
    log = B * (T - 1) * gated_delta_rule_verify_state_size(s.HV, s.V) * 4
    need = (
        n * (2 * s.H * s.K + 2 * s.HV * s.V) * e
        + 2 * n * s.HV * torch.finfo(gate_dtype or dtype).bits // 8
        + state * torch.finfo(state_dtype).bits // 32
        + log
        + (state if check else 0)
    )
    run = state  # h0 until the pool holds it
    if check:
        ow = n * s.HV * s.V * 4
        po = check_piece_bytes(ow, s.HV * s.V * 4, piece)
        gathered = blocks(
            n * s.H * s.K * e,
            n * s.H * s.K * e,
            n * s.HV * s.V * e,
            n * s.HV * 4,
            n * s.HV * 4,
        )
        run = blocks(n * s.HV * 4, n * s.HV * 4, ow) + max(  # h0 is in `need`
            gathered,
            blocks(po, po),
            state_check_bytes(state, s.HV * s.K * s.V * 4, piece, state_dtype),
        )
    return need + run + SMALL_TENSOR_BYTES


def skip_mem(row, need, args):
    total = device_memory(args.device)
    row["est_gib"] = need / 2**30
    if need <= args.mem_fraction * total:
        return False
    row.update(
        status="SKIP_MEM",
        note=f"needs ~{need / 2**30:.1f} GiB > {args.mem_fraction:.2f} x "
        f"{total / 2**30:.1f} GiB device memory",
    )
    return True


def base_row(phase, op, B, S, s, args, gate_mode="-"):
    if args.gdn_core:
        l2norm = "none"  # q/k arrive normalized
    else:
        # The fused MTP GDN op always normalizes q/k in-kernel.
        l2norm = (
            "gdn" if phase == "decode_mtp" and op in ("gdn", "verify") else args.l2norm
        )
    conv_state = (
        "-" if op in ("gdn", "verify") else dtype_name(args.conv_state_torch_dtype)
    )
    # Saved rows must tell pool from direct timings; mtp_case (MTP, gdn_core
    # decode) always passes an int32 pool.
    if op == "conv" or phase == "prefill":
        decode_state = "-"
    elif phase == "decode_mtp" or args.gdn_core:
        decode_state = "pool"
    else:
        decode_state = args.decode_state
    # pregen gates go in precomputed, with the in-kernel gating off.
    gating = "precomputed" if args.gdn_core or gate_mode == "pregen" else "fused"
    row = dict(
        phase=phase,
        op=op,
        gating=gating,
        gate_mode=gate_mode,
        batch_size=B,
        seq_len=S,
        num_tokens=B * S,
        d_conv=s.W,
        num_k_heads=s.H,
        num_v_heads=s.HV,
        head_k_dim=s.K,
        head_v_dim=s.V,
        dim=s.dim,
        l2norm=l2norm,
        state_dtype=args.state_dtype if op != "conv" else "-",
        decode_state=decode_state,
        conv_state_dtype=conv_state,
        l2_flush=l2_state(args),
        check="-",
        conv_backend="-",
    )
    if phase == "prefill" and args.no_host_offsets:
        row["host_offsets"] = "off"
    if phase == "prefill" and op != "gdn" and args.conv_history:
        row["conv_history"] = "on"
    return row


def probe_conv_declined(conv):
    """Call `conv` once for a conv-state pool not in x's dtype: the op declining
    a shape it serves only for a pool in x's dtype (a TORCH_CHECK with one of
    the _CONV_DECLINED messages) raises NotImplementedError (UNSUPPORTED)
    instead of ending the run; any other error still does. The timed calls run
    `conv` itself."""
    try:
        conv()
    except RuntimeError as exc:
        msg = (str(exc).splitlines() or [""])[0]
        if not any(m in msg for m in _CONV_DECLINED):
            raise
        raise NotImplementedError(msg) from exc


def want_check(args, ntok):
    return args.check and (
        args.check_max_tokens is None or ntok <= args.check_max_tokens
    )


# ----------------------------------------------------------------------------
# Prefill: causal_conv1d_fn / chunk_gated_delta_rule / both
# ----------------------------------------------------------------------------
def conv_history_check_bytes(args, op, check, B, s):
    """--conv-history: two copies of the conv-state pool in the conv check, the
    one it starts from and the written pool gathered in slot order."""
    if not (args.conv_history and check and op == "conv"):
        return 0
    return 2 * B * s.dim * (s.W - 1) * args.conv_state_torch_dtype.itemsize


def prefill_case(row, args, dtype, op, B, S, s, timing):
    device = args.device
    T = B * S
    conv_norm = args.l2norm == "conv"
    qk_normed = conv_norm or args.gdn_core  # q/k reach the GDN op normalized
    check = want_check(args, T)
    sd = getattr(torch, args.state_dtype)
    pregen = row["gate_mode"] == "pregen"
    fused_gating = not (args.gdn_core or pregen)
    if skip_mem(
        row,
        prefill_mem_bytes(
            B,
            S,
            s,
            dtype,
            {op},
            check,
            qk_normed,
            args.check_piece_mb << 20,
            sd,
            args.conv_state_torch_dtype,
            fused_gating=fused_gating,
            host_offsets=not args.no_host_offsets,
        )
        + get_l2_flush_size()
        + writeback_bytes(args)
        + conv_history_check_bytes(args, op, check, B, s),
        args,
    ):
        return row
    check = check and timing == "device"
    torch.manual_seed(0)
    # Each op allocates only what it runs on; prefill_mem_bytes adds up the same.
    x = weight = weight_tm = cstate = None
    if op != "gdn":
        # vLLM's mixed_qkv: in_proj output [T, dim] viewed as [dim, T].
        proj = torch.randn(T, s.dim, dtype=dtype, device=device)
        x = proj.transpose(0, 1)
        weight = torch.randn(s.dim, s.W, dtype=dtype, device=device) * 0.3
        # Prepacked once, as vLLM would at load.
        weight_tm = prepack_causal_conv1d_weight(weight)
        cstate = vllm_conv_state(
            B, s, args.conv_state_torch_dtype, device, random=args.conv_history
        )
    conv_slots = conv_history = cstate0 = None
    history_seqs = 0
    if args.conv_history and op != "gdn":
        # vLLM's call: slot ids, and new sequences mixed with continuing ones.
        conv_slots = torch.arange(B - 1, -1, -1, dtype=torch.int32, device=device)
        conv_history = torch.arange(B, device=device) % 2 == 0
        history_seqs = (B + 1) // 2  # the sequences conv_history continues
        if check and op == "conv":
            cstate0 = cstate.clone()
    qsl = torch.arange(0, T + 1, S, dtype=torch.int32, device=device)
    cu64 = qsl.to(torch.int64)
    # Host copies of the offsets let a batch of two or more sequences take the
    # tiny route, and the ops check the offsets from them. vLLM passes none
    # (--no-host-offsets).
    cu64_cpu = None if args.no_host_offsets else cu64.cpu()
    qsl_cpu = None if args.no_host_offsets else qsl.cpu()

    a = b = A_log = dt_bias = h0 = state0 = o = ht = None
    if op != "conv":
        if pregen:
            a, b = pregen_gates((T,), s.HV, device, args.pregen_gate_scale)
            a.exp_()  # g in exp space, as passed
            A_log = dt_bias = None
            row["note"] = (
                f"pregen gates: g_log = -{args.pregen_gate_scale:g} * U[0,1), "
                f"about {(CHUNK - 1) * args.pregen_gate_scale / 2:.0f} "
                f"nats per chunk"
            )
        else:
            a, b, A_log, dt_bias = gate_inputs((T,), s.HV, device)
            if args.gdn_core:
                (a, b), A_log, dt_bias = precomputed_gates(a, b), None, None
        # Once per row: the e2e and device passes draw the same seeded gates.
        if "d_p50_nats" not in row and runs_chunk_kernel(
            B,
            S,
            s,
            torch.device(device),
            sd,
            fused_gating,
            host_offsets=not args.no_host_offsets,
        ):
            row["d_p50_nats"], row["exact_pct"] = chunk_decay_stats(
                a, A_log, dt_bias, B, S
            )
        h0 = torch.randn(B, s.HV, s.K, s.V, dtype=torch.float32, device=device).mul_(
            0.01
        )
        # V-major [N,HV,V,K], in the state dtype.
        state0 = torch.empty(B, s.HV, s.V, s.K, dtype=sd, device=device).copy_(
            h0.transpose(-1, -2)
        )
        if not (check and op == "gdn"):
            h0 = None  # only the GDN check reads it
        elif sd is not torch.float32:
            h0.copy_(state0.transpose(-1, -2))  # the values the op reads
        o = torch.empty(T, s.HV, s.V, dtype=dtype, device=device)
        ht = torch.empty_like(state0)
    scale = s.K**-0.5

    def conv():
        return causal_conv1d_fn(
            x,
            weight,
            None,
            activation="silu",
            conv_states=cstate,
            cache_indices=conv_slots,
            has_initial_state=conv_history,
            query_start_loc=qsl,
            query_start_loc_cpu=qsl_cpu,
            apply_qkv_split=True,
            apply_l2norm=conv_norm,
            weight_tap_major=weight_tm,
            **s.head_kwargs(),
        )

    if op != "gdn" and args.conv_state_torch_dtype != dtype:
        probe_conv_declined(conv)
        if cstate0 is not None:
            cstate.copy_(cstate0)  # the probe advanced the history the check reads

    def gdn_kwargs():
        return dict(
            g=a,
            beta=b,
            scale=scale,
            initial_state=state0,
            output_final_state=True,
            cu_seqlens=cu64,
            cu_seqlens_cpu=cu64_cpu,
            use_qk_l2norm_in_kernel=not qk_normed,
            output=o,
            output_state=ht,
            use_fused_gdn_gating=A_log is not None,
            A_log=A_log,
            dt_bias=dt_bias,
        )

    def gdn(q, k, v):
        chunk_gated_delta_rule(q, k, v, **gdn_kwargs())

    conv_bytes = conv_io_bytes(
        T,
        s.dim,
        s.W,
        B,
        dtype,
        read_seqs=history_seqs,
        state_dtype=args.conv_state_torch_dtype,
    )
    gdn_bytes = gdn_io_bytes(T, s.H, s.HV, s.K, s.V, B, dtype, torch.float32, sd)
    ok = True

    if op == "conv":
        fn, nbytes = conv, conv_bytes
        if check:
            # Each call writes every sequence's last inputs into its slot, and
            # with no has_initial_state the next call reads them as history
            # (the declined-shape probe above is one such call); the reference
            # starts from zeros, or with --conv-history from cstate0.
            if cstate0 is None:
                cstate.zero_()
            got = conv()
            torch.xpu.synchronize()
            ok = check_prefill_conv(
                args,
                s,
                x,
                weight,
                cstate,
                got,
                B,
                S,
                conv_norm,
                cstate0,
                conv_slots,
                conv_history,
            )
            del got  # the timed calls return their own q/k/v
    else:
        if op == "gdn":
            # GDN alone: independent random q/k/v.
            q = torch.randn(T, s.H, s.K, dtype=dtype, device=device)
            k = torch.randn(T, s.H, s.K, dtype=dtype, device=device)
            v = torch.randn(T, s.HV, s.V, dtype=dtype, device=device)
            if qk_normed:
                # One at a time: the fp32 temporaries of one normalization.
                q = l2norm(q).to(dtype)
                k = l2norm(k).to(dtype)

            # The API call itself, arguments bound.
            fn = partial(chunk_gated_delta_rule, q, k, v, **gdn_kwargs())
            nbytes = gdn_bytes
        else:

            def fn():
                gdn(*conv())

            nbytes = conv_bytes + gdn_bytes
            q = k = v = None
        fn()
        torch.xpu.synchronize()
        if check and op == "gdn":
            ok = check_prefill_gdn(
                args, s, q, k, v, a, b, A_log, dt_bias, h0, o, ht, B, S, scale
            )
    if check and op != "layer":
        row["check"] = "PASS" if ok else "FAIL"
    return finish(row, fn, args, nbytes, T, timing)


def check_prefill_gdn(args, s, q, k, v, a, b, A_log, dt_bias, h0, o, ht, B, S, scale):
    """The output and final state against the reference, run on windows of
    prefill_check_window tokens of every sequence at once: h0 carries the fp32
    state from one window to the next and ends as the reference final state."""
    piece = args.check_piece_mb << 20
    n = prefill_check_window(B, S, s, piece)
    check_o, check_state = Check("o", piece), Check("state", piece)

    def window(x, t0, t1):
        # Tokens t0..t1 of every sequence, a copy unless the window is one
        # contiguous block (a single sequence, or whole sequences).
        return x.view(B, S, *x.shape[1:])[:, t0:t1].reshape(-1, *x.shape[1:])

    for t0 in range(0, S, n):
        t1 = min(S, t0 + n)
        cu = torch.arange(
            0, B * (t1 - t0) + 1, t1 - t0, dtype=torch.int32, device=q.device
        )
        g, beta = ref_gates(window(a, t0, t1), window(b, t0, t1), A_log, dt_bias)
        o_ref, _ = gdn_recurrent_ref(
            window(q, t0, t1),
            window(k, t0, t1),
            window(v, t0, t1),
            g,
            beta,
            h0,
            cu,
            scale,
            use_l2norm=not args.gdn_core,
            ht=h0,
        )
        check_o.add(
            o_ref.view(B, t1 - t0, s.HV, s.V), o.view(B, S, s.HV, s.V)[:, t0:t1]
        )
        del g, beta, o_ref
    check_state.add(h0, ht.transpose(-1, -2))
    ok = check_o.report(args.prefill_tol)
    return check_state.report(args.prefill_tol) and ok


def check_prefill_conv(
    args,
    s,
    x,
    weight,
    cstate,
    got,
    B,
    S,
    conv_norm,
    history=None,
    slots=None,
    has_history=None,
):
    """q/k/v and the conv state against the reference, one sequence at a time
    in windows of conv_check_window tokens, each starting from the previous
    window's last inputs. With ``history`` (the pool before the call), sequence
    i starts from slot ``slots[i]``'s history where ``has_history[i]``, else
    from zeros, and its state is read back from that slot."""
    piece = args.check_piece_mb << 20
    n = conv_check_window(S, s, piece)
    qd = s.H * s.K
    # Per output: its columns of the conv output, its heads, whether --l2norm
    # conv normalizes it.
    parts = (
        (0, qd, s.H, s.K, conv_norm),
        (qd, 2 * qd, s.H, s.K, conv_norm),
        (2 * qd, s.dim, s.HV, s.V, False),
    )
    checks = [Check(name, piece) for name in ("q", "k", "v")]
    states = []
    # A pool of another dtype is read rounded to x's, as the kernel reads it.
    history_dtype = (
        x.dtype if history is not None and history.dtype != x.dtype else None
    )
    for i in range(B):
        st = torch.zeros(s.dim, s.W - 1, dtype=torch.float32, device=x.device)
        if history is not None and bool(has_history[i]):
            st = history[int(slots[i])].float()
        for t0 in range(i * S, (i + 1) * S, n):
            t1 = min((i + 1) * S, t0 + n)
            y, st = conv_ref(x[:, t0:t1], st, weight, history_dtype=history_dtype)
            for check, (lo, hi, heads, hd, norm), g in zip(checks, parts, got):
                want = y[:, lo:hi].reshape(-1, heads, hd)
                check.add(l2norm(want) if norm else want, g[t0:t1])
            del y, want
        states.append(st)
    ok = True
    for check in checks:
        ok &= check.report(args.conv_tol)
    written = cstate if slots is None else cstate[slots.long()]
    return (
        report_check(args, "cstate", torch.stack(states), written, args.conv_tol) and ok
    )


# ----------------------------------------------------------------------------
# Decode: causal_conv1d_update / gated_delta_rule_decode / both; MTP, gdn_core decode
# ----------------------------------------------------------------------------
def decode_case(row, args, dtype, op, B, T, s, timing):
    """Fused single-token decode: B sequences x 1 token, the state a pool read
    and written through int32 slot ids made once (--decode-state direct: the
    dense state= form). The conv alone also runs MTP (T > 1) as vLLM's
    speculative update: packed [B * T, dim] tokens with query_start_loc, the
    state taps + T - 1 columns, the previous step having accepted one token."""
    assert T == 1 or op == "conv", "MTP runs the conv alone here (gdn: mtp_case)"
    device = args.device
    check = want_check(args, B * T)
    conv_norm = args.l2norm == "conv"
    sd = getattr(torch, args.state_dtype)
    if skip_mem(
        row,
        decode_mem_bytes(
            B,
            T,
            s,
            dtype,
            op,
            check,
            conv_norm,
            args.check_piece_mb << 20,
            sd,
            args.conv_state_torch_dtype,
        )
        + get_l2_flush_size()
        + writeback_bytes(args),
        args,
    ):
        return row
    check = check and timing == "device"
    torch.manual_seed(1)
    x = torch.randn(B * T, s.dim, dtype=dtype, device=device)
    weight = torch.randn(s.dim, s.W, dtype=dtype, device=device) * 0.3
    weight_tm = prepack_causal_conv1d_weight(weight)
    cols = conv_state_cols(s, T)
    cstate = vllm_conv_state(
        B, s, args.conv_state_torch_dtype, device, random=True, cols=cols
    )
    # Every op's conv reads its slots by index.
    spec = (
        dict(conv_state_indices=torch.arange(B, dtype=torch.int32, device=device))
        if T == 1
        else dict(
            conv_state_indices=torch.arange(B, dtype=torch.int32, device=device),
            num_accepted_tokens=torch.ones(B, dtype=torch.int32, device=device),
            query_start_loc=torch.arange(
                0, B * T + 1, T, dtype=torch.int32, device=device
            ),
        )
    )
    a_in = b_in = A_log = dt_bias = state = slots = o = None
    if op != "conv":
        a, b, A_log, dt_bias = gate_inputs((B, 1), s.HV, device, a_scale=0.1)
        a_in, b_in = a.to(dtype), b.to(dtype)
        h0 = torch.randn(B, s.HV, s.K, s.V, dtype=torch.float32, device=device).mul_(
            0.01
        )
        state = torch.empty(B, s.HV, s.V, s.K, dtype=sd, device=device).copy_(
            h0.transpose(-1, -2)
        )
        if not (check and op == "gdn"):
            del h0
        elif sd is not torch.float32:
            h0.copy_(state.transpose(-1, -2))
        o = torch.empty(B, 1, s.HV, s.V, dtype=dtype, device=device)
        if args.decode_state == "pool":
            slots = torch.arange(B, dtype=torch.int32, device=device)
    scale = s.K**-0.5

    def conv():
        if args.decode_conv == "split":
            q, k, v = causal_conv1d_update(
                x,
                cstate,
                weight,
                None,
                activation="silu",
                apply_qkv_split=True,
                apply_l2norm=conv_norm,
                weight_tap_major=weight_tm,
                **spec,
                **s.head_kwargs(),
            )
            return tuple(t.reshape(B, T, t.size(-2), t.size(-1)) for t in (q, k, v))
        y = causal_conv1d_update(
            x,
            cstate,
            weight,
            None,
            activation="silu",
            apply_l2norm=conv_norm,
            weight_tap_major=weight_tm,
            **spec,
            **s.head_kwargs(),
        )
        return y

    if op != "gdn" and args.conv_state_torch_dtype != dtype:
        probe_conv_declined(conv)

    # Sequence b's state is row b of `state` in both forms.
    states = (
        dict(state=state)
        if slots is None
        else dict(state=None, initial_state=state, initial_state_indices=slots)
    )

    def gdn_kwargs(q, k, v):
        return dict(
            q=q,
            k=k,
            v=v,
            **states,
            A_log=A_log,
            a=a_in,
            dt_bias=dt_bias,
            b=b_in,
            scale=scale,
            output=o,
            use_qk_l2norm=not conv_norm,
        )

    def gdn(q, k, v):
        gated_delta_rule_decode(**gdn_kwargs(q, k, v))

    def conv_qkv():
        out = conv()
        return out if isinstance(out, tuple) else s.split(out)

    conv_bytes = conv_io_bytes(
        B * T,
        s.dim,
        s.W,
        B,
        dtype,
        read_seqs=B,
        state_dtype=args.conv_state_torch_dtype,
        write_cols=cols,
    )
    gdn_bytes = gdn_io_bytes(B, s.H, s.HV, s.K, s.V, B, dtype, dtype, sd)
    ok = True

    if op == "conv":
        fn, nbytes = conv, conv_bytes
        if check:
            st0 = cstate.float().clone()
            got = conv()
            torch.xpu.synchronize()
            ok = check_decode_conv(args, s, x, weight, st0, cstate, got, conv_norm)
            del st0, got  # the timed calls return their own output
    elif op == "gdn":
        q = torch.randn(B, 1, s.H, s.K, dtype=dtype, device=device)
        k = torch.randn(B, 1, s.H, s.K, dtype=dtype, device=device)
        v = torch.randn(B, 1, s.HV, s.V, dtype=dtype, device=device)
        if conv_norm:
            q = l2norm(q).to(dtype)
            k = l2norm(k).to(dtype)

        # The API call itself, arguments bound.
        fn = partial(gated_delta_rule_decode, **gdn_kwargs(q, k, v))
        nbytes = gdn_bytes
        fn()
        torch.xpu.synchronize()
        if check:
            # The kernel read h0 and the bf16 a/b it was given.
            cu = torch.arange(0, B + 1, dtype=torch.int32, device=device)
            o_ref, ht_ref = gdn_recurrent_ref(
                q.reshape(B, s.H, s.K),
                k.reshape(B, s.H, s.K),
                v.reshape(B, s.HV, s.V),
                gate_from_raw(a_in, A_log, dt_bias).reshape(B, s.HV),
                b_in.float().sigmoid().reshape(B, s.HV),
                h0,
                cu,
                scale,
                use_l2norm=True,
            )
            ok = report_check(
                args, "o", o_ref, o.reshape(B, s.HV, s.V), args.decode_tol
            )
            ok &= report_check(
                args, "state", ht_ref, state.transpose(-1, -2), args.decode_tol
            )
            del o_ref, ht_ref
    elif op == "with_conv":
        assert T == 1 and not conv_norm, "with_conv: single-token decode, --l2norm gdn"
        if slots is None:
            slots = torch.arange(B, dtype=torch.int32, device=device)
        from deepklox.gdn_interface import gated_delta_rule_decode_with_conv

        fn = partial(
            gated_delta_rule_decode_with_conv,
            x,
            weight,
            a_in,
            b_in,
            A_log,
            dt_bias,
            cstate,
            state,
            slots,
            s.H,
            s.HV,
            s.K,
            s.V,
            scale=scale,
            output=o,
            weight_tap_major=weight_tm,
        )
        nbytes = conv_bytes + gdn_bytes
        if check:
            # Bit for bit the two ops, from the same pools.
            c0, h0s = cstate.clone(), state.clone()
            fn()
            got_o, got_c, got_h = o.clone(), cstate.clone(), state.clone()
            cstate.copy_(c0)
            state.copy_(h0s)
            q, k, v = causal_conv1d_update(
                x,
                cstate,
                weight,
                None,
                activation="silu",
                apply_qkv_split=True,
                weight_tap_major=weight_tm,
                **s.head_kwargs(),
            )
            gdn(*(t.reshape(B, 1, t.size(-2), t.size(-1)) for t in (q, k, v)))
            torch.xpu.synchronize()
            ok = (
                torch.equal(got_o, o)
                and torch.equal(got_c, cstate)
                and torch.equal(got_h, state)
            )
            del c0, h0s, got_o, got_c, got_h
    else:

        def fn():
            gdn(*conv_qkv())

        nbytes = conv_bytes + gdn_bytes
    if check and op != "layer":
        row["check"] = "PASS" if ok else "FAIL"
    return finish(row, fn, args, nbytes, B * T, timing)


def check_decode_conv(args, s, x, weight, st0, cstate, got, conv_norm):
    """The conv output and state against the reference, every sequence at
    once: x [B * T, dim] (T tokens per sequence; decode: T = 1) after the
    history st0[:, :, :taps], st0 being the [B, dim, taps + T - 1] state; the
    state is rewritten as the last taps - 1 + T inputs."""
    B, taps = st0.size(0), s.W - 1
    T = x.size(0) // B
    xt = x.view(B, T, s.dim).transpose(1, 2)  # [B, dim, T]
    # A float32 pool: the kernel convolves its history rounded to x's dtype
    # and keeps the raw values in the state.
    rounded = x.dtype if cstate.dtype != x.dtype else None
    y = conv_ref(xt, st0[:, :, :taps], weight, with_state=False, history_dtype=rounded)[
        0
    ]  # [B, T, dim]
    want_state = torch.cat([st0[:, :, 1:taps], xt.float()], dim=2)
    qd = s.H * s.K
    if isinstance(got, tuple):
        want = [
            y[..., :qd].reshape(B, T, s.H, s.K),
            y[..., qd : 2 * qd].reshape(B, T, s.H, s.K),
            y[..., 2 * qd :].reshape(B, T, s.HV, s.V),
        ]
        if conv_norm:
            want[0], want[1] = l2norm(want[0]), l2norm(want[1])
        pairs = list(zip(("q", "k", "v"), want, got))
    else:
        if conv_norm:
            y = torch.cat(
                [
                    l2norm(y[..., :qd].reshape(B, T, s.H, s.K)).flatten(2),
                    l2norm(y[..., qd : 2 * qd].reshape(B, T, s.H, s.K)).flatten(2),
                    y[..., 2 * qd :],
                ],
                dim=2,
            )
        pairs = [("y", y, got.view(B, T, s.dim))]
    ok = True
    for name, w, g in pairs:
        ok &= report_check(args, name, w, g, args.conv_tol)
    ok &= report_check(args, "cstate", want_state, cstate, args.conv_tol)
    return ok


def mtp_inputs(args, dtype, B, T, s, sd, check, pool_rows):
    """The inputs of an MTP or verify case: q/k/v [B, T, ...], the gates (raw
    in q's dtype, or --gdn-core's precomputed float32 ones with A_log = dt_bias =
    None), and a pool of `pool_rows` states in `sd` whose rows 0 .. B - 1 hold
    h0. h0 (float32 [B, HV, K, V], the values the op reads) only with `check`,
    else None."""
    device = args.device
    torch.manual_seed(1)
    q = torch.randn(B, T, s.H, s.K, dtype=dtype, device=device)
    k = torch.randn(B, T, s.H, s.K, dtype=dtype, device=device)
    v = torch.randn(B, T, s.HV, s.V, dtype=dtype, device=device)
    a, b, A_log, dt_bias = gate_inputs((B, T), s.HV, device, a_scale=0.1)
    if args.gdn_core:
        q, k = l2norm(q).to(dtype), l2norm(k).to(dtype)
        (a_in, b_in), A_log, dt_bias = precomputed_gates(a, b), None, None
    else:
        a_in, b_in = a.to(dtype), b.to(dtype)  # the fused op takes q's dtype
    del a, b
    h0 = torch.randn(B, s.HV, s.K, s.V, dtype=torch.float32, device=device).mul_(0.01)
    # Updated in place, in the state dtype.
    pool = torch.empty(pool_rows, s.HV, s.V, s.K, dtype=sd, device=device)
    pool[:B].copy_(h0.transpose(-1, -2))
    if not check:
        h0 = None
    elif sd is not torch.float32:
        h0.copy_(pool[:B].transpose(-1, -2))  # the values the op reads
    return q, k, v, a_in, b_in, A_log, dt_bias, h0, pool


def mtp_case(row, args, dtype, B, T, s, timing):
    """B sequences x T tokens on a pool-mode state (--state-dtype), updated in
    place through int32 slot indices: gated_delta_rule_mtp, and with --gdn-core
    also 1-token gated_delta_rule_decode. With --mtp-verify (T > 1) the call is
    vLLM's verify step instead: one varlen sequence of B * T tokens, a pool slot
    per token for the state after it, the sequences' own slots left untouched."""
    device = args.device
    check = want_check(args, B * T)
    sd = getattr(torch, args.state_dtype)
    verify = args.mtp_verify and T > 1
    # The pool of a verify call also holds the B * T per-token states.
    token_state_bytes = (
        (B * T * s.HV * s.K * s.V * torch.finfo(sd).bits // 8) if verify else 0
    )
    if verify:
        row["phase"] = "mtp_verify"
    if skip_mem(
        row,
        decode_mem_bytes(
            B,
            T,
            s,
            dtype,
            "mtp",
            check,
            args.gdn_core,
            piece=args.check_piece_mb << 20,
            state_dtype=sd,
        )
        + token_state_bytes
        + get_l2_flush_size()
        + writeback_bytes(args),
        args,
    ):
        return row
    check = check and timing == "device"
    q, k, v, a_in, b_in, A_log, dt_bias, h0, pool = mtp_inputs(
        args, dtype, B, T, s, sd, check, B * (T + 1) if verify else B
    )
    idx = torch.arange(B, dtype=torch.int32, device=device)
    o = torch.empty(B, T, s.HV, s.V, dtype=dtype, device=device)
    scale = s.K**-0.5

    # The API call itself, arguments bound.
    gates = dict(
        A_log=A_log,
        a=a_in,
        dt_bias=dt_bias,
        b=b_in,
        use_fused_gdn_gating=not args.gdn_core,
    )
    if T == 1:
        fn = partial(
            gated_delta_rule_decode,
            q,
            k,
            v,
            None,
            initial_state=pool,
            initial_state_indices=idx,
            scale=scale,
            output=o,
            use_qk_l2norm=not args.gdn_core,
            **gates,
        )
    elif verify:
        # Rows B .. B * T + B - 1 of the pool: token t of sequence b writes its state to row B + b * T + t.
        slots = (
            (B + torch.arange(B * T, dtype=torch.int32, device=device))
            .view(B, T)
            .contiguous()
        )
        cu_verify = torch.arange(0, B * T + 1, T, dtype=torch.int32, device=device)
        flat = {
            n: x.reshape(1, B * T, *x.shape[2:])
            for n, x in (("a", gates["a"]), ("b", gates["b"]))
        }
        fn = partial(
            gated_delta_rule_mtp,
            q.reshape(1, B * T, s.H, s.K),
            k.reshape(1, B * T, s.H, s.K),
            v.reshape(1, B * T, s.HV, s.V),
            initial_state=pool,
            initial_state_indices=idx,
            scale=scale,
            output=o.view(1, B * T, s.HV, s.V),
            use_qk_l2norm=not args.gdn_core,
            disable_state_update=True,
            ssm_state_indices=slots,
            cu_seqlens=cu_verify,
            **{**gates, **flat},
        )
    else:
        fn = partial(
            gated_delta_rule_mtp,
            q,
            k,
            v,
            initial_state=pool,
            initial_state_indices=idx,
            scale=scale,
            output=o,
            use_qk_l2norm=not args.gdn_core,
            disable_state_update=False,
            output_state_indices=idx,
            **gates,
        )

    fn()
    torch.xpu.synchronize()
    if check:
        cu = torch.arange(0, B * T + 1, T, dtype=torch.int32, device=device)
        g, beta = ref_gates(a_in, b_in, A_log, dt_bias)
        o_ref, ht_ref = gdn_recurrent_ref(
            q.reshape(B * T, s.H, s.K),
            k.reshape(B * T, s.H, s.K),
            v.reshape(B * T, s.HV, s.V),
            g.reshape(B * T, s.HV),
            beta.reshape(B * T, s.HV),
            h0,
            cu,
            scale,
            use_l2norm=not args.gdn_core,
        )
        ok = report_check(
            args, "o", o_ref, o.reshape(B * T, s.HV, s.V), args.decode_tol
        )
        # The state after the last token: the pool itself, or (verify) that token's slot: rows
        # B + T - 1, B + 2T - 1, ... a strided view, so the check copies nothing.
        final = pool[B + T - 1 : B + B * T : T] if verify else pool
        ok &= report_check(
            args, "state", ht_ref, final.transpose(-1, -2), args.decode_tol
        )
        row["check"] = "PASS" if ok else "FAIL"
        del g, beta, o_ref, ht_ref
    gate_dtype = torch.float32 if args.gdn_core else dtype
    io_bytes = gdn_io_bytes(B * T, s.H, s.HV, s.K, s.V, B, dtype, gate_dtype, sd)
    if verify:  # a state is written per token, not once per sequence
        io_bytes += (B * T - B) * s.HV * s.K * s.V * (torch.finfo(sd).bits // 8)
    return finish(row, fn, args, io_bytes, B * T, timing)


def verify_case(row, args, dtype, B, T, s, timing):
    """B sequences x T tokens through gated_delta_rule_verify, packed as vLLM
    calls it: one varlen sequence (cu_seqlens), state_slots [B, T] with the
    sequence's pool slot in column 0 and no checkpoint slots, log_slots
    [B, T - 1]. Timed in the steady state of every draft accepted: each call
    replays the T - 1 entries the call before it logged, then runs its tokens.
    The check runs a step with nothing to replay against the reference from
    h0, then a replaying step against the reference from the state the first
    step stored: outputs and the stored state after token 0, both steps."""
    device = args.device
    check = want_check(args, B * T)
    sd = getattr(torch, args.state_dtype)
    gate_dtype = torch.float32 if args.gdn_core else dtype
    if skip_mem(
        row,
        verify_mem_bytes(
            B,
            T,
            s,
            dtype,
            check,
            piece=args.check_piece_mb << 20,
            state_dtype=sd,
            gate_dtype=gate_dtype,
        )
        + get_l2_flush_size()
        + writeback_bytes(args),
        args,
    ):
        return row
    check = check and timing == "device"
    n = B * T
    q, k, v, a_in, b_in, A_log, dt_bias, h0, pool = mtp_inputs(
        args, dtype, B, T, s, sd, check, B
    )
    slots, log, log_slots, replay = verify_slots(B, T, s.HV, s.V, device)
    i32 = partial(torch.arange, dtype=torch.int32, device=device)
    cu = i32(0, n + 1, T)
    o = torch.empty(B, T, s.HV, s.V, dtype=dtype, device=device)
    scale = s.K**-0.5
    fn = partial(
        gated_delta_rule_verify,
        q.view(1, n, s.H, s.K),
        k.view(1, n, s.H, s.K),
        v.view(1, n, s.HV, s.V),
        state=pool,
        state_slots=slots,
        A_log=A_log,
        a=a_in.view(1, n, s.HV),
        dt_bias=dt_bias,
        b=b_in.view(1, n, s.HV),
        scale=scale,
        output=o.view(1, n, s.HV, s.V),
        verify_state=log,
        log_slots=log_slots,
        num_replay=replay,
        cu_seqlens=cu,
        use_qk_l2norm=not args.gdn_core,
        # Only under --gdn-core: the harness also runs this file against builds
        # whose verify op predates the argument.
        **({"use_fused_gdn_gating": False} if args.gdn_core else {}),
    )

    fn()  # nothing to replay: fills the log
    torch.xpu.synchronize()
    replay.fill_(T - 1)
    if check:
        g, beta = ref_gates(a_in, b_in, A_log, dt_bias)
        ok = True
        for step in range(2):
            if step == 1:
                fn()
                torch.xpu.synchronize()
            # Step 0 runs tokens 0..T-1 from h0. Step 1 starts from the state
            # step 0 stored (after its token 0), replays tokens 1..T-1, then
            # runs 0..T-1 again: tokens 1..T-1, 0 to its stored state, then 1..T-1.
            seqs = [(0, 1), (1, T)] if step == 0 else [(1, T + 1), (1, T)]
            for part, (lo, hi) in enumerate(seqs):
                idx = [t % T for t in range(lo, hi)]
                m = len(idx)
                # [0]: the returned state is h0 itself; binding it would keep h0
                # alive past the `del` below.
                o_ref = gdn_recurrent_ref(
                    q[:, idx].reshape(B * m, s.H, s.K),
                    k[:, idx].reshape(B * m, s.H, s.K),
                    v[:, idx].reshape(B * m, s.HV, s.V),
                    g[:, idx].reshape(B * m, s.HV),
                    beta[:, idx].reshape(B * m, s.HV),
                    h0,
                    i32(0, B * m + 1, m),
                    scale,
                    use_l2norm=not args.gdn_core,
                    ht=h0,
                )[0]
                o_ref = o_ref.view(B, m, s.HV, s.V)
                if part == 0:
                    ok &= report_check(
                        args, f"o{step}[0]", o_ref[:, -1], o[:, 0], args.decode_tol
                    )
                    ok &= report_check(
                        args,
                        f"state{step}",
                        h0,
                        pool.transpose(-1, -2),
                        args.decode_tol,
                    )
                else:
                    ok &= report_check(
                        args,
                        f"o{step}[1:]",
                        o_ref.reshape(B, m, -1),
                        o[:, 1:].reshape(B, m, -1),
                        args.decode_tol,
                    )
                del o_ref
            if step == 0:
                h0.copy_(pool.transpose(-1, -2))
        row["check"] = "PASS" if ok else "FAIL"
        del g, beta, h0
    log_bytes = (
        2 * B * (T - 1) * log.size(1) * 4
    )  # replayed entries read, new ones written
    io_bytes = (
        gdn_io_bytes(n, s.H, s.HV, s.K, s.V, B, dtype, gate_dtype, sd) + log_bytes
    )
    return finish(row, fn, args, io_bytes, n, timing)


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
CSV_FIELDS = [
    "phase",
    "op",
    "gating",
    "gate_mode",
    "batch_size",
    "seq_len",
    "num_tokens",
    "d_conv",
    "num_k_heads",
    "num_v_heads",
    "head_k_dim",
    "head_v_dim",
    "dim",
    "l2norm",
    "state_dtype",
    "decode_state",
    "conv_state_dtype",
    "conv_backend",
    "timer",
    "l2_flush",
    "status",
    "check",
    "median_us",
    "p20_us",
    "p80_us",
    "writeback_us",
    "mtok_s",
    "io_mib",
    "bw_gbs",
    "e2e_us",
    "e2e_p20_us",
    "e2e_p80_us",
    "host_us",
    "d_p50_nats",
    "exact_pct",
    "est_gib",
    "peak_gib",
    "kernels",
    "note",
]


def run_case(row, case_fn, *case_args):
    """Run one case on `row`; map capability and OOM failures to a status on
    it, keeping what the case recorded first (its est_gib)."""
    try:
        return case_fn(row, *case_args)
    except FusedKernel as exc:
        row.update(status="FUSED_KERNEL", note=str(exc)[:200])
    except NotImplementedError as exc:
        row.update(status="UNSUPPORTED", note=str(exc).splitlines()[0][:200])
    except (ValueError, TypeError) as exc:
        msg = (str(exc).splitlines() or [type(exc).__name__])[0][:200]
        row.update(status="UNSUPPORTED", note=f"{type(exc).__name__}: {msg}")
    except (RuntimeError, MemoryError) as exc:
        if not _is_oom(exc):
            raise
        row.update(status="OOM", note=str(exc).splitlines()[0][:200])
    finally:
        torch.xpu.synchronize()
        torch.xpu.empty_cache()
    row.pop("d_p50_nats", None)  # a failed row timed no decay path
    row.pop("exact_pct", None)
    return row


def record(row):
    """Hand one finished row to the regression harness (no-op outside it)."""
    case = (
        f"{row['phase']}/{row['op']}/B{row['batch_size']}_S{row['seq_len']}"
        f"_Hk{row['num_k_heads']}_Hv{row['num_v_heads']}"
        f"_K{row['head_k_dim']}_V{row['head_v_dim']}_W{row['d_conv']}_{row['l2norm']}"
        + ("_pregen" if row.get("gate_mode") == "pregen" else "")
        + ("_no_host_offsets" if row.get("host_offsets") == "off" else "")
        + ("_conv_history" if row.get("conv_history") == "on" else "")
    )
    status = {"SKIP_MEM": "SKIP"}.get(row["status"], row["status"])
    reporter.record(
        case,
        row.get("median_us"),
        metric="device",
        status=status,
        p20_us=row.get("p20_us"),
        p80_us=row.get("p80_us"),
        bw_gbs=row.get("bw_gbs"),
        conv_backend=row.get("conv_backend"),
        note=row.get("note"),
    )


def _head(row):
    pregen = " pregen" if row.get("gate_mode") == "pregen" else ""
    return (
        f"[{row.get('phase', '?'):<10} {row.get('op', '?'):<6}{pregen}] "
        f"B={row.get('batch_size', '?'):>5} S={row.get('seq_len', '?'):>6} "
        f"tok={row.get('num_tokens', '?'):>8} Hk={row.get('num_k_heads', '?')} "
        f"Hv={row.get('num_v_heads', '?'):>3}"
    )


def _e2e(row):
    return f"e2e {row['e2e_us']:10.2f} us | host {row['host_us']:7.2f} us"


def fmt(row):
    head = _head(row)
    if row.get("status") not in ("OK", "CHECK_FAIL"):
        return f"{head} | {row['status']}: {row.get('note', '')}"
    conv = (
        f" | conv {row['conv_backend']}" if row.get("conv_backend", "-") != "-" else ""
    )
    e2e = f" | {_e2e(row)}" if "e2e_us" in row else ""
    mem = (
        f" | mem {row['peak_gib']:.1f}/{row['est_gib']:.1f} GiB"
        if "peak_gib" in row and "est_gib" in row
        else ""
    )
    decay = (
        f" | D p50 {row['d_p50_nats']:.0f} nats, exact {row['exact_pct']:.0f}%"
        if "d_p50_nats" in row
        else ""
    )
    return (
        f"{head} | median {row['median_us']:10.2f} us (p20 {row['p20_us']:.2f}, "
        f"p80 {row['p80_us']:.2f}) | wb {writeback_cell(row['writeback_us'], '7.2f')} us | "
        f"{row['mtok_s']:9.3f} Mtok/s | "
        f"BW {row['bw_gbs']:7.1f} GB/s{conv}{e2e}{mem}{decay} | check {row['check']}"
        + (" FAIL" if row["status"] == "CHECK_FAIL" else "")
    )


def fmt_e2e(row):
    """One --e2e pass line, before the case's profiled row."""
    head = "e2e  " + _head(row)
    if row.get("status"):
        return f"{head} | {row['status']}: {row.get('note', '')}"
    return f"{head} | {_e2e(row)}"


def build_cases(args, dtype):
    """Yield (case_fn, case_args, row): the case fills row in."""
    K, V, W = args.K, args.V, args.d_conv
    hv_list = args.num_v_heads if args.sweep else [args.HV]
    for HV in hv_list:
        s = Shape(args.H, HV, K, V, W)
        if args.scenario in ("prefill", "all"):
            if args.sweep:
                grid = [
                    (B, S)
                    for B in args.prefill_batch_sizes
                    for S in args.prefill_seq_lens
                ]
            else:
                N = args.prefill_num_seqs
                if args.prefill_T % N:
                    raise ValueError(
                        f"prefill_T ({args.prefill_T}) must be divisible "
                        f"by prefill_num_seqs ({N})"
                    )
                grid = [(N, args.prefill_T // N)]
            for B, S in grid:
                for op in args.ops:
                    if op in ("with_conv", "verify"):  # decode / MTP rows only
                        continue
                    # The gates are the GDN call's: the conv row has none.
                    for mode in args.gate_mode if op != "conv" else ["-"]:
                        yield (
                            prefill_case,
                            (args, dtype, op, B, S, s),
                            base_row("prefill", op, B, S, s, args, mode),
                        )
        if args.scenario in ("decode", "all"):
            if not args.sweep:
                grid = [(args.decode_num_seqs, args.decode_tokens)]
            elif args.mtp_verify:
                # Verify calls only, fused or --gdn-core.
                grid = [(B, args.decode_tokens) for B in args.decode_batch_sizes]
            elif args.gdn_core:
                # Decode, then MTP at --decode-tokens.
                grid = [
                    (B, T)
                    for T in sorted({1, args.decode_tokens})
                    for B in args.decode_batch_sizes
                ]
            else:
                grid = [(B, 1) for B in args.decode_batch_sizes]
                if "verify" in args.ops:
                    grid += [(B, args.decode_tokens) for B in args.decode_batch_sizes]
            for B, T in grid:
                if T == 1 and args.gdn_core:
                    if "gdn" not in args.ops:
                        continue
                    yield (
                        mtp_case,
                        (args, dtype, B, 1, s),
                        base_row("decode", "gdn", B, 1, s, args),
                    )
                elif T == 1:
                    for op in args.ops:
                        if op == "verify":
                            continue
                        yield (
                            decode_case,
                            (args, dtype, op, B, 1, s),
                            base_row("decode", op, B, 1, s, args),
                        )
                else:
                    # The default sweep's T > 1 rows are there for verify only.
                    mtp = not args.sweep or args.gdn_core or args.mtp_verify
                    if mtp and "conv" in args.ops:
                        yield (
                            decode_case,
                            (args, dtype, "conv", B, T, s),
                            base_row("decode_mtp", "conv", B, T, s, args),
                        )
                    if mtp and "gdn" in args.ops:
                        yield (
                            mtp_case,
                            (args, dtype, B, T, s),
                            base_row("decode_mtp", "gdn", B, T, s, args),
                        )
                    if "verify" in args.ops:
                        yield (
                            verify_case,
                            (args, dtype, B, T, s),
                            base_row("decode_mtp", "verify", B, T, s, args),
                        )


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--scenario", choices=["prefill", "decode", "all"], default="all")
    p.add_argument(
        "--ops",
        type=_str_list,
        default=None,
        help="subset of conv,gdn,layer,with_conv,verify (default conv,gdn,layer; "
        "--gdn-core: gdn, or verify with --ops; MTP runs conv and gdn, no layer; verify: gated_delta_rule_verify "
        "on the MTP rows, with --sweep at --decode-tokens over the decode batches)",
    )
    p.add_argument(
        "--gdn-core",
        "--unfused",
        dest="gdn_core",
        action="store_true",
        help="the GDN core alone (Xe3p): precomputed float32 gates and "
        "pre-normalized q/k, the recurrence alone (--unfused: its old name)",
    )
    p.add_argument(
        "--gate-mode",
        type=_str_list,
        default=["raw"],
        help="prefill gdn and layer rows: raw (the gating above, about 51 nats "
        "per chunk: the factored decay path) and/or pregen (float32 gates "
        "g_log = -scale * U[0,1), about 157 nats per chunk at "
        "--pregen-gate-scale 5: the exact decay path, gating off); a list "
        "runs both, in one process. With --gdn-core the two rows make the "
        "same call, so on a shape whose d_p50_nats is filled their time "
        "difference is the decay path's",
    )
    p.add_argument(
        "--pregen-gate-scale",
        type=float,
        default=5.0,
        help="--gate-mode pregen: g_log = -scale * U[0,1), about 31.5 * scale "
        "nats of decay per 64-token chunk; at most "
        f"{MAX_PREGEN_GATE_SCALE:g} (the kernel's gate floor, 1e-30)",
    )
    p.add_argument("--device", default="xpu")
    p.add_argument(
        "--sweep",
        action="store_true",
        help="run the shape grid (the --gdn-core grid with --gdn-core)",
    )
    p.add_argument(
        "--H",
        type=int,
        default=None,
        help="q/k heads (default 8; 16 with --sweep, 8 with --gdn-core --sweep)",
    )
    p.add_argument("--HV", type=int, default=24, help="v heads, one-shape mode")
    p.add_argument("--K", type=int, default=_SWEEP_HEAD_K_DIM)
    p.add_argument("--V", type=int, default=_SWEEP_HEAD_V_DIM)
    p.add_argument("--d-conv", type=int, default=_SWEEP_D_CONV, help="conv width W")
    p.add_argument("--num-v-heads", type=_int_list, default=None, help="sweep: Hv list")
    p.add_argument("--prefill-batch-sizes", type=_int_list, default=None, help="sweep")
    p.add_argument("--prefill-seq-lens", type=_int_list, default=None, help="sweep")
    p.add_argument("--decode-batch-sizes", type=_int_list, default=None, help="sweep")
    p.add_argument("--prefill-T", type=int, default=32768)
    p.add_argument("--prefill-num-seqs", type=int, default=1)
    p.add_argument(
        "--mtp-verify",
        action="store_true",
        help="MTP as vLLM's verify step (--decode-tokens > 1): one varlen sequence, a pool "
        "slot per token, no commit of the sequences' own slots; with --sweep the "
        "decode rows are verify calls at --decode-tokens, fused or --gdn-core",
    )
    p.add_argument(
        "--decode-num-seqs", type=int, default=10, help="active states / sequences"
    )
    p.add_argument(
        "--decode-tokens",
        type=int,
        default=4,
        help="tokens per sequence: 1 = decode, >1 = MTP (conv and gdn); "
        "--gdn-core --sweep runs both",
    )
    p.add_argument(
        "--l2norm",
        choices=["gdn", "conv"],
        default=None,
        help="fused: q/k L2 norm in the GDN kernel (default) or in the conv",
    )
    p.add_argument(
        "--conv-state-dtype",
        choices=["activation", "float32"],
        default="activation",
        help="conv-state pool dtype: the activation dtype (--dtype) or "
        "float32 (Xe3p, bfloat16 input)",
    )
    p.add_argument(
        "--decode-conv",
        choices=["plain", "split"],
        default="plain",
        help="decode conv output: plain [B, dim] ([B * T, dim] in MTP) plus "
        "q/k/v copies, or the fused q/k/v split",
    )
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument(
        "--state-dtype",
        choices=["float32", "bfloat16"],
        default="float32",
        help="recurrent state dtype (vLLM's --mamba-ssm-cache-dtype)",
    )
    p.add_argument(
        "--decode-state",
        choices=["pool", "direct"],
        default="pool",
        help="fused 1-token decode state: a pool with int32 slot ids made once, "
        "as a serving engine passes it, or the dense state= form",
    )
    add_bench_args(p, warmup=1, iters=20)
    p.set_defaults(timer="profiler")
    p.add_argument(
        "--e2e",
        action="store_true",
        help="also time each case end to end on the host clock (e2e_us, host_us)",
    )
    p.add_argument(
        "--no-host-offsets",
        action="store_true",
        help="prefill: pass no host copy of the offsets (query_start_loc_cpu, "
        "cu_seqlens_cpu), as vLLM calls the ops",
    )
    p.add_argument(
        "--conv-history",
        action="store_true",
        help="prefill conv: a random history in the slot pool, read through "
        "cache_indices (slots in reverse order), every other sequence continuing "
        "it (has_initial_state)",
    )
    p.add_argument(
        "--e2e-iters", type=int, default=100, help="--e2e: timed calls per case"
    )
    p.add_argument(
        "--top-kernels",
        type=int,
        default=4,
        help="kernel names kept in the 'kernels' column",
    )
    p.add_argument(
        "--mem-fraction",
        type=float,
        default=0.95,
        help="SKIP_MEM above this fraction of device memory (est_gib)",
    )
    p.add_argument(
        "--no-check",
        dest="check",
        action="store_false",
        help="skip the reference checks",
    )
    p.add_argument(
        "--check-max-tokens",
        type=int,
        default=None,
        help="only check cases of up to this many tokens (default: all)",
    )
    p.add_argument(
        "--check-piece-mb",
        type=int,
        default=CHECK_PIECE_MB,
        help="fp32 MiB a reference check runs and compares at once",
    )
    p.add_argument(
        "--prefill-tol", type=float, default=1e-2, help="max err_ratio for prefill GDN"
    )
    p.add_argument(
        "--decode-tol",
        type=float,
        default=5e-3,
        help="max err_ratio for decode / MTP GDN",
    )
    p.add_argument(
        "--conv-tol",
        type=float,
        default=1e-2,
        help="max err_ratio for conv output and conv state",
    )
    p.add_argument(
        "--csv", default=None, help="write one row per case to this CSV file"
    )
    args = p.parse_args()

    if args.gdn_core:
        if args.ops is not None and not set(args.ops) <= {"gdn", "verify"}:
            p.error("--gdn-core runs the gdn and verify ops only")
        if args.l2norm is not None:
            p.error(
                "--gdn-core normalizes q/k before the call: --l2norm does not apply"
            )
        if args.conv_state_dtype == "float32":
            p.error(
                "--gdn-core runs the gdn op only: --conv-state-dtype does not apply"
            )
        grid = (
            _GDN_CORE_NUM_K_HEADS,
            _GDN_CORE_NUM_V_HEADS,
            _GDN_CORE_PREFILL_BATCH_SIZES,
            _GDN_CORE_PREFILL_SEQ_LENS,
            _GDN_CORE_DECODE_BATCH_SIZES,
        )
    else:
        grid = (
            _SWEEP_NUM_K_HEADS,
            _SWEEP_NUM_V_HEADS,
            _SWEEP_PREFILL_BATCH_SIZES,
            _SWEEP_PREFILL_SEQ_LENS,
            _SWEEP_DECODE_BATCH_SIZES,
        )
    args.ops = args.ops or (["gdn"] if args.gdn_core else ["conv", "gdn", "layer"])
    args.l2norm = args.l2norm or "gdn"
    if args.H is None:
        args.H = grid[0] if args.sweep else 8
    for name, default in zip(
        (
            "num_v_heads",
            "prefill_batch_sizes",
            "prefill_seq_lens",
            "decode_batch_sizes",
        ),
        grid[1:],
    ):
        if getattr(args, name) is None:
            setattr(args, name, default)
    if args.mtp_verify and args.decode_tokens < 2:
        p.error("--mtp-verify needs --decode-tokens 2 or more")
    if args.e2e_iters < 1:
        p.error("--e2e-iters must be at least 1")
    if args.check_piece_mb < 1:
        p.error("--check-piece-mb must be at least 1")
    if args.conv_state_dtype == "float32" and args.dtype != "bfloat16":
        p.error("a float32 conv-state pool takes bfloat16 input (--dtype bfloat16)")
    if "verify" in args.ops and (
        args.mtp_verify
        or args.scenario == "prefill"
        or not 2 <= args.decode_tokens <= 8
        or args.dtype != "bfloat16"
        or args.K != 128
        or args.V not in (64, 128, 256)
    ):
        p.error(
            "--ops verify (MTP rows) takes no --mtp-verify, a decode "
            "scenario, --decode-tokens 2 to 8, --dtype bfloat16, --K 128, --V 64, 128 or 256"
        )
    bad = set(args.ops) - {"conv", "gdn", "layer", "with_conv", "verify"}
    if bad:
        p.error(f"unknown --ops {sorted(bad)}")
    if "with_conv" in args.ops and args.l2norm == "conv":
        p.error("--ops with_conv normalizes q/k in the decode (--l2norm gdn)")
    if "with_conv" in args.ops and (
        args.mtp_verify
        or args.scenario == "prefill"
        or (not args.sweep and args.decode_tokens != 1)
    ):
        p.error("--ops with_conv runs single-token decode rows only")
    if "with_conv" in args.ops and (args.gdn_core or args.decode_state == "direct"):
        p.error("--ops with_conv: fused gating and pool state only")
    bad = set(args.gate_mode) - {"raw", "pregen"}
    if bad:
        p.error(f"unknown --gate-mode {sorted(bad)}: raw and/or pregen")
    if not args.gate_mode:
        p.error("--gate-mode needs raw and/or pregen")
    args.gate_mode = list(dict.fromkeys(args.gate_mode))
    if not 0 < args.pregen_gate_scale <= MAX_PREGEN_GATE_SCALE:
        p.error(
            f"--pregen-gate-scale must be in (0, {MAX_PREGEN_GATE_SCALE:g}]: past it "
            "g = exp(-scale * U) can fall below 1e-30, the Xe3p kernel's gate floor, "
            "and the kernel and the reference would see different gates"
        )
    if not torch.xpu.is_available():
        raise RuntimeError("XPU device is required")

    dtype = getattr(torch, args.dtype)
    args.conv_state_torch_dtype = (
        torch.float32 if args.conv_state_dtype == "float32" else dtype
    )
    device = torch.device(args.device)
    if device.index is not None:
        torch.xpu.set_device(device)  # the calls without a device argument follow it
    props = torch.xpu.get_device_properties(device)
    print(
        f"device={args.device} ({props.name}, {props.total_memory / 2**30:.1f} GiB) "
        f"dtype={args.dtype} torch={torch.__version__} triton={triton.__version__} "
        f"gdn_backend={_prefill_backend()} "
        f"gating={'precomputed' if args.gdn_core else 'fused'} l2norm="
        f"{'none' if args.gdn_core else args.l2norm} state_dtype={args.state_dtype} decode_conv={args.decode_conv} "
        f"decode_state={args.decode_state} "
        f"conv_state={dtype_name(args.conv_state_torch_dtype)} "
        f"{bench_mode_line(args)}"
        + (f" e2e_iters={args.e2e_iters}" if args.e2e else "")
        + (" host_offsets=off" if args.no_host_offsets else "")
        + (" conv_history=on" if args.conv_history else "")
    )

    cases = list(build_cases(args, dtype))
    pregen_rows = any(row["gate_mode"] == "pregen" for _, _, row in cases)
    if pregen_rows and not args.gdn_core:
        print(
            "note: pregen rows run with the gating off (gating column: precomputed); "
            "the header's gating=fused is the other rows'."
            + (
                " raw rows form their gates in the kernel: add --gdn-core to compare "
                "the decay paths alone."
                if "raw" in args.gate_mode
                else ""
            )
        )
    if not pregen_rows and (
        "pregen" in args.gate_mode
        or args.pregen_gate_scale != p.get_default("pregen_gate_scale")
    ):
        print(
            "note: --gate-mode pregen and --pregen-gate-scale apply to the prefill gdn "
            "and layer rows only, and this run has no pregen row"
        )
    rows = []
    writer = csv_file = None
    if args.csv:
        csv_file = open(args.csv, "w", newline="")
        fields = CSV_FIELDS + [
            name
            for name, on in (
                ("host_offsets", args.no_host_offsets),
                ("conv_history", args.conv_history),
            )
            if on
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
    try:
        with torch.inference_mode():
            if args.e2e:
                # Before the first profile: once the profiler has run in a
                # process, every later call pays more host time.
                print(f"e2e pass: {len(cases)} cases", flush=True)
                for case_fn, case_args, row in cases:
                    torch.xpu.reset_peak_memory_stats(args.device)
                    run_case(row, case_fn, *case_args, "e2e")
                    if row.get("status") == "OOM":
                        row["peak_gib"] = (
                            torch.xpu.max_memory_allocated(args.device) / 2**30
                        )
                    print(fmt_e2e(row), flush=True)
                print("device pass", flush=True)
            for case_fn, case_args, row in cases:
                if not row.get("status"):  # not already failed in the e2e pass
                    print(fmt(dict(row, status="RUNNING", note="")), flush=True)
                    torch.xpu.reset_peak_memory_stats(args.device)
                    run_case(row, case_fn, *case_args, "device")
                    if row.get("status") in ("OK", "CHECK_FAIL", "OOM"):
                        # Includes the cache step's buffer, as est_gib does.
                        row["peak_gib"] = (
                            torch.xpu.max_memory_allocated(args.device) / 2**30
                        )
                rows.append(row)
                print(fmt(row), flush=True)
                record(row)
                if writer is not None:
                    writer.writerow(row)
                    csv_file.flush()
    finally:
        if csv_file is not None:
            csv_file.close()

    counts = {}
    for r in rows:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print("summary: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if counts.get("FUSED_KERNEL"):
        raise SystemExit("a --gdn-core call ran a kernel with fused gating")
    if counts.get("CHECK_FAIL"):
        raise SystemExit("correctness check FAILED")


if __name__ == "__main__":
    main()
