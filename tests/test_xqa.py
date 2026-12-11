# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for flash_attn_with_kvcache on XPU (MHA decode path with paged KV cache).

This exercises the standard MHA decode kernel (separate Q/K/V tensors,
HEAD_DIM in {64, 96, 128, 192, 256, 512}). It is modeled after
test_flash_mla_dense_decode.py but for non-MLA cases.
"""
import argparse
import itertools
import math
import random
import re
import dataclasses
from typing import List, Optional, Tuple

import torch
from deepklox import flash_attn_varlen_func, flash_attn_with_kvcache

from .utils import get_scope_params

@dataclasses.dataclass
class TestParam:
    b: int                      # Batch size
    s_q: int                    # Number of queries per request; s_q > 1 exercises prefill
    s_k: int                    # KV seq len (or mean seq len if varlen)
    is_varlen: bool
    test_performance: bool = False
    have_zero_seqlen_k: bool = False
    block_size: int = 64
    h_q: int = 32               # Number of Q heads
    h_kv: int = 8               # Number of KV heads (GQA)
    d: int = 128                # Head dim (Q/K/V identical for MHA)
    seed: int = 0
    num_splits: int = 0
    use_single_event: bool = False
    use_sink: bool = False
    use_non_contiguous_kv: bool = True
    causal: bool = False
    window_size: Tuple[int, int] = (-1, -1)


@dataclasses.dataclass
class PerfResult:
    problem_shape: str
    s_q: int
    is_varlen: bool
    use_sink: bool
    num_splits: int
    mean_kv: float
    time_ms: float
    tflops: float
    gbps: float
    mbu: float | None
    mfu: float | None


def _build_correctness_cases() -> List[TestParam]:
    return [
        TestParam(b=b, s_q=s_q, s_k=s_k, is_varlen=is_varlen,
                  test_performance=False, h_q=h_q, h_kv=h_kv, d=d, num_splits=0)
        for b in [1, 2, 6]
        for s_q in [1, 16, 56, 128]
        for s_k in [256, 1024, 4096]
        for h_q, h_kv in [(8, 8), (32, 2), (32, 4)]
        for d in [64, 128, 256]
        for is_varlen in [False, True] if d == 128
    ]


def _build_sink_correctness_cases() -> List[TestParam]:
    return [
        TestParam(b=2, s_q=1, s_k=1024, is_varlen=False,
                  test_performance=False, h_q=32, h_kv=8, d=128, num_splits=0, use_sink=True),
        TestParam(b=3, s_q=1, s_k=2048, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=32, d=128, num_splits=0, use_sink=True),
    ]


def _build_local_correctness_cases() -> List[TestParam]:
    return [
        TestParam(b=2, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=8, d=128,
                  num_splits=0, window_size=(128, 0)),
        TestParam(b=2, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=16, h_kv=4, d=128,
                  num_splits=0, causal=True, window_size=(256, 0)),
    ]


def _build_simple_cases() -> List[TestParam]:
    return [
        TestParam(b=1, s_q=1, s_k=256, is_varlen=False, test_performance=True,
                  h_q=32, h_kv=2, d=128),
        TestParam(b=1, s_q=1, s_k=256, is_varlen=True, test_performance=False,
                  h_q=32, h_kv=2, d=128, num_splits=0),
        TestParam(b=1, s_q=16, s_k=512, is_varlen=False, test_performance=False,
                  h_q=32, h_kv=4, d=128, num_splits=0, causal=False),
        TestParam(b=2, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=8, d=128,
                  num_splits=0, window_size=(-1, -1)),
        TestParam(b=2, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=8, d=128,
                  num_splits=0, window_size=(-1, -1), use_sink=True),
        TestParam(b=1, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=8, d=128,
                  num_splits=0, window_size=(128, -1), use_sink=True),
        TestParam(b=1, s_q=128, s_k=512, is_varlen=True,
                  test_performance=False, h_q=32, h_kv=8, d=64,
                  num_splits=0, window_size=(128, -1), use_sink=True),
    ]


DEFAULT_TEST_CASES = (
    _build_correctness_cases()
    + _build_sink_correctness_cases()
    + _build_local_correctness_cases()
)
FULL_SCOPE_PARAMS = {"test_xqa_decode": {"t": DEFAULT_TEST_CASES}}

CI_SCOPE_TEST_CASES = _build_simple_cases()

CI_SCOPE_PARAMS = {"test_xqa_decode": {"t": CI_SCOPE_TEST_CASES}}
ACTIVE_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_xqa_decode",
)
PROBE_ACTIVE_CASES = ACTIVE_SCOPE_PARAMS["t"]


ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;]*m")


def visible_len(text: str) -> int:
    return len(ANSI_ESCAPE_RE.sub("", text))


def color_red(text: str) -> str:
    return f"\033[31m{text}\033[0m"


def format_mbu(mbu: float | None) -> str:
    if mbu is None:
        return "N/A"
    text = f"{mbu * 100:.2f}%"
    if mbu < 0.30:
        return color_red(text)
    return text


def format_utilization(result: PerfResult, mixed_metrics: bool) -> str:
    use_mfu = result.s_q > 1
    value = result.mfu if use_mfu else result.mbu
    if value is None:
        text = "N/A"
    else:
        text = f"{value * 100:.2f}%"
        if value < 0.30:
            text = color_red(text)
    if mixed_metrics:
        return f"{'MFU' if use_mfu else 'MBU'} {text}"
    return text


def make_problem_shape(t: TestParam) -> str:
    return (
        f"b={t.b},sq={t.s_q},sk={t.s_k},hq={t.h_q},"
        f"hkv={t.h_kv},d={t.d},blk={t.block_size},"
        f"kv_layout={'nc' if t.use_non_contiguous_kv else 'c'}"
    )


def print_perf_summary_table(results: List[PerfResult]) -> None:
    if not results:
        print("No performance results to summarize.")
        return

    has_mbu = any(r.s_q <= 1 for r in results)
    has_mfu = any(r.s_q > 1 for r in results)
    mixed_metrics = has_mbu and has_mfu
    utilization_header = "MBU/MFU" if mixed_metrics else "MFU" if has_mfu else "MBU"

    headers = [
        "problem_shape",
        "varlen",
        "sink",
        "splits",
        "mean_kv_len",
        "time (ms)",
        "TFlops",
        "GB/s",
        utilization_header,
    ]
    rows = [
        [
            r.problem_shape,
            "Y" if r.is_varlen else "N",
            "Y" if r.use_sink else "N",
            str(r.num_splits),
            f"{r.mean_kv:.1f}",
            f"{r.time_ms:.3f}",
            f"{r.tflops:.2f}",
            f"{r.gbps:.2f}",
            format_utilization(r, mixed_metrics),
        ]
        for r in results
    ]

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], visible_len(cell))

    def pad_cell(cell: str, width: int) -> str:
        padding = max(0, width - visible_len(cell))
        return cell + (" " * padding)

    def fmt_row(row: List[str]) -> str:
        return " | ".join(pad_cell(cell, widths[i]) for i, cell in enumerate(row))

    separator = "-|-".join("-" * w for w in widths)

    print("\n=== Performance Summary ===")
    print(fmt_row(headers))
    print(separator)
    for row in rows:
        print(fmt_row(row))

    utilization_vals = [
        r.mfu if r.s_q > 1 else r.mbu
        for r in results
        if (r.mfu if r.s_q > 1 else r.mbu) is not None
    ]
    avg_utilization_str = (
        f"{(sum(utilization_vals) / len(utilization_vals)) * 100:.2f}%"
        if utilization_vals else "N/A"
    )
    print("-" * len(separator))
    print(f"Avg {utilization_header}: {avg_utilization_str}")


def resolve_peak_bandwidth_gbps(args: argparse.Namespace) -> float | None:
    if args.peak_bandwidth_gbps > 0:
        print(f"Using peak bandwidth from CLI: {args.peak_bandwidth_gbps:.2f} GB/s")
        return args.peak_bandwidth_gbps

    print("Peak bandwidth unavailable (no --peak-bandwidth-gbps); MBU will be shown as N/A")
    return None


def resolve_peak_tflops(args: argparse.Namespace) -> float | None:
    if args.peak_tflops > 0:
        print(f"Using peak TFLOPS from CLI: {args.peak_tflops:.2f}")
        return args.peak_tflops

    print("Peak TFLOPS unavailable (no --peak-tflops); MFU will be shown as N/A")
    return None

def parse_int_csv(value: str, name: str, allow_zero: bool = False) -> List[int]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if not parts:
        raise ValueError(f"{name} must contain at least one integer")

    out: List[int] = []
    for p in parts:
        try:
            v = int(p)
        except ValueError as e:
            raise ValueError(f"{name} must be comma-separated integers, got `{value}`") from e
        if allow_zero:
            if v < 0:
                raise ValueError(f"{name} values must be >= 0, got {v}")
        else:
            if v <= 0:
                raise ValueError(f"{name} values must be > 0, got {v}")
        out.append(v)

    return out


def build_perf_cases_from_args(args: argparse.Namespace) -> List[TestParam]:
    bs_list = parse_int_csv(args.bs, "bs")
    sq_list = parse_int_csv(args.s_q, "s_q")
    skv_list = parse_int_csv(args.s_kv, "s_kv")
    hq_list = parse_int_csv(args.h_q, "h_q")
    hkv_list = parse_int_csv(args.h_kv, "h_kv")
    d_list = parse_int_csv(args.d, "d")
    splits_list = parse_int_csv(args.num_splits, "num_splits", allow_zero=True)

    cases: List[TestParam] = []
    for bs, s_q, s_kv, h_q, h_kv, d, num_splits in itertools.product(
        bs_list,
        sq_list,
        skv_list,
        hq_list,
        hkv_list,
        d_list,
        splits_list,
    ):
        cases.append(
            TestParam(
                b=bs,
                s_q=s_q,
                s_k=s_kv,
                is_varlen=args.is_varlen or s_q > 1,
                test_performance=True,
                have_zero_seqlen_k=args.have_zero_seqlen_k,
                block_size=args.block_size,
                h_q=h_q,
                h_kv=h_kv,
                d=d,
                seed=args.seed,
                num_splits=num_splits,
                use_single_event=args.use_single_event,
                use_sink=args.use_sink,
                use_non_contiguous_kv=args.use_non_contiguous_kv,
                causal=args.causal,
                window_size=(args.window_size_left, args.window_size_right),
            )
        )

    return cases


def get_cos_diff(ans: torch.Tensor, ref: torch.Tensor) -> float:
    ans, ref = ans.double(), ref.double()
    if (ref * ref).sum().item() < 1e-12:
        return 0
    denominator = (ans * ans + ref * ref).sum().item()
    sim = 2 * (ans * ref).sum().item() / denominator
    return 1 - sim


def check_is_allclose(name: str, ans: torch.Tensor, ref: torch.Tensor,
                      abs_tol: float = 1e-5, rel_tol: float = 1e-2,
                      cos_diff_tol: float = 1e-7, quiet: bool = False) -> bool:
    assert ans.shape == ref.shape, f"`{name}` Shape mismatch: {ans.shape} vs {ref.shape}"
    assert ans.dtype == ref.dtype, f"`{name}` Dtype mismatch: {ans.dtype} vs {ref.dtype}"

    ans = ans.clone().to(torch.float)
    ref = ref.clone().to(torch.float)

    def report_err(*args, **kwargs):
        if not quiet:
            print(*args, **kwargs)

    def deal_with_anomalies(val: float):
        ref_mask = (ref == val) if (val == val) else (ref != ref)
        ans_mask = (ans == val) if (val == val) else (ans != ans)
        ref[ref_mask] = 0.0
        ans[ans_mask] = 0.0
        if not torch.equal(ref_mask, ans_mask):
            report_err(f"`{name}` Anomaly number `{val}` mismatch: "
                       f"{ans_mask.sum().item()} in ans but {ref_mask.sum().item()} in ref")
            return False
        return True

    ok = True
    ok &= deal_with_anomalies(float("inf"))
    ok &= deal_with_anomalies(float("-inf"))
    ok &= deal_with_anomalies(float("nan"))

    cos_diff = get_cos_diff(ans, ref)
    raw_abs_err = torch.abs(ans - ref)
    raw_rel_err = raw_abs_err / (torch.abs(ref) + 1e-6)
    rel_err = raw_rel_err.masked_fill(raw_abs_err < abs_tol, 0)
    abs_err = raw_abs_err.masked_fill(raw_rel_err < rel_tol, 0)
    pass_mask = (abs_err < abs_tol) | (rel_err < rel_tol)

    if not ok:
        return False

    if not pass_mask.all():
        report_err(f"`{name}` mismatch")
        max_abs = torch.argmax(abs_err, keepdim=True).item()
        max_rel = torch.argmax(rel_err, keepdim=True).item()

        def pos(t: torch.Tensor, p: int) -> List[int]:
            r = []
            for s in t.shape[::-1]:
                r.append(p % s)
                p //= s
            return r[::-1]

        report_err(f"max abs err: {torch.max(abs_err).item()}: pos {pos(ans, max_abs)}, "
                   f"{ans.reshape(-1)[max_abs].item()} vs {ref.reshape(-1)[max_abs].item()}")
        report_err(f"max rel err: {torch.max(rel_err).item()}: pos {pos(ans, max_rel)}, "
                   f"{ans.reshape(-1)[max_rel].item()} vs {ref.reshape(-1)[max_rel].item()}")
        report_err(f"{pass_mask.sum()} out of {pass_mask.numel()} passed "
                   f"({pass_mask.sum() / pass_mask.numel() * 100.0:.2f}%)")
        report_err(f"Cosine diff: {cos_diff} (threshold: {cos_diff_tol})")
        return False
    if abs(cos_diff) > cos_diff_tol:
        report_err(f"`{name}` Cosine diff too large: {cos_diff} vs {cos_diff_tol}")
        return False
    return True


def generate_test_data(t: TestParam):
    """Generate paged-KV test data for MHA decode.

    Returns: cache_seqlens, q, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, block_table,
             blocked_k, blocked_v
    """
    random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.xpu.manual_seed(t.seed)
    assert t.h_q % t.h_kv == 0

    cache_seqlens_cpu = torch.full((t.b,), t.s_k, dtype=torch.int32, device='cpu')
    if t.is_varlen:
        for i in range(t.b):
            cache_seqlens_cpu[i] = max(int(random.normalvariate(t.s_k, t.s_k / 2)), t.s_q)
    if t.have_zero_seqlen_k:
        zeros_mask = torch.randn(t.b, dtype=torch.float32, device='cpu') > 0
        cache_seqlens_cpu[zeros_mask] = 0

    max_seqlen = int(cache_seqlens_cpu.max().item())
    max_seqlen_pad = ((max_seqlen + 255) // 256) * 256
    cache_seqlens = cache_seqlens_cpu.xpu()

    q = (torch.randn(t.b, t.s_q, t.h_q, t.d) / 10).clamp_(-1.0, 1.0)

    cu_seqlens_q = torch.arange(0, t.b + 1, dtype=torch.int32) * t.s_q
    cu_seqlens_k = torch.zeros(t.b + 1, dtype=torch.int32)
    cu_seqlens_k[1:] = torch.cumsum(cache_seqlens_cpu, dim=0)
    max_seqlen_q = t.s_q

    num_blocks = t.b * max_seqlen_pad // t.block_size
    block_table = torch.arange(num_blocks, dtype=torch.int32).view(t.b, max_seqlen_pad // t.block_size)
    block_table = block_table.view(-1)[torch.randperm(block_table.numel())].view(t.b, -1)

    _kv = (torch.randn(num_blocks, 2, t.block_size, t.h_kv, t.d) / 10).clamp_(-1.0, 1.0)
    if t.use_non_contiguous_kv:
        blocked_k = _kv[:, 0]  # stride(0) = 2*block_size*h_kv*d (non-contiguous)
        blocked_v = _kv[:, 1]
    else:
        blocked_k = _kv[:, 0].contiguous()
        blocked_v = _kv[:, 1].contiguous()

    for i in range(t.b):
        cur_len = int(cache_seqlens_cpu[i].item())
        cur_num_blocks = (cur_len + t.block_size - 1) // t.block_size
        blocked_k[block_table[i][cur_num_blocks:]] = 0
        blocked_v[block_table[i][cur_num_blocks:]] = 0
        if cur_len % t.block_size != 0:
            blocked_k[block_table[i][cur_num_blocks - 1]][cur_len % t.block_size:] = 0
            blocked_v[block_table[i][cur_num_blocks - 1]][cur_len % t.block_size:] = 0
        block_table[i][cur_num_blocks:] = 2147480000

    return (cache_seqlens, q.to("xpu"), cu_seqlens_q.to("xpu"), cu_seqlens_k.to("xpu"), max_seqlen_q, max_seqlen,
            block_table.to("xpu"), blocked_k.to("xpu"), blocked_v.to("xpu"))


def reference_torch(cache_seqlens: torch.Tensor, block_table: torch.Tensor,
                    q: torch.Tensor, blocked_k: torch.Tensor, blocked_v: torch.Tensor,
                    sinks: Optional[torch.Tensor] = None,
                    causal: bool = False,
                    window_size: Tuple[int, int] = (-1, -1)
                    ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reference MHA/GQA implementation in fp32."""
    def sdp(query: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: Optional[torch.Tensor] = None):
        # query: [h_q, s_q, d], k/v: [h_kv, s_k, d]
        h_q = query.size(0)
        h_kv = k.size(0)
        s_q = query.size(-2)
        s_k = k.size(-2)
        query = query.float()
        k = k.float()
        v = v.float()
        if h_kv != h_q:
            k = k.repeat_interleave(h_q // h_kv, dim=0)
            v = v.repeat_interleave(h_q // h_kv, dim=0)
        k[k != k] = 0.0
        v[v != v] = 0.0
        attn = query @ k.transpose(-2, -1)
        attn /= math.sqrt(query.size(-1))
        row_idx = torch.arange(s_q, device=attn.device).view(1, s_q, 1)
        col_idx = torch.arange(s_k, device=attn.device).view(1, 1, s_k)
        row_shift = s_k - s_q
        mask = torch.zeros((1, s_q, s_k), dtype=torch.bool, device=attn.device)
        if causal:
            mask |= col_idx > row_idx + row_shift
        if window_size != (-1, -1):
            window_left, window_right = window_size
            if window_left != -1:
                mask |= col_idx < row_idx + row_shift - window_left
            if window_right != -1:
                mask |= col_idx > row_idx + row_shift + window_right
        if mask.any():
            attn = attn.masked_fill(mask, float("-inf"))
        if sink is not None:
            sink = sink.float().view(h_q, 1, 1).expand(h_q, s_q, 1)
            attn_with_sink = torch.cat([attn, sink], dim=-1)
            lse = attn_with_sink.logsumexp(dim=-1)
            attn = torch.softmax(attn_with_sink, dim=-1, dtype=torch.float32)[..., :s_k]
        else:
            lse = attn.logsumexp(dim=-1)
            attn = torch.softmax(attn, dim=-1, dtype=torch.float32)
        out = attn @ v
        lonely = (lse == float("-inf"))
        out[lonely.unsqueeze(-1).broadcast_to(h_q, s_q, v.size(-1))] = 0.0
        lse[lonely] = float("+inf")
        return out, lse

    b, s_q, h_q, d = q.size()
    block_size = blocked_k.size(1)
    h_kv = blocked_k.size(2)
    dv = blocked_v.size(-1)
    cache_seqlens_cpu = cache_seqlens.cpu()
    out_ref = torch.empty(b, s_q, h_q, dv, dtype=torch.float32)
    lse_ref = torch.empty(b, h_q, s_q, dtype=torch.float32)
    for i in range(b):
        cur_len = int(cache_seqlens_cpu[i].item())
        cur_num_blocks = (cur_len + block_size - 1) // block_size
        idx = block_table[i][:cur_num_blocks]
        k_i = blocked_k[idx].view(-1, h_kv, d)[:cur_len, ...]
        v_i = blocked_v[idx].view(-1, h_kv, dv)[:cur_len, ...]
        cur_out, cur_lse = sdp(q[i].transpose(0, 1),
                               k_i.transpose(0, 1),
                               v_i.transpose(0, 1),
                               sinks)
        out_ref[i] = cur_out.transpose(0, 1)
        lse_ref[i] = cur_lse
    return out_ref.to(q.dtype), lse_ref


@torch.inference_mode()
def _run_mha(
    t: TestParam,
    peak_bandwidth_gbps: float | None = None,
    peak_tflops: float | None = None,
) -> PerfResult | None:
    print('-------------------------------')
    print(f"Running on {t}...")

    torch.xpu.synchronize()
    (cache_seqlens, q, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
     block_table, blocked_k, blocked_v) = generate_test_data(t)
    sinks = None
    if t.use_sink:
        sinks = (torch.randn(t.h_q, dtype=torch.float32, device="xpu") / 8).to(q.dtype)
        assert sinks.shape == (t.h_q,), f"sinks must be [num_q_heads], got {tuple(sinks.shape)}"

    def run(block_table_):
        if t.s_q > 1:
            result = flash_attn_varlen_func(
                q.view(-1, q.size(-2), q.size(-1)),
                blocked_k,
                blocked_v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                block_table=block_table_,
                softmax_scale=None,
                causal=t.causal,
                window_size=t.window_size,
                sinks=sinks,
                num_splits=t.num_splits,
                return_softmax_lse=True,
            )
            return result[0], result[1], None, None
        return flash_attn_with_kvcache(
            q.view(-1, q.size(-2), q.size(-1)),
            blocked_k,
            blocked_v,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_splits=t.num_splits,
            page_table=block_table_,
            sinks=sinks,
            causal=t.causal,
            window_size=t.window_size,
            scheduler_metadata=None,
            return_softmax_lse=True,
        )

    out_ans, lse_ans, *_ = run(block_table)
    out_ans = out_ans.view(t.b, t.s_q, t.h_q, t.d)
    lse_ans = lse_ans.view(t.b, t.s_q, t.h_q).transpose(1, 2)

    out_ref, lse_ref = reference_torch(
        cache_seqlens,
        block_table,
        q,
        blocked_k,
        blocked_v,
        sinks=sinks,
        causal=t.causal,
        window_size=t.window_size)
    print("real kv length:", cache_seqlens.cpu().tolist())

    if not t.test_performance:
        ok = True
        ok &= check_is_allclose("out", out_ans, out_ref, abs_tol=8e-4, rel_tol=2.01 / 128, cos_diff_tol=5e-6)
        ok &= check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01 / 65536)
        if not ok:
           print("Warning: similarity check failed")
        torch.testing.assert_close(out_ans, out_ref, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(lse_ans, lse_ref, atol=1e-3, rtol=1e-3)
    else:
        for _ in range(5):
            run(block_table)
        torch.xpu.synchronize()

        max_seqlen_pad = ((max_seqlen_k + 255) // 256) * 256
        num_blocks = t.b * max_seqlen_pad // t.block_size

        num_iters = 100
        starts = [torch.xpu.Event(enable_timing=True) for _ in range(num_iters)]
        ends = [torch.xpu.Event(enable_timing=True) for _ in range(num_iters)]
        if t.use_single_event:
            starts[0].record()
            for i in range(num_iters):
                # simulate cold cache
                block_tables = torch.randint(0,
                                         num_blocks,
                                         (t.b, max_seqlen_pad // t.block_size),
                                         dtype=torch.int32, device="xpu")
                run(block_tables)
            ends[0].record()
            torch.xpu.synchronize()
            time_ms = starts[0].elapsed_time(ends[0]) / num_iters
        else:
            for i in range(num_iters):
                # simulate cold cache
                block_tables = torch.randint(0,
                                         num_blocks,
                                         (t.b, max_seqlen_pad // t.block_size),
                                         dtype=torch.int32, device="xpu")
                starts[i].record()
                run(block_tables)
                ends[i].record()
            torch.xpu.synchronize()
            time_ms = sum(starts[i].elapsed_time(ends[i]) for i in range(num_iters)) / num_iters

        mean_kv = cache_seqlens.float().mean().item()

        # Effective q-k pairs: causal prefill computes only the lower-triangular region.
        full_pairs = t.s_q * mean_kv
        if t.causal and t.s_q > 1:
            triangular_cut = t.s_q * (t.s_q - 1) / 2
            effective_pairs = max(0.0, full_pairs - triangular_cut)
        else:
            effective_pairs = full_pairs

        flops = t.b * t.h_q * effective_pairs * (2 * t.d + 2 * t.d)
        q_es = torch.bfloat16.itemsize
        kv_tok = t.d * torch.bfloat16.itemsize
        kv_pair_ratio = (effective_pairs / full_pairs) if full_pairs > 0 else 0.0
        bytes_ = t.b * (
            t.s_q * t.h_q * t.d * q_es +
            mean_kv * t.h_kv * kv_tok * 2 * kv_pair_ratio +  # K and V
            t.s_q * t.h_q * t.d * q_es        # output
        )
        tflops = flops / time_ms / 1e9
        gbps = bytes_ / time_ms / 1e6
        mbu = (
            gbps / peak_bandwidth_gbps
            if peak_bandwidth_gbps is not None and peak_bandwidth_gbps > 0
            else None
        )
        mfu = (
            tflops / peak_tflops
            if t.s_q > 1 and peak_tflops is not None and peak_tflops > 0
            else None
        )
        if t.s_q > 1 and mfu is not None:
            print(f"{time_ms:.3f} ms, {tflops:.2f} TFLOPS, {gbps:.2f} GB/s, MFU={mfu * 100:.2f}%")
        elif t.s_q <= 1 and mbu is not None:
            print(f"{time_ms:.3f} ms, {tflops:.2f} TFLOPS, {gbps:.2f} GB/s, MBU={mbu * 100:.2f}%")
        else:
            print(f"{time_ms:.3f} ms, {tflops:.2f} TFLOPS, {gbps:.2f} GB/s")

        return PerfResult(
            problem_shape=make_problem_shape(t),
            s_q=t.s_q,
            is_varlen=t.is_varlen,
            use_sink=t.use_sink,
            num_splits=t.num_splits,
            mean_kv=mean_kv,
            time_ms=time_ms,
            tflops=tflops,
            gbps=gbps,
            mbu=mbu,
            mfu=mfu,
        )

    return None


def test_mha(
    t: TestParam | None = None,
    peak_bandwidth_gbps: float | None = None,
    peak_tflops: float | None = None,
) -> PerfResult | None:
    test_cases = ACTIVE_SCOPE_PARAMS["t"] if t is None else [t]
    result = None
    for test_case in test_cases:
        result = _run_mha(
            test_case,
            peak_bandwidth_gbps=peak_bandwidth_gbps,
            peak_tflops=peak_tflops,
        )
    return result


def main(torch_dtype, args: argparse.Namespace):
    device = torch.device("xpu")
    torch.set_default_dtype(torch_dtype)
    torch.set_default_device(device)
    perf_cases = [
        TestParam(b=bs, s_q=1, s_k=s_k, is_varlen=True, test_performance=True,
                  h_q=h_q, h_kv=h_kv, d=d)
        for bs in [1, 4, 8]
        for h_q, h_kv in [(32, 8), (32, 32)]
        for d in [128]
        for s_k in [1024, 2048, 4096, 8192]
    ]

    if args.perf:
        cases = build_perf_cases_from_args(args)
    elif args.acc:
        cases = _build_correctness_cases() + _build_sink_correctness_cases() + _build_local_correctness_cases()
    else:
        cases = _build_simple_cases()

    for c in cases:
        c.use_non_contiguous_kv = args.use_non_contiguous_kv

    peak_bandwidth_gbps = resolve_peak_bandwidth_gbps(args) if args.perf else None
    peak_tflops = resolve_peak_tflops(args) if args.perf else None

    perf_results: List[PerfResult] = []
    for c in cases:
        result = _run_mha(
            c,
            peak_bandwidth_gbps=peak_bandwidth_gbps,
            peak_tflops=peak_tflops,
        )
        if args.perf and result is not None:
            perf_results.append(result)

    if args.perf:
        print_perf_summary_table(perf_results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", type=str, choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--perf", action="store_true",
                        help="Run custom performance cases from CLI arguments")
    parser.add_argument("--acc", action="store_true",
                        help="Run full correctness matrix instead of default simple cases")
    parser.add_argument("--bs", type=str, default="1",
                        help="Comma-separated batch sizes, e.g. '1,4,8'")
    parser.add_argument("--seqlen-q", dest="s_q", type=str, default="1",
                        help="Comma-separated query lengths per request")
    parser.add_argument("--seqlen-kv", dest="s_kv", type=str, default="2048",
                        help="Comma-separated KV sequence lengths")
    parser.add_argument("--head-q", dest="h_q", type=str, default="32",
                        help="Comma-separated Q head counts")
    parser.add_argument("--head-kv", dest="h_kv", type=str, default="8",
                        help="Comma-separated KV head counts")
    parser.add_argument("--d", type=str, default="128",
                        help="Comma-separated head dimensions")
    parser.add_argument("--num-splits", type=str, default="0",
                        help="Comma-separated num_splits values")
    parser.add_argument("--varlen", dest="is_varlen", action="store_true",
                        help="Use variable-length KV seqlens in generated perf cases")
    parser.add_argument("--have-zero-seqlen-k", action="store_true",
                        help="Allow zero-length KV sequences in generated perf cases")
    parser.add_argument("--block-size", type=int, default=64,
                        help="Paged KV block size")
    parser.add_argument("--seed", type=int, default=0,
                        help="Random seed for generated perf cases")
    parser.add_argument("--peak-bandwidth-gbps", type=float, default=0.0,
                        help="Peak memory bandwidth in GB/s used to compute MBU; "
                             "if <= 0, MBU is shown as N/A")
    parser.add_argument("--peak-tflops", type=float, default=0.0,
                        help="Peak TFLOPS used to compute MFU for s_q > 1; "
                            "if <= 0, MFU is shown as N/A")
    parser.add_argument("--single-event", dest="use_single_event", action="store_true",
                        help="Use a single XPU event for timing in performance tests")
    parser.add_argument("--sink", dest="use_sink", action="store_true",
                        help="Enable softmax sink and use sink tensor shape [num_q_heads] in perf cases")
    parser.add_argument("--non-contiguous-kv", dest="use_non_contiguous_kv",
                        action="store_true", default=False,
                        help="Use non-contiguous paged KV cache layout.")
    parser.add_argument("--causal", action="store_true",
                        help="Enable causal masking in generated perf cases")
    parser.add_argument("--window-size-left", type=int, default=-1,
                        help="Left side local attention window; -1 disables local left bound")
    parser.add_argument("--window-size-right", type=int, default=-1,
                        help="Right side local attention window; -1 disables local right bound")
    args = parser.parse_args()
    if args.perf and args.acc:
        raise ValueError("--perf and --acc are mutually exclusive")
    main(torch.bfloat16 if args.dtype == "bf16" else torch.float16, args)
