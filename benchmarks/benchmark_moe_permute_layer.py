# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Stage-by-stage latency of the vLLM-style MoE layer on deepklox:

    permute -> gemm1 (W13) -> act (SiLU-and-mul) -> gemm2 (W2) -> unpermute

and the whole layer end to end (e2e), bf16, single XPU.

Each stage, and the whole layer, is its own measured region holding the call and
its completion wait only (launch + kernel + return). Every
input of a stage is produced and drained before its region opens, a dirty L2 sweep
(benchmarks/utils.py flush_l2_cache) runs before each launch and is
drained too (--cache=hot skips it), and the
outputs are preallocated so no region allocates. The reported KPI is the region
median; the "host us" row is the median host issue time (launch + return, no
completion wait), measured directly, not inferred by subtracting device time
from the region. --device-time adds the per-call kernel device span per stage
from a separate torch-profiler pass under the same --cache policy (the
profiler perturbs the region; quote the KPI from the default run).

Cases are "T:H:I:E:topk" (tokens, hidden, intermediate per expert, experts,
top-k); the default set covers decode and prefill batch sizes on Qwen3-30B-A3B,
Qwen3-235B-A22B, gpt-oss-20b, Qwen3.8-Flash-Next, Qwen3.5-397B-A17B and
DeepSeek-V4.1-Flash-1017 sized layers (shapes from each model's published
Hugging Face config). Qwen3.8-Flash-Next, Qwen3.5-397B-A17B and
DeepSeek-V4.1-Flash-1017 also route a shared expert outside this layer's
top-k path, added to `out` by the caller via moe_unpermute's accumulate;
this benchmark only covers the per-token top-k experts. --verify's fp32
per-expert reference needs a oneDNN build where `jit:gemm:any` fp32 matmul
returns correct rows for products with fewer than 16 rows at large K (true
from oneDNN v3.14.0 commit e30ded459c47537fbafb2c8331c0e4b5fd0b512e / torch
2.16.0a0+git564c8ec on); on an older build, DeepSeek-V4.1-Flash-1017's
--verify may show a spurious mismatch that is the reference, not moe_gemm.
Routing is a random
distinct top-k per token (uniform on average), or --routing=zipf for skewed
expert loads.

  python benchmarks/benchmark_moe_permute_layer.py [--cases 128:2048:768:128:8 ...]
      [--iterations 100] [--routing uniform|zipf] [--cache flush|hot]
      [--device-time] [--csv out.csv] [--verify]
"""
import argparse
import csv
import statistics
import sys
import time
from functools import partial

import torch

import deepklox
from deepklox import MoEPermuteWorkspace, moe_gemm, moe_permute, moe_unpermute
from deepklox import prepack_moe_weights_xe3

try:
    from benchmarks.utils import bench_gpu_time, flush_l2_cache
except ModuleNotFoundError:  # run as a script from benchmarks/
    from utils import bench_gpu_time, flush_l2_cache

STAGES = ("permute", "gemm1", "act", "gemm2", "unpermute", "e2e")

_MODELS = {  # H, I, E, topk
    "qwen3-30b-a3b": (2048, 768, 128, 8),
    "qwen3-235b-a22b": (4096, 1536, 128, 8),
    "gpt-oss-20b": (2880, 2880, 32, 4),
    "qwen3.8-flash-next": (2560, 640, 512, 10),
    "qwen3.5-397b-a17b": (4096, 1024, 512, 10),
    "deepseek-v4.1-flash": (5120, 2304, 384, 6),
}
DEFAULT_TOKENS = (1, 16, 128, 1024, 4096, 16384)
DEFAULT_CASES = [
    f"{t}:{h}:{i}:{e}:{k}" for (h, i, e, k) in _MODELS.values() for t in DEFAULT_TOKENS
]


def parse_case(text):
    t, h, i, e, k = (int(x) for x in text.split(":"))
    return t, h, i, e, k


def make_routing(t, e, k, routing, device):
    if routing == "zipf":
        p = 1.0 / torch.arange(1, e + 1, dtype=torch.float32) ** 1.2
        ids = torch.multinomial(p.expand(t, e), k)
        w = torch.rand(t, k).softmax(-1)
        return ids.to(device, torch.int32), w.to(device)
    logits = torch.randn(t, e, device=device)
    w, ids = logits.softmax(-1).topk(k, dim=-1)
    return ids.to(torch.int32), w


class Layer:
    """One MoE layer with every buffer preallocated; each stage is a bound call."""

    def __init__(self, t, h, inter, e, k, routing, device="xpu"):
        torch.manual_seed(0)
        dt = torch.bfloat16
        self.shape = (t, h, inter, e, k)
        self.x = torch.randn(t, h, device=device, dtype=dt) * 0.5
        self.w13_ref = torch.randn(e, 2 * inter, h, device=device, dtype=dt) * 0.05
        self.w2_ref = torch.randn(e, h, inter, device=device, dtype=dt) * 0.05
        self.w13 = prepack_moe_weights_xe3(self.w13_ref)
        self.w2 = prepack_moe_weights_xe3(self.w2_ref)
        self.ids, self.topk_w = make_routing(t, e, k, routing, device)
        rows = t * k
        self.ws = MoEPermuteWorkspace(max_tokens=t, topk=k, num_local_experts=e,
                                      hidden_size=h, dtype=dt, device=device)
        self.h1 = torch.empty(rows, 2 * inter, device=device, dtype=dt)
        self.act = torch.empty(rows, inter, device=device, dtype=dt)
        self.act_f32 = torch.empty(rows, inter, device=device, dtype=torch.float32)
        self.h2 = torch.empty(rows, h, device=device, dtype=dt)
        self.out = torch.empty(t, h, device=device, dtype=dt)
        self.inter = inter
        self.e = e
        # Produce every stage's inputs once.
        self.permute()
        self.gemm1()
        self.act_fn()
        self.gemm2()
        self.unpermute()
        torch.xpu.synchronize()

    def permute(self):
        r = moe_permute(self.x, self.ids, num_experts=self.e, workspace=self.ws)
        self.grouped, _, self.m_counts, self.inv, _ = r

    def gemm1(self):
        moe_gemm(self.grouped, self.w13, m_counts=self.m_counts, out=self.h1)

    def act_fn(self):
        # vLLM's silu_and_mul on XPU comes from vllm_xpu_kernels; the torch form
        # stands in so the benchmark runs without vLLM installed.
        # The tests' rule, SiLU(gate) * up in fp32 and one bf16 rounding, done in
        # preallocated fp32 storage so the region allocates nothing.
        g, u = self.h1[:, : self.inter], self.h1[:, self.inter:]
        self.act_f32.copy_(g)
        torch.nn.functional.silu(self.act_f32, inplace=True)
        self.act_f32.mul_(u)
        self.act.copy_(self.act_f32)

    def gemm2(self):
        moe_gemm(self.act, self.w2, m_counts=self.m_counts, out=self.h2)

    def unpermute(self):
        moe_unpermute(self.h2, self.topk_w, self.inv, out=self.out)

    def e2e(self):
        self.permute()
        self.gemm1()
        self.act_fn()
        self.gemm2()
        self.unpermute()

    def stage(self, name):
        return {"permute": self.permute, "gemm1": self.gemm1, "act": self.act_fn,
                "gemm2": self.gemm2, "unpermute": self.unpermute, "e2e": self.e2e}[name]

    def reference(self):
        t, h, inter, e, k = self.shape
        ref = torch.zeros(t, h, device=self.x.device, dtype=torch.float32)
        for ex in range(e):
            tok, slot = (self.ids == ex).nonzero(as_tuple=True)
            n = tok.numel()
            if n == 0:
                continue
            # On the repository's pinned torch==2.15.0+xpu, the oneDNN fp32 GEMM
            # workaround: zero-pad to at least 16 rows through both GEMMs, then
            # slice back before index_add_ (matches
            # tests/test_moe_permute.py::_fused_moe_ref).
            rows = self.x[tok].float()
            if n < 16:
                rows = torch.cat([rows, rows.new_zeros(16 - n, rows.shape[1])], dim=0)
            # Rounded to bf16 where the kernels store, as test_fused_moe's reference.
            y = (rows @ self.w13_ref[ex].float().T).bfloat16().float()
            a = (torch.nn.functional.silu(y[:, :inter]) * y[:, inter:]).bfloat16().float()
            o = (a @ self.w2_ref[ex].float().T).bfloat16().float()[:n]
            ref.index_add_(0, tok, self.topk_w[tok, slot].unsqueeze(1).float() * o)
        return ref


def measure(call, iterations, warmup, flush):
    """Returns (region_times, host_issue_times), both us, launch + kernel +
    return vs. launch + return only (`t1` taken right after `call()`, before
    the completion wait)."""
    for _ in range(warmup):
        flush()
        call()
    torch.xpu.synchronize()
    stream = torch.xpu.current_stream()
    wait = getattr(stream, "synchronize", None) or torch.xpu.synchronize
    times, issue_times = [], []
    for _ in range(iterations):
        flush()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        call()
        t1 = time.perf_counter()
        wait()
        issue_times.append((t1 - t0) * 1e6)
        times.append((time.perf_counter() - t0) * 1e6)
    return times, issue_times


def device_times(layer, iterations, flush):
    """Per-call XPU kernel span per stage (us, median over calls), with
    a dirty sweep unless `flush` is False, matching the region cache policy."""
    return {name: statistics.median(bench_gpu_time(
                layer.stage(name), dry_run_iters=0, repeat_iters=iterations,
                enable_profiler=True, cold_l2_cache=flush, l2_flush_mode="dirty"
            )) * 1e3
            for name in STAGES}


def bytes_moved(t, h, inter, active_e, k):
    """Byte model per stage (bf16 unless noted): each tensor read or written
    once. `act` goes through an fp32 intermediate across 4 ops (copy g in,
    silu in place, mul by u, copy out to bf16): 3 bf16 touches (g in, u in,
    act out) + 6 fp32 touches (copy out/in, silu in/out, mul in/out).
    `active_e`, not the case's total expert count: the grouped GEMM only
    touches an expert's weight tile when it has routed rows."""
    rows, b, f = t * k, 2, 4
    return {
        "permute": rows * h * b * 2 + rows * 4 * 3,
        "gemm1": rows * h * b + active_e * 2 * inter * h * b + rows * 2 * inter * b,
        "act": rows * inter * (3 * b + 6 * f),
        "gemm2": rows * inter * b + active_e * h * inter * b + rows * h * b,
        "unpermute": rows * h * b + t * h * b + rows * 8,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", nargs="*", default=DEFAULT_CASES)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--routing", choices=("uniform", "zipf"), default="uniform")
    p.add_argument("--cache", choices=("flush", "hot"), default="flush")
    p.add_argument("--device-time", action="store_true")
    p.add_argument("--verify", action="store_true",
                   help="check the e2e output against an fp32 per-expert reference "
                        "first, with test_fused_moe's rule (atol = rtol = 2e-2 and a "
                        "relative Frobenius error below 1e-2)")
    p.add_argument("--csv")
    args = p.parse_args(argv)

    print(f"XPU {torch.xpu.device_count()} {torch.xpu.get_device_name()}")
    print(f"deepklox {deepklox.__file__}")
    flush_cache = args.cache == "flush"
    flush_fn = partial(flush_l2_cache, "dirty") if flush_cache else lambda: None  # noqa: E731

    rows_out = []
    header = f"{'case':<26}" + "".join(f"{s:>11}" for s in STAGES) + f"{'sum':>11}"
    print(f"routing={args.routing} cache={args.cache} iterations={args.iterations} "
          "(median us, region = launch + kernel + return)")
    print(header)
    errors = 0
    for text in args.cases:
        t, h, inter, e, k = parse_case(text)
        layer = None
        active_e = None
        try:
            layer = Layer(t, h, inter, e, k, args.routing)
            active_e = int((layer.m_counts > 0).sum().item())
            verify = ""
            if args.verify:
                layer.e2e()
                ref = layer.reference()
                err = (layer.out.float() - ref).abs()
                # test_fused_moe's rule: |out - ref| <= 2e-2 + 2e-2 * |ref| per
                # element (torch.testing.assert_close) and a relative Frobenius
                # error below 1e-2. A non-finite error fails too: NaN > x is False.
                bad = ((err > 2e-2 + 2e-2 * ref.abs()) | ~torch.isfinite(err)).sum().item()
                rel = (err.norm() / ref.norm().clamp(min=1e-12)).item()
                verify = (f"max_abs={err.max().item():.4f} rel={rel:.2e} "
                          f"ref_max={ref.abs().max().item():.2f}")
                if bad or not rel < 1e-2:
                    errors += 1
                    verify += f" FAIL ({bad} elements)"
            med, host = {}, {}
            for s in STAGES:
                region, issue = measure(layer.stage(s), args.iterations, args.warmup, flush_fn)
                med[s] = statistics.median(region)
                host[s] = statistics.median(issue)
            dev = device_times(layer, min(args.iterations, 20), flush_cache) \
                if args.device_time else {}
        except Exception as exc:  # one bad case must not hide the rest
            errors += 1
            print(f"{text:<26} error: {type(exc).__name__}: {exc}", flush=True)
            continue
        finally:  # a failed case must not keep its buffers alive into the next one
            del layer
            torch.xpu.empty_cache()
        parts = sum(med[s] for s in STAGES[:-1])
        print(f"{text:<26}" + "".join(f"{med[s]:>11.2f}" for s in STAGES)
              + f"{parts:>11.2f} {verify}", flush=True)
        model = bytes_moved(t, h, inter, active_e, k)
        for s in STAGES:
            row = {"case": text, "tokens": t, "hidden": h, "inter": inter, "experts": e,
                   "topk": k, "routing": args.routing, "cache": args.cache,
                   "stage": s, "median_us": round(med[s], 3),
                   "host_us": round(host[s], 3)}
            if s in model:
                row["gbps"] = round(model[s] / (med[s] * 1e-6) / 1e9, 1)
            if dev:
                row["device_us"] = round(dev[s], 3)
            rows_out.append(row)
        print(f"{'  host us':<26}" + "".join(f"{host[s]:>11.2f}" for s in STAGES))
        if dev:
            print(f"{'  device us':<26}" + "".join(f"{dev[s]:>11.2f}" for s in STAGES))

    if args.csv:
        keys = sorted({k for r in rows_out for k in r}, key=lambda k: list(rows_out[0]).index(k)
                      if k in rows_out[0] else 99)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows_out)
    print(f"BENCH_RESULT cases={len(args.cases)} errors={errors}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
