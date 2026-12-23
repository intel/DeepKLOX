# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark the Xe3 (CRI) MoE grouped GEMM on the case sets of moe_gemm_cases.py.

    python benchmarks/benchmark_moe_gemm.py --case-set=src0
    python benchmarks/benchmark_moe_gemm.py --case-set=src0 --dry-run
    python benchmarks/benchmark_moe_gemm.py --case-set=quick_benchmark --dtype=mxfp4
    python benchmarks/benchmark_moe_gemm.py --case-set=src5 --format=gbench

Each case is a dict of CASE_DEFAULTS keys (make_case builds it into a Case),
and mirrors the sycl-tla 01_grouped_gemm runner (MoEBenchmarkOptions /
MoEBenchmarkRunner):

* Cases: an even per-expert M from m * topk / ep_size over this rank's
  num_experts // ep_size experts, or an explicit m_per_expert list;
  force_mid / force_no_mid set the mid-expert tiling. A case that cannot
  run gives a "skipped" row and a failure an "error" row, and the run
  continues (--fail-fast to stop).
* Defaults: iterations = DEFAULT_ITERATIONS (5, the runner's ITERATIONS).
  Two-tier warm-up: once per process,
  the first shape runs untimed for --process-warmup-ms before measurement;
  then every shape gets --warmup of its own untimed launches.
  --warmup=0 --process-warmup-ms=0
    mirrors the runner exactly (it has neither), e.g. for a kernel-time
    cross-check.
* Cache model: before each launch, benchmarks.utils.flush_l2_cache sweeps twice
  the device L2. --cache=clean (default) is a load sweep: L2 is left with clean
  lines, so the kernel pays only for its own traffic. --cache=dirty is a store
  sweep: the kernel also pays the write-back of the lines it evicts.
  --cache=hot does not flush.
* Statistics: mean with the best and worst iteration dropped (when > 2), plus
  best and median; TFLOP/s and GB/s use the runner's byte model (A + D + A
  scales once, B + B scales once per expert with M > 0: the kernel never
  reads an unrouted expert's B).
* Uniform-M cases pass the uniform_m hint (the runner's single-kind greedy
  kernels); --hint=both adds a "_nohint" row, --hint=off never hints. B is
  prepacked once into the DPAS register image the kernel reads, as a model
  does at weight-load time.
* The case keys router=fused_topk|grouped_topk and
  routing_simulation_strategy=uniform_random|normal_routing (or the
  --router / --routing_simulation_strategy command-line defaults for cases
  without their own; a strategy overrides a router, as in vLLM) replace the
  uniform split with a simulated router over random gating logits,
  mirroring vLLM's benchmark routers
  (vllm/model_executor/layers/fused_moe/router/*): fused_topk is Qwen's
  softmax-then-top-k; grouped_topk is DeepSeek V2/V3's group-limited top-k
  (scoring_func, num_expert_group, topk_group, e_score_correction_bias);
  uniform_random/normal_routing are vLLM's routing-simulation strategies.
  Either way, rank 0's slice of the global experts is kept. router_seed
  fixes the draw (default derived only from the workload -- tokens, N, K,
  experts, topk, ep_size and the router knobs -- never from the dtype,
  bm_name, iterations or verify); num_fused_shared_experts=<n> appends n
  ungated shared experts (DeepSeek), each with M = tokens // ep_size.
* gate_up=True (the gate_up case sets): N is gate + up (2 * intermediate) and
  the case gives two rows, _gate_up (deepklox.moe_gemm activation="silu": silu(gate) * up
  from one kernel) and _gate_up_unfused (moe_gemm into [M, N], then torch
  silu(gate) * up, timed from its first kernel's start to its last kernel's
  end). Both write [M, N / 2] and share one byte model (D is N / 2 wide).

What is measured: every launch runs under torch.profiler
(ProfilerActivity.XPU), and the reported number is the kernel's own device
time (command_start..command_end of its MOE_KERNEL_NAMES event) -- the same
metric the sycl-tla runner reports (SYCLTimer). Fills, allocations and
transfers are excluded by construction, not by subtraction: inputs and the
prepacked B are built at setup, out is preallocated, a cache flush is drained
before each launch, and the result is never read back inside the profiled
region.
"""

import argparse
import csv
import inspect
import math
import os
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import accumulate
from pathlib import Path
from typing import List, Optional

# The SYCL kernel-name classes of every MoE GEMM launch (runner/moe_launch.hpp, and
# the mxfp4 down kernels under mxfp4_down/): the device-time pass times exactly these.
MOE_KERNEL_NAMES = (
    "GemmCuteName",
    "MoeDecodeKernelName",
    "deepklox::moe::mxfp4_down::",
)

try:
    import benchmarks.moe_gemm_cases as moe_gemm_cases
    from benchmarks.regression import reporter
except ModuleNotFoundError:
    import moe_gemm_cases
    from regression import reporter

REPO = Path(__file__).resolve().parents[1]


OUTPUT_BYTES = 2  # bf16 D


def resolve_dtype(token):
    """`<name>` or `<name>_moe` -> moe_gemm_cases.DtypeSpec, or None for unknown tokens."""
    return moe_gemm_cases.DTYPES.get(token.removesuffix("_moe"))


DEFAULT_ITERATIONS = 5


# --------------------------------------------------------------------------
# Cases: benchmarks/moe_gemm_cases.py holds every case set as dicts of these keys
# --------------------------------------------------------------------------


class CaseParser(argparse.ArgumentParser):
    """argparse that raises ValueError (shared with benchmark_gemm.py)."""

    def error(self, message):
        raise ValueError(message)


BIAS_DTYPES = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}


CASE_DEFAULTS = {
    "bm_name": "MoEGEMM",
    "m": 4096,  # tokens (names the row t<m> also when m_per_expert is given)
    "n": 2880,
    "k": 2880,
    "num_experts": 8,  # global experts; this rank keeps num_experts // ep_size
    "m_per_expert": None,  # explicit per-expert M list: replaces m / topk / router
    "topk": 1,
    "ep_size": 1,
    "iterations": None,  # None: DEFAULT_ITERATIONS
    "verify": "none",  # none | host | device
    "weight_block_size": 0,
    "scale_dtype": "fp32",  # fp32 | fp16 (int4_int8 only)
    "bias": False,  # a [num_experts, n] bias of bias_dtype
    "bias_dtype": "fp32",  # fp32 | bf16 | fp16
    "force_mid": False,
    "force_no_mid": False,
    "router": None,  # fused_topk | grouped_topk
    "routing_simulation_strategy": None,  # uniform_random | normal_routing
    "scoring_func": "softmax",  # grouped_topk: softmax | sigmoid
    "num_expert_group": 1,  # grouped_topk: vLLM's num_expert_group (1 = no grouping)
    "topk_group": 1,  # grouped_topk: vLLM's topk_group (1 = no grouping)
    "e_score_correction_bias": False,  # grouped_topk: a (zero) bias tensor is present
    "router_seed": None,  # None: derived only from the workload
    "num_fused_shared_experts": 0,  # append n ungated shared experts (DeepSeek)
    "gate_up": False,  # True: a fused and an unfused gate/up row (SiLU)
}
_CHOICES = {
    "verify": ("none", "host", "device"),
    "router": (None, "fused_topk", "grouped_topk"),
    "routing_simulation_strategy": (None, "uniform_random", "normal_routing"),
    "scoring_func": ("softmax", "sigmoid"),
    "bias_dtype": tuple(BIAS_DTYPES),
}


@dataclass
class Case:
    line: int  # 1-based position in its case set
    tag: str  # <dtype>_moe, the first part of the row name
    spec: Optional[moe_gemm_cases.DtypeSpec]
    bm_name: str
    m: int
    n: int
    k: int
    topk: int
    ep_size: int
    iterations: int
    verify: str  # none | host | device
    weight_block_size: int
    scale_dtype: str  # fp32 | fp16 (int4_int8 only)
    bias: bool  # a [num_experts, n] bias added before the bf16 rounding
    bias_dtype: str  # fp32 | bf16 | fp16
    force_mid: bool
    force_no_mid: bool
    counts: List[int] = field(default_factory=list)
    skip: str = ""  # non-empty -> not run, reported as skipped
    # Routing: "uniform" is the plain m_per_expert/uniform split; the rest mirror a vLLM router or routing-simulation
    # strategy (see route_expert_ids). num_expert_group/topk_group/
    # scoring_func/e_score_correction_bias only matter for grouped_topk.
    router: str = "uniform"
    scoring_func: str = "softmax"
    num_expert_group: int = 1
    topk_group: int = 1
    e_score_correction_bias: bool = False
    router_seed: int = 0
    num_fused_shared_experts: int = 0
    gate_up: str = ""  # "" | "fused" | "unfused" (a gate_up=True case gives both)

    # make_inputs() and the tests key off the canonical dtype name.
    @property
    def dtype(self):
        return self.spec.name if self.spec else self.tag

    @property
    def num_experts(self):
        return len(self.counts)

    @property
    def total_m(self):
        return sum(self.counts)

    @property
    def active_experts(self):
        return sum(1 for c in self.counts if c > 0)

    @property
    def dynamic_m(self):
        return any(c != self.counts[0] for c in self.counts)

    def name(self, suffix=""):
        """The Google Benchmark name the runner registers: <dtype>_moe/
        MoEBenchmarkOptions::benchmark_name() (common.hpp benchmark_main).
        A non-uniform router (or fused shared experts) extends it, so a
        routed row never collides with the plain uniform one of the same
        shape. Routed rows additionally carry a crc32 fingerprint of their
        own count vector, so two cases that only differ in a routing knob
        (router_seed, scoring_func, num_expert_group, topk_group,
        e_score_correction_bias) and land on different counts get
        different names too -- results are recorded by name, and same-name
        rows with different counts would otherwise get pooled together. A
        bias row gets a _bias suffix, for the same reason (sycl-tla's
        runner names a bias row as its no-bias twin), and a 16-bit bias
        its dtype after it (_bias_bf16, _bias_fp16)."""
        kind = "dynamic_m" if self.dynamic_m else "uniform"
        extra = "" if self.router == "uniform" else f"_{self.router}"
        if self.num_fused_shared_experts:
            extra += f"_shared{self.num_fused_shared_experts}"
        if self.router != "uniform":
            extra += f"_c{_crc32(','.join(map(str, self.counts))):08x}"
        if self.bias:
            extra += (
                "_bias" if self.bias_dtype == "fp32" else f"_bias_{self.bias_dtype}"
            )
        if self.gate_up:
            extra += "_gate_up" if self.gate_up == "fused" else "_gate_up_unfused"
        return (
            f"{self.tag}/{self.bm_name}/t{self.m}_tpg{self.total_m}"
            f"_e{self.num_experts}x{self.n}x{self.k}_{kind}{extra}{suffix}"
        )


# --------------------------------------------------------------------------
# Routers: simulate which global expert each token lands on, for cases that
# ask for something other than the plain uniform/explicit-list split above.
# Pure numpy, mirroring vLLM's benchmark routers on random gating logits
# (vllm/model_executor/layers/fused_moe/router/{fused_topk_router,
# grouped_topk_router,routing_simulator_router}.py) -- imported lazily so the
# module stays importable with no numpy, exactly like the torch import below.
# --------------------------------------------------------------------------

_ROUTE_CHUNK_TOKENS = 8192  # tokens processed per [chunk, experts] score matrix


def _crc32(text):
    """Deterministic (process- and run-independent) checksum of ``text``.
    Python's hash() is salted per process (PYTHONHASHSEED) and would not
    give the same value in every process and both builds of an A/B
    compare."""
    return zlib.crc32(text.encode())


def _default_router_seed(
    tokens,
    n,
    k,
    global_experts,
    topk,
    ep_size,
    router,
    scoring_func,
    num_expert_group,
    topk_group,
    e_score_correction_bias,
    num_fused_shared_experts,
):
    """Deterministic default router_seed derived only from the workload
    (tokens, N, K, the global expert count, topk, ep_size, the resolved
    router -- including a routing_simulation_strategy override and a
    command-line default router --, scoring_func, num_expert_group,
    topk_group, e_score_correction_bias and num_fused_shared_experts): the
    dtype, bm_name, iterations and verify cannot change it, so the same
    shape+router gives the same counts in every process and both builds of
    an A/B compare, across dtypes."""
    fields = {
        "tokens": tokens,
        "n": n,
        "k": k,
        "global_experts": global_experts,
        "num_experts_per_rank": 0,  # part of the seed text: keeps the seeds stable
        "topk": topk,
        "ep_size": ep_size,
        "router": router,
        "scoring_func": scoring_func,
        "num_expert_group": num_expert_group,
        "topk_group": topk_group,
        "e_score_correction_bias": int(bool(e_score_correction_bias)),
        "num_fused_shared_experts": num_fused_shared_experts,
    }
    canonical = ",".join(f"{name}={fields[name]}" for name in sorted(fields))
    return _crc32(canonical)


def _softmax(x):
    import numpy as np

    shifted = x - x.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def _top_k_ids(scores, k):
    """[rows, k] column indices of the k largest values per row (order not
    guaranteed) -- argpartition, O(experts) per row, not a full sort."""
    import numpy as np

    # argpartition returns a view into the full [rows, experts] index array;
    # copy the selected columns so that array (and the chunk's score matrix
    # behind it) can be freed once this chunk finishes, instead of staying
    # alive for as long as pool.map buffers the result.
    return np.argpartition(-scores, k - 1, axis=1)[:, :k].copy()


def _grouped_topk_ids(scores, k, num_expert_group, topk_group, use_top2_sum):
    """[rows, k] ids after vLLM's grouped_topk group masking (DeepSeek V2/
    V3's noaux_tc): split `scores` into num_expert_group groups, keep the
    topk_group groups with the highest group score -- the top-2 sum when a
    correction bias is present (use_top2_sum), else the group max -- mask
    every other group to -inf, then top-k over what remains."""
    import numpy as np

    rows, experts = scores.shape
    group_size = experts // num_expert_group
    grouped = scores.reshape(rows, num_expert_group, group_size)
    if use_top2_sum:
        top2 = np.sort(grouped, axis=2)[:, :, -min(2, group_size) :]
        group_scores = top2.sum(axis=2)
    else:
        group_scores = grouped.max(axis=2)
    kept_groups = _top_k_ids(group_scores, topk_group)
    mask_groups = np.zeros((rows, num_expert_group), dtype=bool)
    np.put_along_axis(mask_groups, kept_groups, True, axis=1)
    mask_experts = np.repeat(mask_groups, group_size, axis=1)
    masked = np.where(mask_experts, scores, -np.inf)
    return _top_k_ids(masked, k)


def route_expert_ids(
    router,
    tokens,
    experts,
    topk,
    num_expert_group,
    topk_group,
    scoring_func,
    e_score_correction_bias,
    seed,
):
    """[tokens, topk] global expert ids each token is routed to, computed
    _ROUTE_CHUNK_TOKENS tokens at a time (one independent, seeded-from-`seed`
    thread per chunk -- the random draw and the numpy math below release the
    GIL, so this is several times faster than one sequential draw) so the
    [chunk, experts] score matrix stays small:

    fused_topk: softmax(gating) -> top-k (Qwen). softmax is monotonic per
    row, so this is exactly the top-k of the logits.
    grouped_topk: softmax or sigmoid(gating) -> _grouped_topk_ids (DeepSeek
    V2/V3). e_score_correction_bias is always a zero tensor here (no learned
    bias), so it only selects which group-scoring branch runs, matching
    vLLM's grouped_topk.
    uniform_random / normal_routing: vLLM's routing simulator -- a uniform
    top-k (distinct ids per token) or expert ids sampled directly from a
    sigmoid'd normal draw (ids may repeat within a token).
    """
    import numpy as np

    def chunk_ids(rng, rows):
        if router == "normal_routing":
            # vLLM samples (rows, topk), not (rows, experts): one normal
            # draw per chosen slot, not a ranking over every expert.
            samples = rng.standard_normal((rows, topk), dtype=np.float32)
            normalized = 1.0 / (1.0 + np.exp(-samples))
            return np.clip((normalized * experts).astype(np.int64), 0, experts - 1)
        if router == "uniform_random":
            scores = rng.random((rows, experts), dtype=np.float32)
            return _top_k_ids(scores, topk)
        if router == "fused_topk":
            logits = rng.standard_normal((rows, experts), dtype=np.float32)
            return _top_k_ids(logits, topk)  # softmax keeps the order
        if router == "grouped_topk":
            logits = rng.standard_normal((rows, experts), dtype=np.float32)
            scores = (
                _softmax(logits)
                if scoring_func == "softmax"
                else 1.0 / (1.0 + np.exp(-logits))
            )
            return _grouped_topk_ids(
                scores, topk, num_expert_group, topk_group, e_score_correction_bias
            )
        raise ValueError(f"unknown router '{router}'")

    n_chunks = -(-tokens // _ROUTE_CHUNK_TOKENS)  # ceil division
    child_seeds = np.random.SeedSequence(seed).spawn(n_chunks)

    def process(i):
        start = i * _ROUTE_CHUNK_TOKENS
        stop = min(start + _ROUTE_CHUNK_TOKENS, tokens)
        rng = np.random.default_rng(child_seeds[i])
        return start, stop, chunk_ids(rng, stop - start)

    ids = np.empty((tokens, topk), dtype=np.int64)
    with ThreadPoolExecutor() as pool:
        for start, stop, result in pool.map(process, range(n_chunks)):
            ids[start:stop] = result
    return ids


def route_counts(
    router,
    tokens,
    topk,
    global_experts,
    ep_size,
    num_expert_group,
    topk_group,
    scoring_func,
    e_score_correction_bias,
    seed,
):
    """Per-expert M for rank 0: route `tokens` tokens x `topk` over
    `global_experts` global experts (bincount), then keep the first
    global_experts // ep_size experts -- rank 0's slice under expert
    parallelism."""
    import numpy as np

    local_experts = max(global_experts // ep_size, 1)
    ids = route_expert_ids(
        router,
        tokens,
        global_experts,
        topk,
        num_expert_group,
        topk_group,
        scoring_func,
        e_score_correction_bias,
        seed,
    )
    counts = np.bincount(ids.reshape(-1), minlength=global_experts).tolist()
    return counts[:local_experts]


def make_case(
    params, line=1, iterations=None, default_router=None, default_strategy=None
):
    """One case dict (``dtype`` plus CASE_DEFAULTS keys) -> Case.

    ``iterations`` overrides the case's own. ``default_router`` applies to a
    case with no router, no strategy and no m_per_expert; ``default_strategy``
    applies to a case with no strategy and no m_per_expert, and overrides its
    router. Raises ValueError for a case that cannot be built.
    """
    unknown = set(params) - set(CASE_DEFAULTS) - {"dtype"}
    if unknown:
        raise ValueError(f"unknown case keys: {', '.join(sorted(unknown))}")
    fields = {**CASE_DEFAULTS, **params}
    for key, choices in _CHOICES.items():
        if fields[key] not in choices:
            raise ValueError(f"{key}={fields[key]!r} is not one of {choices}")
    dtype = params["dtype"]
    case = Case(
        line=line,
        tag=f"{dtype}_moe",
        spec=moe_gemm_cases.DTYPES.get(dtype),
        bm_name=fields["bm_name"],
        m=fields["m"],
        n=fields["n"],
        k=fields["k"],
        topk=fields["topk"],
        ep_size=fields["ep_size"],
        iterations=iterations or fields["iterations"] or DEFAULT_ITERATIONS,
        verify=fields["verify"],
        weight_block_size=fields["weight_block_size"],
        scale_dtype=fields["scale_dtype"],
        bias=bool(fields["bias"]),
        bias_dtype=fields["bias_dtype"],
        gate_up="fused" if fields["gate_up"] else "",
        force_mid=bool(fields["force_mid"]),
        force_no_mid=bool(fields["force_no_mid"]),
    )
    m_per_expert = fields["m_per_expert"]
    num_experts = fields["num_experts"]

    if num_experts < 1 or case.topk < 1 or case.ep_size < 1:
        raise ValueError(
            "num_experts/topk/ep_size must each be >= 1 (got "
            f"{num_experts}/{case.topk}/{case.ep_size})"
        )
    if m_per_expert is None and case.ep_size > num_experts:
        raise ValueError(f"ep_size={case.ep_size} exceeds num_experts={num_experts}")
    if case.iterations < 1:
        raise ValueError("iterations must be positive")

    has_explicit_m = m_per_expert is not None
    strategy = fields["routing_simulation_strategy"]
    if (fields["router"] is not None or strategy is not None) and has_explicit_m:
        raise ValueError(
            "router/routing_simulation_strategy cannot be combined with m_per_expert"
        )
    # A routing-simulation strategy, when it resolves (case or CLI default),
    # overrides whatever router would have resolved to -- as in vLLM,
    # where VLLM_MOE_ROUTING_SIMULATION_STRATEGY overrides the model's
    # configured router.
    if strategy is None and not has_explicit_m:
        strategy = default_strategy
    if strategy is not None:
        router = strategy
    elif fields["router"] is not None:
        router = fields["router"]
    else:
        router = "uniform" if has_explicit_m else (default_router or "uniform")

    case.router = router
    case.scoring_func = fields["scoring_func"]
    case.num_expert_group = fields["num_expert_group"]
    case.topk_group = fields["topk_group"]
    case.e_score_correction_bias = bool(fields["e_score_correction_bias"])
    case.num_fused_shared_experts = fields["num_fused_shared_experts"]

    if router == "uniform":
        case.counts = moe_gemm_cases.build_counts(
            case.m, case.topk, case.ep_size, num_experts, m_per_expert
        )
    else:
        if (
            router in ("fused_topk", "grouped_topk", "uniform_random")
            and case.topk > num_experts
        ):
            raise ValueError(f"topk={case.topk} exceeds the expert count {num_experts}")
        if router == "grouped_topk":
            groups, topk_group = case.num_expert_group, case.topk_group
            if groups < 1:
                raise ValueError(f"num_expert_group={groups} must be at least 1")
            if topk_group < 1:
                raise ValueError(f"topk_group={topk_group} must be at least 1")
            if num_experts % groups != 0:
                raise ValueError(
                    f"num_expert_group={groups} does not divide the expert count {num_experts}"
                )
            if topk_group > groups:
                raise ValueError(
                    f"topk_group={topk_group} exceeds num_expert_group={groups}"
                )
            kept_experts = topk_group * (num_experts // groups)
            if case.topk > kept_experts:
                raise ValueError(
                    f"topk={case.topk} exceeds the {kept_experts} experts kept by "
                    f"topk_group={topk_group}"
                )
        case.router_seed = (
            fields["router_seed"]
            if fields["router_seed"] is not None
            else _default_router_seed(
                tokens=case.m,
                n=case.n,
                k=case.k,
                global_experts=num_experts,
                topk=case.topk,
                ep_size=case.ep_size,
                router=router,
                scoring_func=case.scoring_func,
                num_expert_group=case.num_expert_group,
                topk_group=case.topk_group,
                e_score_correction_bias=case.e_score_correction_bias,
                num_fused_shared_experts=case.num_fused_shared_experts,
            )
        )
        case.counts = route_counts(
            router,
            case.m,
            case.topk,
            num_experts,
            case.ep_size,
            case.num_expert_group,
            case.topk_group,
            case.scoring_func,
            case.e_score_correction_bias,
            case.router_seed,
        )
    if case.num_fused_shared_experts:
        case.counts = (
            case.counts + [case.m // case.ep_size] * case.num_fused_shared_experts
        )
    if not case.counts:
        raise ValueError("empty expert token-count list")

    case.skip = unsupported_reason(case)
    return case


def unsupported_reason(case):
    """Why this case cannot run (CUTLASS SkipWithError / kernel constraints)."""
    spec = case.spec
    if spec is None:
        return f"unknown dtype token '{case.tag}'"
    if case.weight_block_size and case.weight_block_size != spec.group_k:
        if spec.group_k == 0:
            return (
                f"weight_block_size={case.weight_block_size} is not supported for "
                f"{case.tag}: this dtype has no per-block weight scale"
            )
        return (
            f"weight_block_size={case.weight_block_size} is not supported for "
            f"{case.tag}: only {spec.group_k} is compiled in"
        )
    if min(case.counts) < 0:
        return "expert token counts must be non-negative"
    if case.total_m == 0:
        return "expert token counts sum to zero"
    if case.scale_dtype not in ("fp32", "fp16") or (
        case.scale_dtype == "fp16" and spec.name != "int4_int8"
    ):
        return (
            f"scale_dtype={case.scale_dtype} is not supported for {case.tag}: "
            "fp32, or fp16 for int4_int8_moe"
        )
    if case.bias_dtype != "fp32" and not case.bias:
        return f"bias_dtype={case.bias_dtype} needs bias=True"
    # K tails (K not whole DPAS atom groups) run.
    if case.n % 32 or case.k % 16:
        return "CRI MoE requires N divisible by 32 (whole 64-byte bf16 output rows) and K divisible by 16"
    if case.gate_up:
        if spec.name == "fp8_block":
            return "gate_up does not support fp8_block (its 128-row scale blocks)"
        if case.bias:
            return "gate_up takes no bias"
        if case.n % 64:
            return "gate_up requires N divisible by 64"
    return ""


def load_case_set(
    name, dtype=None, iterations=None, default_router=None, default_strategy=None
):
    """A moe_gemm_cases.CASE_SETS entry -> (cases, errors); errors are (line, message).

    ``dtype`` (with or without _moe) keeps only that dtype's cases and errors.
    """
    cases, errors = [], []
    for line, params in enumerate(moe_gemm_cases.CASE_SETS[name], 1):
        if dtype is not None and params["dtype"] != dtype.removesuffix("_moe"):
            continue
        try:
            case = make_case(params, line, iterations, default_router, default_strategy)
            cases.append(case)
            if case.gate_up:
                cases.append(replace(case, gate_up="unfused"))
        except ValueError as exc:
            errors.append((line, str(exc)))
    return cases, errors


# --------------------------------------------------------------------------
# Cost model (mirrors MoEBenchmarkRunner::run's byte / FLOP accounting)
# --------------------------------------------------------------------------


def _scale_k(case):
    return math.ceil(case.k / case.spec.group_k)


def _scale_bytes(case):
    return 2 if case.scale_dtype == "fp16" else case.spec.scale_bytes


def traffic_mb(case):
    """MB one launch moves: B charged only for experts with M > 0."""
    spec, t, n, k = case.spec, case.total_m, case.n, case.k
    a_scale = b_scale_per_expert = 0
    if spec.scale_kind == "tensor":
        a_scale, b_scale_per_expert = t * _scale_bytes(case), _scale_bytes(case)
    elif spec.scale_kind == "tensor_fp32":
        a_scale, b_scale_per_expert = _scale_bytes(case), _scale_bytes(case)
    elif spec.scale_kind == "block":
        scale_n = math.ceil(n / spec.group_n)
        a_scale = t * _scale_k(case) * _scale_bytes(case)
        b_scale_per_expert = scale_n * _scale_k(case) * _scale_bytes(case)
    d_n = n // 2 if case.gate_up else n
    a_and_d = (t * k * spec.input_bits / 8 + t * d_n * OUTPUT_BYTES + a_scale) * 1e-6
    # An expert's bias row is read with its B.
    bias_per_expert = n * (4 if case.bias_dtype == "fp32" else 2) if case.bias else 0
    b_per_expert = (
        n * k * spec.weight_bits / 8 + b_scale_per_expert + bias_per_expert
    ) * 1e-6
    return a_and_d + b_per_expert * case.active_experts


def flop(case):
    return 2 * case.total_m * case.n * case.k


def median(values):
    """The middle value, or the mean of the two middle values when the count
    is even."""
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2


def summarize(times_us):
    """(trimmed mean, best, median): the mean drops the best and worst sample
    when there are > 2. The median is the statistic the CRI profiling
    methodology reports, because it is what a serving loop sees and is not
    moved by a single slow iteration."""
    ordered = sorted(times_us)
    trimmed = ordered[1:-1] if len(ordered) > 2 else ordered
    return sum(trimmed) / len(trimmed), ordered[0], median(times_us)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

# s4 nibble -> value (two's complement).
_S4_VALUES = tuple(float(v) for v in range(8)) + tuple(float(v) for v in range(-8, 0))

_MXFP4_VALUES = (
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
)


def _pow2_scale(torch, shape, device):
    """Power-of-two scales that are never 1, so a dropped scale is always caught."""
    exps = torch.tensor([-2.0, -1.0, 1.0, 2.0], device=device)
    return 2.0 ** exps[torch.randint(0, 4, shape, device=device)]


def make_inputs(case, torch, pack_scales, device="cpu"):
    """(a, b, kwargs, a_ref, b_ref) for `case`; kwargs = a_scale, b_scale, m_counts.

    a: [T, K] (packed [T, K/2] uint8 for mxfp4, int8 for int4_int8); b: [E, N, K]
    (packed [E, N, K/2] for mxfp4, W4A8 and int4_int8) in the PLAIN layout -- run_case prepacks it
    for the kernel and keeps this one for the reference. Scales come packed for the Xe3 surface by `pack_scales`
    (deepklox.moe_scales).
    When case.verify is set, a_ref is the dequantized fp32 A and b_ref(e) the
    dequantized fp32 B of expert e (one expert at a time: all of B in fp32 can
    be over 10 GB); else both are None. m_counts is a CPU int32 tensor.
    """
    total, experts, n, k = sum(case.counts), len(case.counts), case.n, case.k
    verify = case.verify not in ("none", "false", "0")

    def operand(shape, kind):
        """(data, dequantize): dequantize(slice of data) is its fp32 values."""
        # kind: "e2m1" / "s4" (4-bit, two per byte), "int8", or a float dtype
        if kind in ("e2m1", "s4"):
            packed = torch.randint(
                0, 256, (*shape[:-1], k // 2), dtype=torch.uint8, device=device
            )
            values = torch.tensor(
                _MXFP4_VALUES if kind == "e2m1" else _S4_VALUES, device=device
            )

            def dequantize(x):
                return values[torch.stack((x & 15, x >> 4), dim=-1).long()].flatten(-2)

            return packed, dequantize
        if kind == "int8":  # the full int8 range
            data = torch.randint(-128, 128, shape, dtype=torch.int8, device=device)
        else:
            data = (torch.randn(shape, device=device) * 0.1).to(kind)
        return data, lambda x: x.float()

    float_kind = torch.bfloat16 if case.dtype == "bf16" else torch.float8_e4m3fn
    a_kind = {"mxfp4": "e2m1", "int4_int8": "int8"}.get(case.dtype, float_kind)
    b_kind = {"mxfp4": "e2m1", "mxfp4_mxfp8": "e2m1", "int4_int8": "s4"}.get(
        case.dtype, float_kind
    )
    a, dequantize_a = operand((total, k), a_kind)
    b, dequantize_b = operand((experts, n, k), b_kind)
    counts = torch.tensor(case.counts, dtype=torch.int32)
    a_scale = b_scale = None
    a_scale_ref, b_scale_ref = 1.0, lambda e: 1.0
    # Callers may pass any object with dtype/counts/n/k/verify, so resolve
    # the spec from the dtype name.
    spec = getattr(case, "spec", None) or resolve_dtype(case.dtype)
    if spec.scale_kind == "tensor_fp32":
        # Raw, not packed, and not powers of two (the kernel takes them as given).
        a_scale = torch.empty(1, device=device).uniform_(0.6, 1.9)
        b_scale = torch.empty(experts, device=device).uniform_(0.6, 1.9)
        a_scale_ref = a_scale
        b_scale_ref = lambda e: b_scale[e]  # noqa: E731
    elif case.dtype != "bf16":
        tensor_scale = spec.scale_kind == "tensor"
        if tensor_scale:
            a_shape, b_shape = (total,), (experts,)
        else:
            kg, ng = math.ceil(k / spec.group_k), math.ceil(n / spec.group_n)
            a_shape, b_shape = (total, kg), (experts, ng, kg)
        a_scale_f = _pow2_scale(torch, a_shape, device)
        b_scale_f = _pow2_scale(torch, b_shape, device)
        if verify and tensor_scale:
            a_scale_ref = a_scale_f[:, None]
            b_scale_ref = lambda e: b_scale_f[e]  # noqa: E731
        elif verify:
            # group_k past K (int4_int8's one K group) is one group of K.
            group_k = min(spec.group_k, k)
            a_scale_ref = a_scale_f.repeat_interleave(group_k, dim=-1)[:, :k]

            def b_scale_ref(e):
                return (
                    b_scale_f[e]
                    .repeat_interleave(spec.group_n, dim=0)[:n]
                    .repeat_interleave(group_k, dim=1)[:, :k]
                )

        store = (
            torch.float16
            if case.scale_dtype == "fp16"
            else torch.float32
            if spec.scale_bytes == 4
            else torch.float8_e8m0fnu
        )
        extra = {} if tensor_scale else dict(group_k=spec.group_k, group_n=spec.group_n)
        if getattr(case, "gate_up", "") == "fused":
            extra["gate_up"] = True  # gate and up scale rows interleaved, as the weight
        a_scale, b_scale = pack_scales(
            a_scale_f.to(store),
            b_scale_f.to(store),
            counts,
            n,
            k,
            experts,
            is_tensor=tensor_scale,
            **extra,
        )

    kwargs = {"a_scale": a_scale, "b_scale": b_scale, "m_counts": counts}
    if not verify:
        return a, b, kwargs, None, None
    a_ref = dequantize_a(a) * a_scale_ref
    return a, b, kwargs, a_ref, lambda e: dequantize_b(b[e]) * b_scale_ref(e)


def reference_output(case, a_ref, b_ref, torch, bias=None):
    """The bf16 expected output; bias ([E, N], or None) is added to the
    unrounded product of each expert's rows before the one rounding to bf16,
    as the kernel adds it to the fp32 accumulator."""
    device = "xpu" if case.verify == "device" else "cpu"
    precision = torch.float32
    # int4_int8 has one K group: every product in a dot product carries the same
    # power-of-two scale, so the fp32 sum is exact while the integer sum
    # (|a| <= 128, |b| <= 8) stays below 2^24. Past that, sum in float64 on the host.
    if case.dtype == "int4_int8" and 128 * 8 * case.k >= 2**24:
        device, precision = "cpu", torch.float64
    offsets = accumulate([0] + case.counts)
    acc = torch.cat(
        [
            a_ref[off : off + cnt].to(device, precision)
            @ b_ref(e).to(device, precision).T
            for e, (off, cnt) in enumerate(zip(offsets, case.counts))
        ]
    )
    if bias is not None:
        counts = torch.tensor(case.counts, device=device)
        acc = acc + torch.repeat_interleave(bias.to(device, acc.dtype), counts, dim=0)
    if case.gate_up:
        half = case.n // 2
        acc = torch.nn.functional.silu(acc[:, :half]) * acc[:, half:]
    return acc.to(torch.bfloat16)


def make_bias(case, torch, a_ref=None, b_ref=None):
    """A [num_experts, n] bias of case.bias_dtype. With the reference operands
    it has the product's own spread (std(a) * std(b) * sqrt(k)), so a kernel
    that drops the bias fails the compare; without them (unverified timing) it
    is standard normal, generated on the device.
    """
    dtype = getattr(torch, BIAS_DTYPES[case.bias_dtype])
    if a_ref is None:
        return torch.randn(case.num_experts, case.n, device="xpu").to(dtype)
    # b_ref is per expert; every expert's B is drawn alike, so expert 0's spread stands for all.
    scale = float(a_ref.float().std() * b_ref(0).float().std()) * math.sqrt(case.k)
    limit = torch.finfo(dtype).max  # fp16: no inf from a large int4_int8 spread
    bias = torch.randn(case.num_experts, case.n) * max(scale, 1.0)
    return bias.clamp(-limit, limit).to(dtype)


# --------------------------------------------------------------------------
# Runner: one instance per (case, hint)
# --------------------------------------------------------------------------


class MoeGemmRunner:
    """deepklox.moe_gemm, timed by torch.profiler's own kernel device time."""

    def __init__(
        self, torch, deepklox, case, a, b, scales, out, hint=None, num_tokens=None
    ):
        # The probing API is not exported from deepklox: import it here, so a
        # caller that hands in deepklox (the sanity test) needs no import of its own.
        import deepklox.moe_probe as moe_probe

        self.torch, self.deepklox, self.case = torch, deepklox, case
        self.moe_probe = moe_probe
        self.a, self.b, self.scales, self.out = a, b, scales, out
        self.hint = hint
        self.num_tokens = num_tokens  # moe_gemm's bound on every expert's rows

    def call(self):
        """The bound deepklox.moe_gemm call, dispatch only."""
        if self.out is None:
            raise ValueError(
                "the profiled region needs a preallocated out: out=None makes "
                "the wrapper allocate inside the call, which would be charged "
                "as kernel launch overhead"
            )
        # force_no_mid wins over force_mid if both are set (MidTiling is one
        # three-way choice, not two independent flags).
        if self.case.force_no_mid:
            mid_tiling = self.moe_probe.MidTiling.FORCE_OFF
        elif self.case.force_mid:
            mid_tiling = self.moe_probe.MidTiling.FORCE_ON
        else:
            mid_tiling = self.moe_probe.MidTiling.AUTO
        gate_up_out = self.scales["gate_up_out"]
        gemm = partial(
            self.moe_probe._moe_gemm_probe,
            self.a,
            self.b,
            a_scale=self.scales["a"],
            b_scale=self.scales["b"],
            out=self.out if gate_up_out is None else gate_up_out,
            m_counts=self.scales["counts_dev"],
            uniform_m=self.hint,
            **({"num_tokens": self.num_tokens} if self.num_tokens is not None else {}),
            **(
                {"bias": self.scales["bias"]} if self.scales["bias"] is not None else {}
            ),
            **({"activation": 1} if self.case.gate_up == "fused" else {}),
            mid_tiling=mid_tiling,
        )
        if gate_up_out is None:
            return gemm
        half = self.case.n // 2
        gate, up = gate_up_out[:, :half], gate_up_out[:, half:]
        silu, mul, out = self.torch.nn.functional.silu, self.torch.mul, self.out

        def unfused():
            gemm()
            mul(silu(gate), up, out=out)

        return unfused

    def launch(self):
        self.call()()

    def kernel_name(self):
        mode = f"uniform_m={self.hint}" if self.hint is not None else "dynamic M"
        if self.case.gate_up == "fused":
            return f"deepklox moe_gemm gate/up ({mode})"
        if self.case.gate_up == "unfused":
            return f"deepklox moe_gemm ({mode}) + torch silu(gate) * up"
        return f"deepklox moe_gemm ({mode})"

    def measure(self, iterations, warmup, flush):
        """Timing(dev_us) for `iterations` launches: the kernel's own device
        time (command_start..command_end of its MOE_KERNEL_NAMES event), read from
        torch.profiler. The only timing this harness reports. An unfused gate/up
        launch is three kernels: its time is their span, first start to last end.
        Fused gate/up rows are timed the same way, so the two rows compare.
        """
        if self.case.gate_up:
            return self._measure_span(iterations, warmup, flush)
        torch = self.torch
        call = self.call()  # bound before the profiled region: harness work
        for _ in range(warmup):
            flush()
            call()
        torch.xpu.synchronize()

        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.XPU]) as prof:
            for _ in range(iterations):
                # Drain the flush before timing: otherwise the in-order queue's
                # completion wait would include the sweep. No-op for hot.
                flush()
                torch.xpu.synchronize()
                call()
        kernels = [
            e
            for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.XPU
            and any(name in e.name for name in MOE_KERNEL_NAMES)
        ]
        if not kernels or len(kernels) % iterations:
            raise RuntimeError(
                f"profiler saw {len(kernels)} MoE GEMM kernel events for "
                f"{iterations} launches; kernel names: "
                + ", ".join(sorted({e.name[:60] for e in prof.events()})[:8])
            )
        # A launch of several MoE GEMM kernels is
        # timed from its first kernel's start to its last kernel's end.
        kernels.sort(key=lambda e: e.time_range.start)
        per = len(kernels) // iterations
        dev_us = [
            kernels[i + per - 1].time_range.end - kernels[i].time_range.start
            for i in range(0, len(kernels), per)
        ]
        return Timing(dev_us)

    def _measure_span(self, iterations, warmup, flush):
        """measure() for a launch of several kernels: each launch inside its own
        record_function range, its kernels' span from benchmarks.utils."""
        try:
            from benchmarks.utils import _ITER_PREFIX, _kernel_spans_from_profile
        except ModuleNotFoundError:
            from utils import _ITER_PREFIX, _kernel_spans_from_profile
        torch = self.torch
        call = self.call()  # bound before the profiled region: harness work
        for _ in range(warmup):
            flush()
            call()
        torch.xpu.synchronize()

        from torch.profiler import ProfilerActivity, profile, record_function

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
            for i in range(iterations):
                flush()
                torch.xpu.synchronize()
                with record_function(f"{_ITER_PREFIX}{i}"):
                    call()
                torch.xpu.synchronize()
        return Timing(
            [ms * 1e3 for ms in _kernel_spans_from_profile(prof, iterations, None)]
        )


@dataclass
class Timing:
    dev_us: List[float]  # the kernel's own device time per launch (torch.profiler)


# --------------------------------------------------------------------------
# Running one case
# --------------------------------------------------------------------------


@dataclass
class Result:
    suffix: str = ""
    avg_us: float = 0.0
    best_us: float = 0.0
    tflops: float = 0.0
    gbps: float = 0.0
    verify: str = ""
    kernel: str = ""
    times_us: List[float] = field(default_factory=list)  # kernel device time per launch
    median_us: float = 0.0  # the reported KPI: median kernel device time


def prepare_case(case, torch, pack_scales, prepack_weights, verify):
    """(a, b, scales, out, reference) on the device for one case.

    b is the prepacked B; reference is the bf16 expected output, or None when
    verify is False.
    """
    case_for_inputs = case if verify else Case(**{**case.__dict__, "verify": "none"})
    # Inputs are made where the reference runs: the host only for verify=host.
    a, b, kwargs, a_ref, b_ref = make_inputs(
        case_for_inputs,
        torch,
        pack_scales,
        device="cpu" if case_for_inputs.verify == "host" else "xpu",
    )
    bias = None
    if case.bias:
        bias = (
            make_bias(case, torch, a_ref, b_ref) if verify else make_bias(case, torch)
        )
    reference = reference_output(case, a_ref, b_ref, torch, bias) if verify else None
    del a_ref, b_ref

    a = a.to("xpu")
    # The kernel reads B prepacked: pack once on the device, outside the
    # timed interval, as a model does at weight-load time. The plain copy
    # already fed the reference above. The activation dtype selects the W4A8
    # image for e2m1 weights under e4m3 activations, the INT4 x INT8 one for
    # s4 weights under int8 activations.
    pack_kwargs = {"gate_up": True} if case.gate_up == "fused" else {}
    b = prepack_weights(b.to("xpu"), activation_dtype=a.dtype, **pack_kwargs)
    a_scale = kwargs["a_scale"].to("xpu") if kwargs["a_scale"] is not None else None
    b_scale = kwargs["b_scale"].to("xpu") if kwargs["b_scale"] is not None else None
    scales = {
        "a": a_scale,
        "b": b_scale,
        "counts_dev": kwargs["m_counts"].to("xpu"),
        "bias": bias.to("xpu") if bias is not None else None,
        # The unfused gate/up row's [M, N] GEMM output, before torch's silu(gate) * up.
        "gate_up_out": (
            torch.empty(case.total_m, case.n, device="xpu", dtype=torch.bfloat16)
            if case.gate_up == "unfused"
            else None
        ),
    }
    out_n = case.n // 2 if case.gate_up else case.n
    out = torch.empty(case.total_m, out_n, device="xpu", dtype=torch.bfloat16)
    return a, b, scales, out, reference


def check_against_reference(runner, out, reference, torch):
    """One launch, compared with the reference."""
    out.fill_(float("nan"))  # a launch that writes nothing cannot pass
    runner.launch()
    torch.xpu.synchronize()
    torch.testing.assert_close(out.cpu(), reference.cpu(), atol=0.08, rtol=0.03)


def record(case, suffix, result=None, status="OK", note=None):
    """Hand one finished row to the regression harness (no-op outside it).

    The value is the median kernel device time (torch.profiler), so the
    metric is device.
    """
    if result is None:
        reporter.record(
            case.name(suffix), None, metric="device", status=status, note=note
        )
        return
    reporter.record(
        case.name(suffix),
        result.median_us,
        metric="device",
        status=status,
        tflops=result.tflops,
        bw_gbs=result.gbps,
    )


def _hints(case, args):
    """[(row suffix, uniform_m hint)] for one case."""
    if case.dynamic_m or args.hint == "off":
        return [("", None)]
    hinted = [("", case.counts[0])]
    return hinted + [("_nohint", None)] if args.hint == "both" else hinted


def l2_flush(cache):
    """The flush to run before each launch for --cache (a no-op for hot)."""
    if cache == "hot":
        return lambda: None
    try:
        from benchmarks.utils import flush_l2_cache
    except ModuleNotFoundError:
        from utils import flush_l2_cache
    return partial(flush_l2_cache, cache)


def run_case(case, args, torch, deepklox, pack_scales, prepack_weights):
    """Run one case -> [Result] (one per hint variant)."""
    # Once per process (the shared helper keeps the flag), on the first case
    # that launches, to let the device settle from idle. It times one round
    # trip and queues only about --process-warmup-ms of device work.
    try:
        from benchmarks.utils import settle_device
    except ModuleNotFoundError:
        from utils import settle_device
    # Hand the previous case's cached blocks back to the device before this
    # case allocates: the caching allocator otherwise keeps every earlier
    # case's buffers reserved, and a long config reached 112 of 122 GB
    # reserved with nothing allocated, after which the next big case hung the
    # GPU instead of failing to allocate. Outside the timed region.
    torch.xpu.synchronize()
    torch.xpu.empty_cache()
    torch.manual_seed(args.seed)
    verify = case.verify != "none" and not args.no_verify
    a, b, scales, out, reference = prepare_case(
        case, torch, pack_scales, prepack_weights, verify
    )

    flush = l2_flush(args.cache)
    results = []
    for suffix, hint in _hints(case, args):
        runner = MoeGemmRunner(torch, deepklox, case, a, b, scales, out, hint)
        settle_device(runner.launch, warmup_ms=args.process_warmup_ms)
        result = Result(suffix=suffix, verify="disabled")
        if reference is not None:
            try:
                check_against_reference(runner, out, reference, torch)
            except AssertionError:
                record(case, suffix, None, status="CHECK_FAIL")
                raise
            result.verify = "passed"
        timing = runner.measure(case.iterations, args.warmup, flush)
        times = timing.dev_us
        if not times or min(times) <= 0:
            raise RuntimeError("non-positive kernel device time")
        result.times_us = times
        result.avg_us, result.best_us, result.median_us = summarize(times)
        avg_ms = result.avg_us * 1e-3
        result.tflops = flop(case) / (result.avg_us * 1e6)
        result.gbps = traffic_mb(case) / avg_ms
        result.kernel = runner.kernel_name()
        record(case, suffix, result)
        results.append(result)
    return results


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------

COLUMNS = (
    "line",
    "benchmark",
    "dtype",
    "experts",
    "active_experts",
    "total_m",
    "n",
    "k",
    "m_per_expert",
    "iterations",
    "avg_us",
    "best_us",
    "median_us",
    "tflops",
    "gbps",
    "verify",
    "kernel",
    "status",
)


class CsvWriter:
    def __init__(self):
        self.w = csv.writer(sys.stdout)
        self.w.writerow(COLUMNS)

    def error(self, line, msg):
        self.w.writerow((line,) + ("",) * (len(COLUMNS) - 2) + (f"error: {msg}",))

    def row(self, case, result=None, status="ok"):
        r = result or Result()
        num = lambda v, fmt: format(v, fmt) if result else ""  # noqa: E731
        self.w.writerow(
            (
                case.line,
                case.name(r.suffix),
                case.tag,
                case.num_experts,
                case.active_experts,
                case.total_m,
                case.n,
                case.k,
                ",".join(map(str, case.counts)),
                case.iterations,
                num(r.avg_us, ".3f"),
                num(r.best_us, ".3f"),
                num(r.median_us, ".3f"),
                num(r.tflops, ".3f"),
                num(r.gbps, ".1f"),
                r.verify if result else case.verify,
                r.kernel,
                status,
            )
        )
        sys.stdout.flush()


def _human(v):
    """Google Benchmark's counter formatting: 6 significant digits, k/M suffix."""
    for div, unit in ((1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            return f"{v / div:.6g}{unit}"
    return f"{v:.6g}"


class GbenchWriter:
    """Rows shaped like the runner's Google Benchmark console log."""

    def __init__(self, tag=""):
        self.tag = tag  # run-wide settings, echoed on every row
        rule = "-" * 143
        print(rule)
        print(
            f"{'Benchmark':<92} {'Time':>11} {'CPU':>15} {'Iterations':>12} UserCounters..."
        )
        print(rule)

    def error(self, line, msg):
        print(f"ERROR line {line}: {msg}", flush=True)

    def row(self, case, result=None, status="ok"):
        name = f"{case.name(result.suffix if result else '')}/iterations:{case.iterations}/manual_time"
        if result is None:
            print(f"{name:<92} {status}", flush=True)
            return
        times_ms = [t * 1e-3 for t in result.times_us]
        gflop = flop(case) / 1e9
        mb = traffic_mb(case)
        avg_ms, best_ms = result.avg_us * 1e-3, result.best_us * 1e-3
        c = {f"M_{i}": m for i, m in enumerate(case.counts[:32])}  # runner caps at 32
        c.update(
            active_experts=case.active_experts,
            avg_bandwidth_gbs=mb / avg_ms,
            avg_runtime_ms=avg_ms,
            median_runtime_ms=result.median_us * 1e-3,
            avg_tflops=gflop / avg_ms,
            best_bandwidth_gbs=mb / best_ms,
            best_runtime_ms=best_ms,
            best_tflop=gflop / best_ms,
            ep_size=case.ep_size,
            groups=case.num_experts,
            k=case.k,
            m=case.m,
            n=case.n,
            num_experts=case.num_experts,
            topk=case.topk,
            tokens_per_gpu=case.total_m,
            total_m=case.total_m,
            total_runtime_ms=avg_ms * case.iterations,
            worst_runtime_ms=max(times_ms),
        )
        user = " ".join(f"{key}={_human(v)}" for key, v in sorted(c.items()))
        mean_ms = sum(times_ms) / len(times_ms)  # Google Benchmark's manual time
        print(
            f"{name:<92} {mean_ms:>8.3g} ms {'':>15} {case.iterations:>12} {user}"
            f"  [{result.kernel}; verify={result.verify}; {self.tag}]",
            flush=True,
        )


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _setup_runtime(parser):
    if __package__ in (None, ""):  # by hand; under -m the build under test wins
        sys.path.insert(0, os.fspath(REPO))
    import torch
    import deepklox
    from deepklox.moe_scales import pack_moe_scales_xe3

    if not hasattr(deepklox._C, "moe_gemm"):
        parser.error(
            "CRI moe_gemm is not built; build with "
            "DEEPKLOX_ENABLED_KERNELS including moe_gemm"
        )
    if not torch.xpu.is_available():
        parser.error("no XPU device available")
    from deepklox.moe_weights import prepack_moe_weights_xe3

    return torch, deepklox, pack_moe_scales_xe3, prepack_moe_weights_xe3


def skip_unbuilt_ops(cases, deepklox):
    """Mark fused gate/up cases UNSUPPORTED when the installed deepklox's
    moe_gemm has no activation argument or its prepack_moe_weights_xe3 no
    gate_up argument (an older build the regression harness compares against)."""
    moe_gemm = getattr(deepklox, "moe_gemm", None)
    prepack = getattr(deepklox, "prepack_moe_weights_xe3", None)
    if (
        moe_gemm is not None
        and prepack is not None
        and "activation" in inspect.signature(moe_gemm).parameters
        and "gate_up" in inspect.signature(prepack).parameters
    ):
        return
    for case in cases:
        if case.gate_up == "fused" and not case.skip:
            case.skip = (
                "this deepklox build's moe_gemm has no activation argument "
                "or its prepack_moe_weights_xe3 no gate_up argument"
            )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--case-set",
        choices=tuple(moe_gemm_cases.CASE_SETS),
        default="src0",
        help="a case set of benchmarks/moe_gemm_cases.py (default src0)",
    )
    parser.add_argument(
        "--dtype", help="only run cases of this dtype (with or without _moe)"
    )
    parser.add_argument(
        "--iterations",
        "--iters",
        type=int,
        dest="iterations",
        help="override every case's iteration count (default: the case's "
        "own, else the runner's ITERATIONS)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=5,
        help="untimed launches before each shape's own measured region opens "
        "(default 5). See --process-warmup-ms for the separate "
        "once-per-process warm-up. 0 disables per-shape warm-up",
    )
    parser.add_argument(
        "--process-warmup-ms",
        type=float,
        default=200.0,
        help="once per process, before the first shape's own warm-up: call "
        "that shape, untimed, for about this many ms of device work "
        "(default 200). 0 disables it",
    )
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument(
        "--cache",
        choices=("clean", "dirty", "hot"),
        default="clean",
        help="L2 before each launch: clean: a load sweep of 2x L2 (default); "
        "dirty: a store sweep of 2x L2; hot: no sweep",
    )
    parser.add_argument(
        "--hot-cache", action="store_true", help="alias for --cache=hot"
    )
    parser.add_argument(
        "--hint",
        choices=("auto", "both", "off"),
        default="auto",
        help="uniform-M cases: auto passes uniform_m; both "
        "adds a _nohint (dynamic-M) row; off never passes it",
    )
    parser.add_argument("--no-hint", action="store_true", help="alias for --hint=off")
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="skip the reference check a case asks for (verify=host|device)",
    )
    parser.add_argument("--format", choices=("csv", "gbench"), default="csv")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build and validate the cases without importing torch",
    )
    parser.add_argument(
        "--fail-fast", action="store_true", help="stop at the first case or run error"
    )
    parser.add_argument(
        "--router",
        choices=("uniform", "fused_topk", "grouped_topk"),
        default="uniform",
        help="default router for every case that gives neither its own "
        "router/routing_simulation_strategy nor an explicit m_per_expert; "
        "a case's own router wins over this",
    )
    parser.add_argument(
        "--routing_simulation_strategy",
        choices=("uniform_random", "normal_routing"),
        default=None,
        help="default routing-simulation strategy for every case that gives "
        "neither its own routing_simulation_strategy nor an explicit "
        "m_per_expert; overrides --router, as in vLLM. A case's own "
        "routing_simulation_strategy wins over this",
    )
    args = parser.parse_args()
    if args.hot_cache:
        args.cache = "hot"
    if args.no_hint:
        args.hint = "off"
    if args.warmup < 0 or (args.iterations is not None and args.iterations < 1):
        parser.error("warmup must be non-negative and iterations must be positive")

    case_set = args.case_set
    cases, parse_errors = load_case_set(
        case_set,
        args.dtype,
        args.iterations,
        args.router,
        args.routing_simulation_strategy,
    )
    if not cases and not parse_errors:
        raise SystemExit(f"{case_set}: no case with dtype {args.dtype}")
    if args.fail_fast and parse_errors:
        line, msg = parse_errors[0]
        raise SystemExit(f"{case_set}:{line}: {msg}")
    runtime = None
    if not args.dry_run and any(not c.skip for c in cases):
        runtime = _setup_runtime(parser)
        skip_unbuilt_ops(cases, runtime[1])

    tag = f"cache={args.cache}"
    out = GbenchWriter(tag) if args.format == "gbench" else CsvWriter()
    for line, msg in parse_errors:
        out.error(line, msg)

    failures = len(parse_errors)
    for case in cases:
        if case.skip:
            record(case, "", status="UNSUPPORTED", note=case.skip)
            out.row(case, status=f"skipped: {case.skip}")
        elif runtime is None:
            out.row(case, status="dry-run")
        else:
            try:
                for result in run_case(case, args, *runtime):
                    out.row(case, result)
            except Exception as exc:  # report the line, keep going
                failures += 1
                if type(exc).__name__ == "OutOfMemoryError":
                    record(case, "", status="OOM")
                msg = " ".join(str(exc).split())[:300]
                out.row(case, status=f"error: {type(exc).__name__}: {msg}")
                if args.fail_fast:
                    raise SystemExit(f"{case_set}:{case.line}: {exc}") from exc

    if failures:
        print(f"{case_set}: {failures} case(s) failed", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
