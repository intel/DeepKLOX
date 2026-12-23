# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MoE grouped-GEMM rows of served models, named by shape only.

The model table, TP/EP splits, workload tiers and the two p50 routing
profiles follow vLLM-xpu-kernels' benchmark/benchmark_moe.py, so a row here
is the same GEMM that benchmark times. One row is one moe_gemm call: a
projection (w13 gate/up or w2 down) of one layer under one split, a recipe and
a workload, with per-expert row counts from the regime's profile.

tests/test_moe_model_shapes.py and benchmarks/benchmark_moe_shapes.py both
read their rows from rows().
"""

import random
import zlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Family:
    hidden: int
    inter: int  # moe_intermediate_size
    experts: int
    topk: int
    recipes: tuple
    splits: tuple  # (tp, ep)

    @property
    def name(self):
        return f"h{self.hidden}i{self.inter}e{self.experts}t{self.topk}"


FAMILIES = (
    Family(
        4096,
        2048,
        256,
        6,
        ("mxfp4", "mxfp8", "bf16"),
        ((1, 1), (2, 1), (4, 1), (8, 1), (4, 4)),
    ),
    Family(5120, 2304, 384, 6, ("mxfp4",), ((4, 1), (8, 1))),
    Family(
        6144,
        2048,
        256,
        8,
        ("fp8block", "mxfp4", "mxfp8", "bf16"),
        ((1, 1), (4, 1), (8, 1), (4, 4)),
    ),
    Family(
        4096,
        2048,
        288,
        8,
        ("fp8block", "mxfp4", "mxfp8", "bf16"),
        ((1, 1), (4, 1), (8, 1)),
    ),
    Family(5120, 1536, 160, 8, ("fp8", "bf16"), ((1, 1), (2, 1), (4, 1), (8, 1))),
    Family(4096, 1408, 128, 8, ("fp8", "bf16"), ((1, 1), (2, 1), (4, 1), (8, 1))),
    Family(
        2048,
        768,
        128,
        8,
        ("mxfp8", "fp8block", "fp8", "mxfp4", "bf16"),
        ((1, 1), (2, 1), (4, 1)),
    ),
    Family(
        2048, 512, 512, 10, ("mxfp8", "fp8", "bf16"), ((1, 1), (2, 1), (4, 1), (1, 8))
    ),
    Family(
        2304, 1024, 256, 8, ("mxfp8", "fp8", "bf16"), ((1, 1), (2, 1), (4, 1), (8, 1))
    ),
    Family(
        7168,
        2048,
        256,
        8,
        ("fp8block", "mxfp8", "bf16"),
        ((1, 1), (2, 1), (4, 1), (8, 1), (16, 1), (4, 4), (8, 8)),
    ),
    Family(
        2560, 640, 512, 10, ("mxfp8", "fp8", "mxfp4", "bf16"), ((1, 1), (2, 1), (4, 1))
    ),
    Family(2560, 768, 512, 10, ("mxfp4", "mxfp8", "fp8", "bf16"), ((2, 1), (4, 1))),
    Family(4096, 3072, 64, 8, ("mxfp4", "bf16"), ((1, 1),)),
    Family(
        8192,
        2560,
        16,
        1,
        ("bf16", "fp8", "fp8block", "mxfp8", "mxfp4", "mxfp4_fp8"),
        ((1, 1), (2, 1), (4, 1), (8, 1)),
    ),
)

# Recipe -> the deepklox dtype of benchmarks/moe_gemm_cases.py DTYPES. fp8 is a
# per-tensor scale (powers of two, as deepklox takes them).
RECIPE_DTYPES = {
    "bf16": "bf16",
    "fp8": "fp8_tensor",
    "fp8block": "fp8_block",
    "mxfp8": "mxfp8_e4m3",
    "mxfp4": "mxfp4",
    "mxfp4_fp8": "mxfp4_mxfp8",
}


@dataclass(frozen=True)
class Workload:
    label: str
    tokens: int  # input tokens; the GEMM's rows are tokens * topk / ep
    regime: str  # decode | prefill | mixed


def _decode(bs, next_n=1):
    return Workload(
        f"decode-bs{bs}" + ("" if next_n == 1 else f"n{next_n}"), bs * next_n, "decode"
    )


TIERS = {
    "smoke": (_decode(1), _decode(32), Workload("prefill-4096", 4096, "prefill")),
    "decode": tuple(_decode(bs) for bs in (1, 2, 4, 8, 16, 32, 64, 128, 256)),
    "mtp": tuple(_decode(bs, n) for n in (2, 3) for bs in (1, 8, 32, 64)),
    "prefill": tuple(
        Workload(f"prefill-{c}", c, "prefill")
        for c in (512, 1024, 2048, 4096, 8192, 16384)
    ),
    "mixed": tuple(
        Workload(f"mixed-{c}+bs{bs}", c + bs, "mixed")
        for c in (2048, 8192)
        for bs in (8, 32, 128)
    ),
}
TIERS["all"] = TIERS["decode"] + TIERS["mtp"] + TIERS["prefill"] + TIERS["mixed"]

# Load-ranked per-expert rows of one captured 128-expert layer (zeros dropped):
# a decode forward (tiny_mid) and a 4K-token prefill (large_mid).
PROFILES = {
    "tiny_mid": (
        25,
        22,
        20,
        18,
        17,
        16,
        16,
        14,
        10,
        9,
        7,
        7,
        4,
        4,
        3,
        3,
        2,
        2,
        2,
        2,
        2,
        2,
    )
    + (1,) * 17,
    "large_mid": (
        4077,
        4022,
        3894,
        2778,
        2680,
        1821,
        1238,
        878,
        850,
        618,
        603,
        580,
        397,
        386,
        378,
        371,
        366,
        338,
        336,
        315,
        301,
        300,
        288,
        261,
        261,
        254,
        243,
        236,
        235,
        228,
        228,
        202,
        162,
        155,
        146,
        136,
        133,
        116,
        110,
        106,
        102,
        101,
        96,
        93,
        90,
        79,
        78,
        74,
        72,
        69,
        62,
        55,
        53,
        51,
        48,
        44,
        41,
        40,
        39,
        37,
        37,
        34,
        31,
        28,
        27,
        21,
        21,
        20,
        17,
        16,
        14,
        14,
        13,
        11,
        11,
        8,
        8,
        7,
        7,
        7,
        6,
        5,
        5,
        5,
        5,
        5,
        4,
        4,
        4,
        3,
        3,
        3,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        1,
        1,
    ),
}
PROFILE_EXPERTS = 128
REGIME_PROFILE = {"decode": "tiny_mid", "prefill": "large_mid", "mixed": "large_mid"}


def profile_counts(profile, rows, experts, seed, cap):
    """`rows` spread over `experts` with the profile's load curve, at most `cap`
    per expert (the token count: a token routes to an expert once), shuffled by `seed`."""
    src = list(PROFILES[profile]) + [0] * (PROFILE_EXPERTS - len(PROFILES[profile]))
    step = PROFILE_EXPERTS / experts
    shares = []
    for r in range(experts):
        i0 = int(r * step)
        i1 = min(int((r + 1) * step - 1e-9) + 1, PROFILE_EXPERTS)
        window = src[i0:i1] or [src[min(i0, PROFILE_EXPERTS - 1)]]
        shares.append(sum(window) / len(window))
    raw = [s / sum(shares) * rows for s in shares]
    counts = [int(v) for v in raw]
    order = sorted(range(experts), key=lambda i: raw[i] - counts[i], reverse=True)
    for i in range(rows - sum(counts)):
        counts[order[i % experts]] += 1
    over = sum(max(c - cap, 0) for c in counts)
    counts = [min(c, cap) for c in counts]
    for i in sorted(range(experts), key=lambda i: shares[i], reverse=True):
        take = min(cap - counts[i], over)
        counts[i] += take
        over -= take
    random.Random(seed).shuffle(counts)
    return counts


@dataclass(frozen=True)
class Row:
    family: str
    tp: int
    ep: int
    proj: str  # w13 | w2
    recipe: str
    n: int
    k: int
    experts: int
    topk: int
    workload: Workload

    @property
    def dtype(self):
        return RECIPE_DTYPES[self.recipe]

    @property
    def rows(self):
        return self.workload.tokens * self.topk // self.ep

    @property
    def profile(self):
        return REGIME_PROFILE[self.workload.regime]

    @property
    def key(self):
        return (
            f"{self.family}|tp{self.tp}ep{self.ep}|{self.proj}|{self.recipe}|"
            f"real:{self.profile}|{self.workload.label}"
        )

    @property
    def name(self):
        """The shape: dtype, projection, N, K, experts, workload."""
        return f"{self.recipe}_{self.proj}_N{self.n}_K{self.k}_E{self.experts}_{self.workload.label}"

    def counts(self, rows=None):
        """Per-expert rows; `rows` re-targets the same profile to fewer rows."""
        return profile_counts(
            self.profile,
            rows or self.rows,
            self.experts,
            zlib.crc32(self.key.encode()),
            self.workload.tokens,
        )


def rows(recipes=None, tier="all", projs=None, regimes=None):
    """Every row of the filters, in table order, one per key. `None` keeps all."""
    out, seen = [], set()
    for fam in FAMILIES:
        for tp, ep in fam.splits:
            inter, experts = fam.inter // tp, fam.experts // ep
            for proj, n, k in (
                ("w13", 2 * inter, fam.hidden),
                ("w2", fam.hidden, inter),
            ):
                if projs and proj not in projs:
                    continue
                for recipe in fam.recipes:
                    if recipes and recipe not in recipes:
                        continue
                    for work in TIERS[tier]:
                        if regimes and work.regime not in regimes:
                            continue
                        row = Row(
                            fam.name,
                            tp,
                            ep,
                            proj,
                            recipe,
                            n,
                            k,
                            experts,
                            fam.topk,
                            work,
                        )
                        if row.rows and row.key not in seen:
                            seen.add(row.key)
                            out.append(row)
    return out


# The rows the tests run: one per distinct host kernel decision (flavor, kernel, decode
# plan, schedule) of each dtype over every row above, on SKU4 and SKU1 in both memory configurations,
# each the smallest row that takes it. CI_KEYS: the fewest of them that still launch
# every compiled kernel those decisions reach.
TEST_KEYS = (
    "h4096i2048e256t6|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs8n3",
    "h4096i2048e256t6|tp1ep1|w13|mxfp4|real:large_mid|prefill-16384",
    "h4096i2048e256t6|tp8ep1|w2|mxfp8|real:tiny_mid|decode-bs64n3",
    "h4096i2048e256t6|tp4ep4|w13|mxfp4|real:tiny_mid|decode-bs1",
    "h4096i2048e256t6|tp4ep4|w13|mxfp4|real:large_mid|prefill-512",
    "h4096i2048e256t6|tp4ep4|w13|mxfp4|real:large_mid|prefill-2048",
    "h4096i2048e256t6|tp4ep4|w13|mxfp8|real:tiny_mid|decode-bs1",
    "h4096i2048e256t6|tp4ep4|w13|bf16|real:tiny_mid|decode-bs1",
    "h4096i2048e256t6|tp4ep4|w2|mxfp4|real:tiny_mid|decode-bs1",
    "h4096i2048e256t6|tp4ep4|w2|mxfp8|real:tiny_mid|decode-bs1",
    "h5120i2304e384t6|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs1n3",
    "h6144i2048e256t8|tp1ep1|w13|fp8block|real:tiny_mid|decode-bs2",
    "h6144i2048e256t8|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs2",
    "h6144i2048e256t8|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs2",
    "h6144i2048e256t8|tp1ep1|w13|bf16|real:tiny_mid|decode-bs2",
    "h6144i2048e256t8|tp1ep1|w2|mxfp4|real:large_mid|prefill-512",
    "h6144i2048e256t8|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs1",
    "h6144i2048e256t8|tp4ep1|w2|mxfp8|real:tiny_mid|decode-bs1",
    "h6144i2048e256t8|tp8ep1|w2|mxfp8|real:tiny_mid|decode-bs2",
    "h6144i2048e256t8|tp8ep1|w2|bf16|real:tiny_mid|decode-bs64n3",
    "h6144i2048e256t8|tp4ep4|w2|mxfp4|real:large_mid|prefill-4096",
    "h6144i2048e256t8|tp4ep4|w2|mxfp8|real:large_mid|prefill-4096",
    "h5120i1536e160t8|tp1ep1|w13|fp8|real:tiny_mid|decode-bs2",
    "h5120i1536e160t8|tp1ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
    "h5120i1536e160t8|tp1ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
    "h5120i1536e160t8|tp2ep1|w2|fp8|real:tiny_mid|decode-bs1",
    "h5120i1536e160t8|tp4ep1|w2|fp8|real:tiny_mid|decode-bs64n3",
    "h5120i1536e160t8|tp8ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
    "h5120i1536e160t8|tp8ep1|w13|fp8|real:large_mid|prefill-4096",
    "h5120i1536e160t8|tp8ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
    "h4096i1408e128t8|tp4ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
    "h4096i1408e128t8|tp4ep1|w13|bf16|real:large_mid|prefill-4096",
    "h4096i1408e128t8|tp4ep1|w2|fp8|real:large_mid|prefill-1024",
    "h4096i1408e128t8|tp4ep1|w2|bf16|real:large_mid|prefill-1024",
    "h4096i1408e128t8|tp4ep1|w2|bf16|real:large_mid|prefill-2048",
    "h4096i1408e128t8|tp8ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
    "h4096i1408e128t8|tp8ep1|w13|fp8|real:large_mid|prefill-2048",
    "h4096i1408e128t8|tp8ep1|w13|bf16|real:large_mid|prefill-4096",
    "h2048i768e128t8|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp2ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp2ep1|w13|mxfp8|real:large_mid|prefill-4096",
    "h2048i768e128t8|tp2ep1|w13|fp8block|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp2ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp2ep1|w2|mxfp8|real:large_mid|prefill-1024",
    "h2048i768e128t8|tp4ep1|w13|mxfp8|real:tiny_mid|decode-bs2",
    "h2048i768e128t8|tp4ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h2048i768e128t8|tp4ep1|w13|mxfp8|real:large_mid|prefill-2048",
    "h2048i768e128t8|tp4ep1|w13|fp8|real:tiny_mid|decode-bs2",
    "h2048i768e128t8|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h2048i512e512t10|tp1ep8|w13|mxfp8|real:large_mid|prefill-512",
    "h2048i512e512t10|tp1ep8|w13|mxfp8|real:large_mid|prefill-16384",
    "h2048i512e512t10|tp1ep8|w13|fp8|real:tiny_mid|decode-bs1",
    "h2048i512e512t10|tp1ep8|w13|fp8|real:large_mid|prefill-512",
    "h2048i512e512t10|tp1ep8|w2|fp8|real:large_mid|prefill-4096",
    "h2304i1024e256t8|tp1ep1|w2|mxfp8|real:large_mid|prefill-2048",
    "h2304i1024e256t8|tp1ep1|w2|mxfp8|real:large_mid|prefill-4096",
    "h7168i2048e256t8|tp8ep8|w13|fp8block|real:tiny_mid|decode-bs1",
    "h7168i2048e256t8|tp8ep8|w2|mxfp8|real:large_mid|prefill-2048",
    "h7168i2048e256t8|tp8ep8|w2|bf16|real:large_mid|prefill-2048",
    "h7168i2048e256t8|tp8ep8|w2|bf16|real:large_mid|prefill-4096",
    "h2560i640e512t10|tp1ep1|w13|mxfp8|real:large_mid|prefill-16384",
    "h2560i640e512t10|tp2ep1|w13|mxfp8|real:large_mid|prefill-512",
    "h2560i640e512t10|tp2ep1|w13|mxfp8|real:large_mid|prefill-16384",
    "h2560i640e512t10|tp2ep1|w13|mxfp4|real:large_mid|prefill-512",
    "h2560i640e512t10|tp2ep1|w13|bf16|real:large_mid|prefill-16384",
    "h2560i768e512t10|tp4ep1|w13|mxfp8|real:large_mid|prefill-16384",
    "h2560i768e512t10|tp4ep1|w13|bf16|real:large_mid|prefill-16384",
    "h4096i3072e64t8|tp1ep1|w13|mxfp4|real:large_mid|prefill-16384",
    "h8192i2560e16t1|tp1ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp1ep1|w13|fp8block|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs2",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:large_mid|prefill-512",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4_fp8|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w13|mxfp4_fp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp1ep1|w2|bf16|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w2|fp8|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w2|fp8block|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w2|mxfp8|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w2|mxfp8|real:large_mid|prefill-4096",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:tiny_mid|decode-bs256",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-2048",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-8192",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-16384",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|mixed-2048+bs8",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs1",
    "h8192i2560e16t1|tp1ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs16",
    "h8192i2560e16t1|tp2ep1|w13|mxfp8|real:tiny_mid|decode-bs1n3",
    "h8192i2560e16t1|tp2ep1|w13|mxfp4|real:large_mid|prefill-2048",
    "h8192i2560e16t1|tp2ep1|w13|mxfp4|real:large_mid|prefill-4096",
    "h8192i2560e16t1|tp2ep1|w2|bf16|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp2ep1|w2|bf16|real:large_mid|prefill-4096",
    "h8192i2560e16t1|tp2ep1|w2|fp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp2ep1|w2|mxfp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp2ep1|w2|mxfp8|real:large_mid|prefill-4096",
    "h8192i2560e16t1|tp2ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w2|bf16|real:large_mid|prefill-2048",
    "h8192i2560e16t1|tp4ep1|w2|fp8|real:tiny_mid|decode-bs8",
    "h8192i2560e16t1|tp4ep1|w2|fp8block|real:tiny_mid|decode-bs8",
    "h8192i2560e16t1|tp4ep1|w2|fp8block|real:large_mid|prefill-1024",
    "h8192i2560e16t1|tp4ep1|w2|mxfp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp4ep1|w2|mxfp8|real:large_mid|prefill-2048",
    "h8192i2560e16t1|tp4ep1|w2|mxfp4|real:large_mid|prefill-8192",
    "h8192i2560e16t1|tp4ep1|w2|mxfp4|real:large_mid|prefill-16384",
    "h8192i2560e16t1|tp8ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp8ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp8ep1|w13|mxfp4|real:tiny_mid|decode-bs1n3",
    "h8192i2560e16t1|tp8ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp8ep1|w2|bf16|real:large_mid|prefill-512",
    "h8192i2560e16t1|tp8ep1|w2|fp8|real:tiny_mid|decode-bs64n3",
    "h8192i2560e16t1|tp8ep1|w2|mxfp8|real:tiny_mid|decode-bs64n3",
)
CI_KEYS = frozenset(
    (
        "h4096i2048e256t6|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs8n3",
        "h4096i2048e256t6|tp1ep1|w13|mxfp4|real:large_mid|prefill-16384",
        "h4096i2048e256t6|tp4ep4|w13|mxfp4|real:tiny_mid|decode-bs1",
        "h4096i2048e256t6|tp4ep4|w13|mxfp8|real:tiny_mid|decode-bs1",
        "h4096i2048e256t6|tp4ep4|w13|bf16|real:tiny_mid|decode-bs1",
        "h4096i2048e256t6|tp4ep4|w2|mxfp4|real:tiny_mid|decode-bs1",
        "h4096i2048e256t6|tp4ep4|w2|mxfp8|real:tiny_mid|decode-bs1",
        "h5120i2304e384t6|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs1n3",
        "h6144i2048e256t8|tp1ep1|w13|fp8block|real:tiny_mid|decode-bs2",
        "h6144i2048e256t8|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs2",
        "h6144i2048e256t8|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs2",
        "h6144i2048e256t8|tp1ep1|w13|bf16|real:tiny_mid|decode-bs2",
        "h6144i2048e256t8|tp1ep1|w2|mxfp4|real:large_mid|prefill-512",
        "h6144i2048e256t8|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs1",
        "h6144i2048e256t8|tp4ep4|w2|mxfp4|real:large_mid|prefill-4096",
        "h5120i1536e160t8|tp1ep1|w13|fp8|real:tiny_mid|decode-bs2",
        "h5120i1536e160t8|tp1ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
        "h5120i1536e160t8|tp1ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
        "h5120i1536e160t8|tp2ep1|w2|fp8|real:tiny_mid|decode-bs1",
        "h4096i1408e128t8|tp8ep1|w13|fp8|real:large_mid|prefill-2048",
        "h4096i1408e128t8|tp8ep1|w13|bf16|real:large_mid|prefill-4096",
        "h2048i768e128t8|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
        "h2048i768e128t8|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
        "h2048i768e128t8|tp4ep1|w13|mxfp8|real:tiny_mid|decode-bs2",
        "h2048i768e128t8|tp4ep1|w13|mxfp8|real:large_mid|prefill-2048",
        "h2048i768e128t8|tp4ep1|w13|fp8|real:tiny_mid|decode-bs2",
        "h2048i768e128t8|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
        "h2048i512e512t10|tp1ep8|w13|fp8|real:tiny_mid|decode-bs1",
        "h2048i512e512t10|tp1ep8|w2|fp8|real:large_mid|prefill-4096",
        "h7168i2048e256t8|tp8ep8|w13|fp8block|real:tiny_mid|decode-bs1",
        "h7168i2048e256t8|tp8ep8|w2|mxfp8|real:large_mid|prefill-2048",
        "h7168i2048e256t8|tp8ep8|w2|bf16|real:large_mid|prefill-2048",
        "h4096i3072e64t8|tp1ep1|w13|mxfp4|real:large_mid|prefill-16384",
        "h8192i2560e16t1|tp1ep1|w13|fp8block|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp1ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs2",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4|real:large_mid|prefill-512",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4_fp8|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w13|mxfp4_fp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp1ep1|w2|bf16|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w2|fp8|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w2|fp8block|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w2|mxfp8|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:tiny_mid|decode-bs256",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-2048",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-8192",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|prefill-16384",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4|real:large_mid|mixed-2048+bs8",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs1",
        "h8192i2560e16t1|tp1ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs16",
        "h8192i2560e16t1|tp2ep1|w13|mxfp8|real:tiny_mid|decode-bs1n3",
        "h8192i2560e16t1|tp2ep1|w13|mxfp4|real:large_mid|prefill-4096",
        "h8192i2560e16t1|tp2ep1|w2|bf16|real:large_mid|prefill-4096",
        "h8192i2560e16t1|tp2ep1|w2|mxfp8|real:large_mid|prefill-4096",
        "h8192i2560e16t1|tp2ep1|w2|mxfp4_fp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp4ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp4ep1|w13|fp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp4ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp4ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp4ep1|w2|fp8block|real:tiny_mid|decode-bs8",
        "h8192i2560e16t1|tp4ep1|w2|fp8block|real:large_mid|prefill-1024",
        "h8192i2560e16t1|tp4ep1|w2|mxfp4|real:large_mid|prefill-8192",
        "h8192i2560e16t1|tp4ep1|w2|mxfp4|real:large_mid|prefill-16384",
        "h8192i2560e16t1|tp8ep1|w13|bf16|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp8ep1|w13|mxfp8|real:tiny_mid|decode-bs64n3",
        "h8192i2560e16t1|tp8ep1|w13|mxfp4|real:tiny_mid|decode-bs1n3",
        "h8192i2560e16t1|tp8ep1|w13|mxfp4|real:tiny_mid|decode-bs64n3",
    )
)
