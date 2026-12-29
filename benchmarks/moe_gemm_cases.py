# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""MoE grouped GEMM case sets: every case benchmark_moe_gemm.py (--case-set),
tests/test_moe_gemm_sanity.py and the CI regression entries run.

A case is a dict: ``dtype`` plus benchmark_moe_gemm.CASE_DEFAULTS keys.
Perf cases run 100 iterations below 256 rows per expert on average, else 20.
"""

from dataclasses import dataclass


# Dtype registry (mirrors resolve_dtype_family + the Config scale geometry)
@dataclass(frozen=True)
class DtypeSpec:
    name: str  # canonical name, as benchmark_moe_gemm.make_inputs uses it
    input_bits: int  # bits per A element
    weight_bits: int  # bits per B element (differs from input_bits only for W4A8)
    scale_kind: str  # "plain" | "tensor" | "tensor_fp32" | "block"
    group_k: int  # compiled-in K group (what weight_block_size must equal)
    group_n: int  # compiled-in N group of the B scale grid
    scale_bytes: int  # bytes per scale element (E8M0 = 1, FP32 = 4)


DTYPES = {
    "bf16": DtypeSpec("bf16", 16, 16, "plain", 0, 0, 0),
    "fp8_tensor": DtypeSpec("fp8_tensor", 8, 8, "tensor", 0, 0, 1),
    # vLLM's per-tensor fp8: one raw FP32 A scale, one FP32 B scale per expert.
    "fp8_tensor_fp32": DtypeSpec("fp8_tensor_fp32", 8, 8, "tensor_fp32", 0, 0, 4),
    "mxfp8_e4m3": DtypeSpec("mxfp8_e4m3", 8, 8, "block", 32, 1, 1),
    "mxfp4": DtypeSpec("mxfp4", 4, 4, "block", 32, 1, 1),
    # W4A8: mxfp8 activations x mxfp4 weights, on the mxfp8 scale grids.
    "mxfp4_mxfp8": DtypeSpec("mxfp4_mxfp8", 8, 4, "block", 32, 1, 1),
    # kFp8BlockScaleK/N = 128 (moe_scale_layout.hpp), FP32 scales.
    "fp8_block": DtypeSpec("fp8_block", 8, 8, "block", 128, 128, 4),
    # INT4 x INT8: int8 activations x s4 weights, FP32 (or scale_dtype=fp16)
    # scales per token and per expert and channel: one K group (kInt4Int8ScaleGroupK).
    "int4_int8": DtypeSpec("int4_int8", 8, 4, "block", 1 << 20, 1, 4),
}


def build_counts(m, topk, ep_size, num_experts, m_per_expert):
    """Per-expert M of this rank: the explicit list, else an even split (>= 1)."""
    if m_per_expert is not None:
        return list(m_per_expert)
    experts_per_gpu = num_experts // ep_size
    tokens_per_gpu = (m * topk) // ep_size
    return [max(1, tokens_per_gpu // experts_per_gpu)] * experts_per_gpu


def _perf(
    dtype, bm_name, m, n, k, num_experts=None, topk=1, ep_size=1, m_per_expert=None
):
    """A timed case; ``m_per_expert`` replaces the even split of m over the experts."""
    counts = build_counts(m, topk, ep_size, num_experts, m_per_expert)
    rows_per_expert = sum(counts) // len(counts)
    case = dict(dtype=dtype, bm_name=bm_name, m=m, n=n, k=k, topk=topk, ep_size=ep_size)
    if m_per_expert is not None:
        case["m_per_expert"] = m_per_expert
    else:
        case["num_experts"] = num_experts
    case["iterations"] = 100 if rows_per_expert < 256 else 20
    return case


def _sweep(dtype, bm_name, n, k, num_experts, topk, ep_size, tokens):
    """One perf case per token count, M split evenly over the experts."""
    return [_perf(dtype, bm_name, m, n, k, num_experts, topk, ep_size) for m in tokens]


def _uneven(dtype, bm_name, n, k, m, m_per_expert):
    """A perf case with an explicit per-expert M; ``m`` only names it."""
    return _perf(dtype, bm_name, m, n, k, m_per_expert=m_per_expert)


def _smoke(dtype, bm_name, **kw):
    """A tiny case checked on the host."""
    return dict(dtype=dtype, bm_name=bm_name, iterations=1, verify="host", **kw)


def _check(dtype, bm_name, m=0, **kw):
    """A sanity case checked on the device; m=0 with m_per_expert names it t0."""
    return dict(dtype=dtype, bm_name=bm_name, m=m, iterations=1, verify="device") | kw


# src0
_SRC0_TOKENS = (16392, 32784, 61440, 65544, 131088)

# N, K, experts, topk, ep_size, tokens; every shape for each dtype in turn
# fmt: off
_SRC0_SHAPES = [
    (3584, 1280, 24, 1, 1, _SRC0_TOKENS),
    (3584, 1280, 48, 1, 1, (32784, 65568, 131088)),
    (3584, 1280, 96, 1, 1, (16416,)),
    (3584, 1280, 192, 1, 1, (81984,)),
    (2560, 3584, 24, 1, 1, _SRC0_TOKENS),
    (2560, 3584, 48, 1, 1, (32784, 65568, 131088)),
    (2560, 3584, 96, 1, 1, (16416,)),
    (2560, 3584, 192, 1, 1, (81984,)),
]
# fmt: on
SRC0 = [
    c
    for s in _SRC0_SHAPES
    for d in ("fp8_tensor", "mxfp8_e4m3", "mxfp4")
    for c in _sweep(d, "bm_src0", *s)
]

# src1
_SRC1_TOKENS_1 = (16, 64, 192, 384, 896, 1024, 1792, 4096, 5120, 10240, 32768)
_SRC1_TOKENS_2 = (1, 4, 16, 64, 192, 384, 896, 1024, 1792, 4096, 5120, 10240, 32768)

# dtype, N, K, experts, topk, ep_size, tokens
# fmt: off
_SRC1_SWEEPS = [
    ("fp8_tensor", 4096, 1536, 128, 8, 4, _SRC1_TOKENS_1),
    ("fp8_tensor", 4096, 1536, 128, 8, 8, _SRC1_TOKENS_1),
    ("mxfp8_e4m3", 4096, 1536, 128, 8, 4, _SRC1_TOKENS_1),
    ("mxfp8_e4m3", 4096, 1536, 128, 8, 8, _SRC1_TOKENS_1),
    ("mxfp4", 4096, 1536, 128, 8, 4, _SRC1_TOKENS_1),
    ("mxfp4", 4096, 1536, 128, 8, 8, _SRC1_TOKENS_1),
    ("bf16", 3072, 4096, 128, 8, 4, _SRC1_TOKENS_2),
    ("bf16", 4096, 1536, 128, 8, 4, _SRC1_TOKENS_2),
    ("bf16", 3072, 4096, 128, 8, 8, _SRC1_TOKENS_2),
    ("bf16", 4096, 1536, 128, 8, 8, _SRC1_TOKENS_2),
    ("fp8_tensor", 3072, 4096, 128, 8, 4, _SRC1_TOKENS_2),
    ("fp8_tensor", 4096, 1536, 128, 8, 4, (1, 4)),
    ("fp8_tensor", 3072, 4096, 128, 8, 8, _SRC1_TOKENS_2),
    ("fp8_tensor", 4096, 1536, 128, 8, 8, (1, 4)),
    ("mxfp8_e4m3", 3072, 4096, 128, 8, 4, _SRC1_TOKENS_2),
    ("mxfp8_e4m3", 4096, 1536, 128, 8, 4, (1, 4)),
    ("mxfp8_e4m3", 3072, 4096, 128, 8, 8, _SRC1_TOKENS_2),
    ("mxfp8_e4m3", 4096, 1536, 128, 8, 8, (1, 4)),
    ("mxfp4", 3072, 4096, 128, 8, 4, _SRC1_TOKENS_2),
    ("mxfp4", 4096, 1536, 128, 8, 4, (1, 4)),
    ("mxfp4", 3072, 4096, 128, 8, 8, _SRC1_TOKENS_2),
    ("mxfp4", 4096, 1536, 128, 8, 8, (1, 4)),
]
# fmt: on
SRC1 = [c for s in _SRC1_SWEEPS for c in _sweep(s[0], "bm_src1", *s[1:])]

# src2
_SRC2_TOKENS = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    384,
    512,
    640,
    768,
    896,
    1024,
    1280,
    1536,
    1792,
    2048,
    4096,
    6192,
    8192,
    10240,
    12288,
    14336,
    16384,
    18432,
    20480,
    22528,
    24576,
    26624,
    28672,
    30720,
    32768,
    40960,
    49152,
    57344,
    65536,
    73728,
    81920,
    90112,
    98304,
    106496,
    114688,
    122880,
    131072,
)

# N, K, experts, topk, ep_size, tokens; every shape for each dtype in order
# fmt: off
_SRC2_SHAPES = [
    (2048, 4096, 128, 8, 4, _SRC2_TOKENS),
    (4096, 2048, 128, 8, 4, _SRC2_TOKENS),
    (2048, 4096, 128, 8, 8, _SRC2_TOKENS),
    (4096, 2048, 128, 8, 8, _SRC2_TOKENS),
    (2048, 4096, 128, 8, 16, _SRC2_TOKENS),
    (4096, 2048, 128, 8, 16, _SRC2_TOKENS),
]
# fmt: on
SRC2 = [
    c
    for d in ("bf16", "fp8_tensor", "mxfp8_e4m3", "mxfp4")
    for s in _SRC2_SHAPES
    for c in _sweep(d, "bm_src2", *s)
]

# src3
# Production-model shapes: MoE GEMMs of sweeps 1-4 not already in src0/src1/src2,
# mxfp4 and mxfp8 only, uniform M. Codename, model -> shape:
#   glm53flash       GLM-5.3-Flash                    E=288 topk=8  hidden=4096 moe_intermediate=2048
#   qwen38flashnext  Qwen3.8-Flash-Next               E=512 topk=10 hidden=2560 moe_intermediate=640
#   dsv41flash       DeepSeek-V4.1-Flash              E=384 topk=6  hidden=5120 moe_intermediate=2304
#   dsv4flash        DeepSeek-V4-Flash                E=256 topk=6  hidden=4096 moe_intermediate=2048
#   dsv4pro          DeepSeek-V4-Pro                  E=384 topk=6  hidden=7168 moe_intermediate=3072
#   dsv3             DeepSeek-V3 / V3.1 / V3.2 / R1   E=256 topk=8  hidden=7168 moe_intermediate=2048
#   glm5             GLM-5 / 5.1 / 5.2 / 5.3          E=256 topk=8  hidden=6144 moe_intermediate=2048
#   glm45            GLM-4.5 / 4.6 / 4.7              E=160 topk=8  hidden=5120 moe_intermediate=1536
#   glm45air         GLM-4.5-Air                      E=128 topk=8  hidden=4096 moe_intermediate=1408
#   glm47flash       GLM-4.7-Flash                    E=64  topk=4  hidden=2048 moe_intermediate=1536
#   qwen35_397b      Qwen3.5-397B-A17B                E=512 topk=10 hidden=4096 moe_intermediate=1024
#   qwen35_122b      Qwen3.5-122B-A10B                E=256 topk=8  hidden=3072 moe_intermediate=1024
#   qwen35_35b       Qwen3.5-35B-A3B / Qwen3.6-35B-A3B E=256 topk=8 hidden=2048 moe_intermediate=512
#   qwen3next80b     Qwen3-Next-80B-A3B               E=512 topk=10 hidden=2048 moe_intermediate=512
# Each model at tensor-parallel 1, 2, 4 and 8 with every expert on every device:
#   up (fused gate+up): K = hidden, N = 2 * moe_intermediate / tp
#   down:               K = moe_intermediate / tp, N = hidden
# Shapes are de-duplicated on (dtype, E, K, N, rows per expert); the trailing
# comment names the model, tp and source sweep.
_SRC3_TOKENS_1 = (2048, 4096, 8192, 16384, 32768, 65536, 131072)
_SRC3_TOKENS_2 = (
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)
_SRC3_TOKENS_3 = (
    1,
    256,
    512,
    1024,
    2048,
    3072,
    4096,
    8192,
    12288,
    16384,
    32768,
    49152,
    65536,
    131072,
)
_SRC3_TOKENS_4 = (
    1,
    128,
    256,
    1024,
    1536,
    2048,
    4096,
    6144,
    8192,
    16384,
    24576,
    32768,
    65536,
    98304,
    131072,
)
_SRC3_TOKENS_5 = (
    1,
    128,
    512,
    1024,
    1536,
    3072,
    4096,
    6144,
    12288,
    16384,
    24576,
    49152,
    65536,
    98304,
)
_SRC3_TOKENS_6 = (
    128,
    256,
    512,
    1536,
    2048,
    3072,
    6144,
    8192,
    12288,
    24576,
    32768,
    49152,
    98304,
    131072,
)
_SRC3_TOKENS_7 = (
    1,
    256,
    512,
    1024,
    2048,
    3072,
    4096,
    12288,
    16384,
    24576,
    49152,
    65536,
    98304,
)
_SRC3_TOKENS_8 = (
    1,
    32,
    64,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)
_SRC3_TOKENS_9 = (
    1,
    64,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)
_SRC3_TOKENS_10 = (
    1,
    128,
    256,
    512,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)
_SRC3_TOKENS_11 = (
    1,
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
    65536,
    131072,
)
_SRC3_TOKENS_12 = (
    1,
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    98304,
)
_SRC3_TOKENS_13 = (1, 128, 256, 512)
_SRC3_TOKENS_14 = (
    1024,
    2048,
    3072,
    4096,
    8192,
    12288,
    16384,
    32768,
    49152,
    65536,
    131072,
)

# dtype, N, K, experts, topk, ep_size, tokens
# fmt: off
_SRC3_SWEEPS = [
    ("mxfp4", 2048, 3072, 256, 6, 1, _SRC3_TOKENS_1),  # qwen35_122b tp=1 sweep1
    ("mxfp4", 2048, 4096, 256, 6, 1, _SRC3_TOKENS_2),  # dsv4flash tp=2 sweep1
    ("mxfp4", 2048, 6144, 256, 6, 1, _SRC3_TOKENS_1),  # glm5 tp=2 sweep1
    ("mxfp4", 2048, 7168, 256, 6, 1, _SRC3_TOKENS_1),  # dsv3 tp=2 sweep1
    ("mxfp4", 4096, 2048, 256, 6, 1, _SRC3_TOKENS_2),  # dsv4flash tp=1 sweep1
    ("mxfp4", 6144, 2048, 256, 6, 1, _SRC3_TOKENS_1),  # glm5 tp=1 sweep1
    ("mxfp4", 7168, 2048, 256, 6, 1, _SRC3_TOKENS_1),  # dsv3 tp=1 sweep1
    ("mxfp4", 2048, 4096, 512, 10, 1, _SRC3_TOKENS_2),  # qwen35_397b tp=1 sweep1
    ("mxfp4", 512, 4096, 288, 8, 1, _SRC3_TOKENS_3),  # glm53flash tp=8 sweep2
    ("mxfp4", 1024, 4096, 288, 8, 1, _SRC3_TOKENS_4),  # glm53flash tp=4 sweep2
    ("mxfp4", 2048, 4096, 288, 8, 1, _SRC3_TOKENS_3),  # glm53flash tp=2 sweep2
    ("mxfp4", 4096, 256, 288, 8, 1, _SRC3_TOKENS_5),  # glm53flash tp=8 sweep2
    ("mxfp4", 4096, 512, 288, 8, 1, _SRC3_TOKENS_6),  # glm53flash tp=4 sweep2
    ("mxfp4", 4096, 1024, 288, 8, 1, _SRC3_TOKENS_5),  # glm53flash tp=2 sweep2
    ("mxfp4", 4096, 2048, 288, 8, 1, _SRC3_TOKENS_6),  # glm53flash tp=1 sweep2
    ("mxfp4", 4096, 4096, 288, 8, 1, _SRC3_TOKENS_4),  # glm53flash tp=1 sweep2
    ("mxfp4", 576, 5120, 384, 6, 1, _SRC3_TOKENS_7),  # dsv41flash tp=8 sweep2
    ("mxfp4", 1152, 5120, 384, 6, 1, _SRC3_TOKENS_7),  # dsv41flash tp=4 sweep2
    ("mxfp4", 2304, 5120, 384, 6, 1, _SRC3_TOKENS_4),  # dsv41flash tp=2 sweep2
    ("mxfp4", 4608, 5120, 384, 6, 1, _SRC3_TOKENS_3),  # dsv41flash tp=1 sweep2
    ("mxfp4", 5120, 576, 384, 6, 1, (
        1, 128, 256, 1024, 1536, 2048, 4096, 6144, 12288, 24576, 32768, 49152, 98304, 131072,
    )),  # dsv41flash tp=4 sweep2
    ("mxfp4", 5120, 1152, 384, 6, 1, _SRC3_TOKENS_6),  # dsv41flash tp=2 sweep2
    ("mxfp4", 5120, 2304, 384, 6, 1, _SRC3_TOKENS_5),  # dsv41flash tp=1 sweep2
    ("mxfp4", 160, 2560, 512, 10, 1, _SRC3_TOKENS_6),  # qwen38flashnext tp=8 sweep2
    ("mxfp4", 320, 2560, 512, 10, 1, _SRC3_TOKENS_4),  # qwen38flashnext tp=4 sweep2
    ("mxfp4", 640, 2560, 512, 10, 1, _SRC3_TOKENS_3),  # qwen38flashnext tp=2 sweep2
    ("mxfp4", 1280, 2560, 512, 10, 1, _SRC3_TOKENS_4),  # qwen38flashnext tp=1 sweep2
    ("mxfp4", 2560, 320, 512, 10, 1, _SRC3_TOKENS_5),  # qwen38flashnext tp=2 sweep2
    ("mxfp4", 2560, 640, 512, 10, 1, _SRC3_TOKENS_6),  # qwen38flashnext tp=1 sweep2
    ("mxfp4", 384, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=8 sweep3
    ("mxfp4", 768, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=4 sweep3
    ("mxfp4", 1536, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=2 sweep3
    ("mxfp4", 2048, 192, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=8 sweep3
    ("mxfp4", 2048, 384, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=4 sweep3
    ("mxfp4", 2048, 768, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=2 sweep3
    ("mxfp4", 2048, 1536, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=1 sweep3
    ("mxfp4", 3072, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=1 sweep3
    ("mxfp4", 352, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=8 sweep3
    ("mxfp4", 704, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=4 sweep3
    ("mxfp4", 1408, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=2 sweep3
    ("mxfp4", 2816, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=1 sweep3
    ("mxfp4", 4096, 704, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=2 sweep3
    ("mxfp4", 4096, 1408, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=1 sweep3
    ("mxfp4", 384, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=8 sweep3
    ("mxfp4", 768, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=4 sweep3
    ("mxfp4", 1536, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=2 sweep3
    ("mxfp4", 3072, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=1 sweep3
    ("mxfp4", 5120, 192, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=8 sweep3
    ("mxfp4", 5120, 384, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=4 sweep3
    ("mxfp4", 5120, 768, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=2 sweep3
    ("mxfp4", 5120, 1536, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=1 sweep3
    ("mxfp4", 512, 4096, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=8 sweep3
    ("mxfp4", 512, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=8 sweep3
    ("mxfp4", 512, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=8 sweep3
    ("mxfp4", 1024, 4096, 256, 6, 1, _SRC3_TOKENS_6),  # dsv4flash tp=4 sweep3
    ("mxfp4", 1024, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=4 sweep3
    ("mxfp4", 1024, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=4 sweep3
    ("mxfp4", 2048, 4096, 256, 6, 1, (1, 128, 256)),  # dsv4flash tp=2 sweep3
    ("mxfp4", 2048, 6144, 256, 8, 1, _SRC3_TOKENS_11),  # glm5 tp=2 sweep3
    ("mxfp4", 2048, 7168, 256, 8, 1, _SRC3_TOKENS_11),  # dsv3 tp=2 sweep3
    ("mxfp4", 4096, 256, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=8 sweep3
    ("mxfp4", 4096, 512, 256, 6, 1, _SRC3_TOKENS_3),  # dsv4flash tp=4 sweep3
    ("mxfp4", 4096, 1024, 256, 6, 1, _SRC3_TOKENS_4),  # dsv4flash tp=2 sweep3
    ("mxfp4", 4096, 2048, 256, 6, 1, (1, 128, 256)),  # dsv4flash tp=1 sweep3
    ("mxfp4", 4096, 4096, 256, 6, 1, _SRC3_TOKENS_5),  # dsv4flash tp=1 sweep3
    ("mxfp4", 4096, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=1 sweep3
    ("mxfp4", 4096, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=1 sweep3
    ("mxfp4", 6144, 256, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=8 sweep3
    ("mxfp4", 6144, 512, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=4 sweep3
    ("mxfp4", 6144, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=2 sweep3
    ("mxfp4", 6144, 2048, 256, 8, 1, _SRC3_TOKENS_11),  # glm5 tp=1 sweep3
    ("mxfp4", 7168, 256, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=8 sweep3
    ("mxfp4", 7168, 512, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=4 sweep3
    ("mxfp4", 7168, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=2 sweep3
    ("mxfp4", 7168, 2048, 256, 8, 1, _SRC3_TOKENS_11),  # dsv3 tp=1 sweep3
    ("mxfp4", 768, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=8 sweep3
    ("mxfp4", 1536, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=4 sweep3
    ("mxfp4", 3072, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=2 sweep3
    ("mxfp4", 6144, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=1 sweep3
    ("mxfp4", 7168, 384, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=8 sweep3
    ("mxfp4", 7168, 768, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=4 sweep3
    ("mxfp4", 7168, 1536, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=2 sweep3
    ("mxfp4", 7168, 3072, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=1 sweep3
    ("mxfp4", 128, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=8 sweep4
    ("mxfp4", 256, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=4 sweep4
    ("mxfp4", 256, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=8 sweep4
    ("mxfp4", 512, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=2 sweep4
    ("mxfp4", 512, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=4 sweep4
    ("mxfp4", 1024, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=1 sweep4
    ("mxfp4", 1024, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=2 sweep4
    ("mxfp4", 2048, 64, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=8 sweep4
    ("mxfp4", 2048, 128, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=4 sweep4
    ("mxfp4", 2048, 256, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=2 sweep4
    ("mxfp4", 2048, 512, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=1 sweep4
    ("mxfp4", 2048, 3072, 256, 8, 1, _SRC3_TOKENS_11),  # qwen35_122b tp=1 sweep4
    ("mxfp4", 3072, 128, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=8 sweep4
    ("mxfp4", 3072, 256, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=4 sweep4
    ("mxfp4", 3072, 512, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=2 sweep4
    ("mxfp4", 3072, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=1 sweep4
    ("mxfp4", 128, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=8 sweep4
    ("mxfp4", 256, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=4 sweep4
    ("mxfp4", 256, 4096, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=8 sweep4
    ("mxfp4", 512, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=2 sweep4
    ("mxfp4", 512, 4096, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=4 sweep4
    ("mxfp4", 1024, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=1 sweep4
    ("mxfp4", 1024, 4096, 512, 10, 1, _SRC3_TOKENS_12),  # qwen35_397b tp=2 sweep4
    ("mxfp4", 2048, 64, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=8 sweep4
    ("mxfp4", 2048, 128, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=4 sweep4
    ("mxfp4", 2048, 256, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=2 sweep4
    ("mxfp4", 2048, 512, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=1 sweep4
    ("mxfp4", 2048, 4096, 512, 10, 1, _SRC3_TOKENS_13),  # qwen35_397b tp=1 sweep4
    ("mxfp4", 4096, 128, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=8 sweep4
    ("mxfp4", 4096, 256, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=4 sweep4
    ("mxfp4", 4096, 512, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=2 sweep4
    ("mxfp4", 4096, 1024, 512, 10, 1, _SRC3_TOKENS_12),  # qwen35_397b tp=1 sweep4
    ("mxfp8_e4m3", 2048, 3072, 256, 6, 1, _SRC3_TOKENS_1),  # qwen35_122b tp=1 sweep1
    ("mxfp8_e4m3", 2048, 4096, 256, 6, 1, _SRC3_TOKENS_14),  # dsv4flash tp=2 sweep1
    ("mxfp8_e4m3", 2048, 6144, 256, 6, 1, _SRC3_TOKENS_1),  # glm5 tp=2 sweep1
    ("mxfp8_e4m3", 2048, 7168, 256, 6, 1, _SRC3_TOKENS_1),  # dsv3 tp=2 sweep1
    ("mxfp8_e4m3", 4096, 2048, 256, 6, 1, (
        1024, 1536, 3072, 4096, 6144, 12288, 16384, 24576, 49152, 65536, 98304,
    )),  # dsv4flash tp=1 sweep1
    ("mxfp8_e4m3", 6144, 2048, 256, 6, 1, (4096, 16384, 65536)),  # glm5 tp=1 sweep1
    ("mxfp8_e4m3", 7168, 2048, 256, 6, 1, (2048, 8192, 32768, 131072)),  # dsv3 tp=1 sweep1
    ("mxfp8_e4m3", 2048, 4096, 512, 10, 1, _SRC3_TOKENS_14),  # qwen35_397b tp=1 sweep1
    ("mxfp8_e4m3", 512, 4096, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=8 sweep2
    ("mxfp8_e4m3", 1024, 4096, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=4 sweep2
    ("mxfp8_e4m3", 2048, 4096, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=2 sweep2
    ("mxfp8_e4m3", 4096, 256, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=8 sweep2
    ("mxfp8_e4m3", 4096, 512, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=4 sweep2
    ("mxfp8_e4m3", 4096, 1024, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=2 sweep2
    ("mxfp8_e4m3", 4096, 2048, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=1 sweep2
    ("mxfp8_e4m3", 4096, 4096, 288, 8, 1, _SRC3_TOKENS_10),  # glm53flash tp=1 sweep2
    ("mxfp8_e4m3", 576, 5120, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=8 sweep2
    ("mxfp8_e4m3", 1152, 5120, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=4 sweep2
    ("mxfp8_e4m3", 2304, 5120, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=2 sweep2
    ("mxfp8_e4m3", 5120, 288, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=8 sweep2
    ("mxfp8_e4m3", 5120, 576, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=4 sweep2
    ("mxfp8_e4m3", 5120, 1152, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=2 sweep2
    ("mxfp8_e4m3", 5120, 2304, 384, 6, 1, _SRC3_TOKENS_10),  # dsv41flash tp=1 sweep2
    ("mxfp8_e4m3", 160, 2560, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=8 sweep2
    ("mxfp8_e4m3", 320, 2560, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=4 sweep2
    ("mxfp8_e4m3", 640, 2560, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=2 sweep2
    ("mxfp8_e4m3", 1280, 2560, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=1 sweep2
    ("mxfp8_e4m3", 2560, 160, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=4 sweep2
    ("mxfp8_e4m3", 2560, 320, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=2 sweep2
    ("mxfp8_e4m3", 2560, 640, 512, 10, 1, _SRC3_TOKENS_10),  # qwen38flashnext tp=1 sweep2
    ("mxfp8_e4m3", 384, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=8 sweep3
    ("mxfp8_e4m3", 768, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=4 sweep3
    ("mxfp8_e4m3", 1536, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=2 sweep3
    ("mxfp8_e4m3", 2048, 192, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=8 sweep3
    ("mxfp8_e4m3", 2048, 384, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=4 sweep3
    ("mxfp8_e4m3", 2048, 768, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=2 sweep3
    ("mxfp8_e4m3", 2048, 1536, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=1 sweep3
    ("mxfp8_e4m3", 3072, 2048, 64, 4, 1, _SRC3_TOKENS_8),  # glm47flash tp=1 sweep3
    ("mxfp8_e4m3", 352, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=8 sweep3
    ("mxfp8_e4m3", 704, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=4 sweep3
    ("mxfp8_e4m3", 1408, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=2 sweep3
    ("mxfp8_e4m3", 2816, 4096, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=1 sweep3
    ("mxfp8_e4m3", 4096, 352, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=4 sweep3
    ("mxfp8_e4m3", 4096, 704, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=2 sweep3
    ("mxfp8_e4m3", 4096, 1408, 128, 8, 1, _SRC3_TOKENS_8),  # glm45air tp=1 sweep3
    ("mxfp8_e4m3", 384, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=8 sweep3
    ("mxfp8_e4m3", 768, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=4 sweep3
    ("mxfp8_e4m3", 1536, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=2 sweep3
    ("mxfp8_e4m3", 3072, 5120, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=1 sweep3
    ("mxfp8_e4m3", 5120, 192, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=8 sweep3
    ("mxfp8_e4m3", 5120, 384, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=4 sweep3
    ("mxfp8_e4m3", 5120, 768, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=2 sweep3
    ("mxfp8_e4m3", 5120, 1536, 160, 8, 1, _SRC3_TOKENS_9),  # glm45 tp=1 sweep3
    ("mxfp8_e4m3", 512, 4096, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=8 sweep3
    ("mxfp8_e4m3", 512, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=8 sweep3
    ("mxfp8_e4m3", 512, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=8 sweep3
    ("mxfp8_e4m3", 1024, 4096, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=4 sweep3
    ("mxfp8_e4m3", 1024, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=4 sweep3
    ("mxfp8_e4m3", 1024, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=4 sweep3
    ("mxfp8_e4m3", 2048, 4096, 256, 6, 1, _SRC3_TOKENS_13),  # dsv4flash tp=2 sweep3
    ("mxfp8_e4m3", 2048, 6144, 256, 8, 1, _SRC3_TOKENS_11),  # glm5 tp=2 sweep3
    ("mxfp8_e4m3", 2048, 7168, 256, 8, 1, _SRC3_TOKENS_11),  # dsv3 tp=2 sweep3
    ("mxfp8_e4m3", 4096, 256, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=8 sweep3
    ("mxfp8_e4m3", 4096, 512, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=4 sweep3
    ("mxfp8_e4m3", 4096, 1024, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=2 sweep3
    ("mxfp8_e4m3", 4096, 2048, 256, 6, 1, _SRC3_TOKENS_13),  # dsv4flash tp=1 sweep3
    ("mxfp8_e4m3", 4096, 4096, 256, 6, 1, _SRC3_TOKENS_10),  # dsv4flash tp=1 sweep3
    ("mxfp8_e4m3", 4096, 6144, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=1 sweep3
    ("mxfp8_e4m3", 4096, 7168, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=1 sweep3
    ("mxfp8_e4m3", 6144, 256, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=8 sweep3
    ("mxfp8_e4m3", 6144, 512, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=4 sweep3
    ("mxfp8_e4m3", 6144, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # glm5 tp=2 sweep3
    ("mxfp8_e4m3", 6144, 2048, 256, 8, 1, _SRC3_TOKENS_11),  # glm5 tp=1 sweep3
    ("mxfp8_e4m3", 7168, 256, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=8 sweep3
    ("mxfp8_e4m3", 7168, 512, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=4 sweep3
    ("mxfp8_e4m3", 7168, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # dsv3 tp=2 sweep3
    ("mxfp8_e4m3", 7168, 2048, 256, 8, 1, _SRC3_TOKENS_11),  # dsv3 tp=1 sweep3
    ("mxfp8_e4m3", 768, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=8 sweep3
    ("mxfp8_e4m3", 1536, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=4 sweep3
    ("mxfp8_e4m3", 3072, 7168, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=2 sweep3
    ("mxfp8_e4m3", 7168, 384, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=8 sweep3
    ("mxfp8_e4m3", 7168, 768, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=4 sweep3
    ("mxfp8_e4m3", 7168, 1536, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=2 sweep3
    ("mxfp8_e4m3", 7168, 3072, 384, 6, 1, _SRC3_TOKENS_10),  # dsv4pro tp=1 sweep3
    ("mxfp8_e4m3", 128, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=8 sweep4
    ("mxfp8_e4m3", 256, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=4 sweep4
    ("mxfp8_e4m3", 256, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=8 sweep4
    ("mxfp8_e4m3", 512, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=2 sweep4
    ("mxfp8_e4m3", 512, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=4 sweep4
    ("mxfp8_e4m3", 1024, 2048, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=1 sweep4
    ("mxfp8_e4m3", 1024, 3072, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=2 sweep4
    ("mxfp8_e4m3", 2048, 64, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=8 sweep4
    ("mxfp8_e4m3", 2048, 128, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=4 sweep4
    ("mxfp8_e4m3", 2048, 256, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=2 sweep4
    ("mxfp8_e4m3", 2048, 512, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_35b tp=1 sweep4
    ("mxfp8_e4m3", 2048, 3072, 256, 8, 1, _SRC3_TOKENS_11),  # qwen35_122b tp=1 sweep4
    ("mxfp8_e4m3", 3072, 128, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=8 sweep4
    ("mxfp8_e4m3", 3072, 256, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=4 sweep4
    ("mxfp8_e4m3", 3072, 512, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=2 sweep4
    ("mxfp8_e4m3", 3072, 1024, 256, 8, 1, _SRC3_TOKENS_9),  # qwen35_122b tp=1 sweep4
    ("mxfp8_e4m3", 128, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=8 sweep4
    ("mxfp8_e4m3", 256, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=4 sweep4
    ("mxfp8_e4m3", 256, 4096, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=8 sweep4
    ("mxfp8_e4m3", 512, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=2 sweep4
    ("mxfp8_e4m3", 512, 4096, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=4 sweep4
    ("mxfp8_e4m3", 1024, 2048, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=1 sweep4
    ("mxfp8_e4m3", 1024, 4096, 512, 10, 1, _SRC3_TOKENS_12),  # qwen35_397b tp=2 sweep4
    ("mxfp8_e4m3", 2048, 64, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=8 sweep4
    ("mxfp8_e4m3", 2048, 128, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=4 sweep4
    ("mxfp8_e4m3", 2048, 256, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=2 sweep4
    ("mxfp8_e4m3", 2048, 512, 512, 10, 1, _SRC3_TOKENS_10),  # qwen3next80b tp=1 sweep4
    ("mxfp8_e4m3", 2048, 4096, 512, 10, 1, _SRC3_TOKENS_13),  # qwen35_397b tp=1 sweep4
    ("mxfp8_e4m3", 4096, 128, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=8 sweep4
    ("mxfp8_e4m3", 4096, 256, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=4 sweep4
    ("mxfp8_e4m3", 4096, 512, 512, 10, 1, _SRC3_TOKENS_10),  # qwen35_397b tp=2 sweep4
    ("mxfp8_e4m3", 4096, 1024, 512, 10, 1, _SRC3_TOKENS_12),  # qwen35_397b tp=1 sweep4
]
# fmt: on
SRC3 = [c for s in _SRC3_SWEEPS for c in _sweep(s[0], "bm_src3", *s[1:])]

# src4
# Synthetic hidden-size sweep over four expert families (E256 topk6 I2048,
# E288 topk8 I1280, E512 topk10 I2048, E160 topk8 I2560) at H 2048-8192, up
# (K = H, N = I) and down (K = I, N = H), 1,024-131,072 tokens, mxfp4 and mxfp8.
# No production model has these shapes; the ones that do are in src3. Some token
# counts repeat, so those cases run twice.
_SRC4_TOKENS_1 = (
    1024,
    1536,
    2048,
    3072,
    4096,
    6144,
    8192,
    12288,
    16384,
    24576,
    32768,
    49152,
    65536,
    98304,
    131072,
)
_SRC4_TOKENS_2 = (
    1024,
    1024,
    1536,
    1536,
    2048,
    2048,
    3072,
    3072,
    4096,
    4096,
    6144,
    6144,
    8192,
    8192,
    12288,
    12288,
    16384,
    16384,
    24576,
    24576,
    32768,
    32768,
    49152,
    49152,
    65536,
    65536,
    98304,
    98304,
    131072,
    131072,
)
_SRC4_TOKENS_3 = (1024, 1536, 3072, 6144, 12288, 24576, 49152, 98304)
_SRC4_TOKENS_4 = (
    1536,
    2048,
    3072,
    6144,
    8192,
    12288,
    24576,
    32768,
    49152,
    98304,
    131072,
)
_SRC4_TOKENS_5 = (
    1024,
    1536,
    2048,
    4096,
    6144,
    8192,
    16384,
    24576,
    32768,
    65536,
    98304,
    131072,
)
_SRC4_TOKENS_6 = (
    1024,
    2048,
    3072,
    4096,
    8192,
    12288,
    16384,
    32768,
    49152,
    65536,
    131072,
)
_SRC4_TOKENS_7 = (
    1024,
    1536,
    3072,
    4096,
    6144,
    12288,
    16384,
    24576,
    49152,
    65536,
    98304,
)
_SRC4_TOKENS_8 = (
    1024,
    1024,
    1536,
    2048,
    3072,
    3072,
    4096,
    4096,
    6144,
    8192,
    12288,
    12288,
    16384,
    16384,
    24576,
    32768,
    49152,
    49152,
    65536,
    65536,
    98304,
    131072,
)
_SRC4_TOKENS_9 = (1024, 1536, 6144, 24576, 98304)

# dtype, N, K, experts, topk, ep_size, tokens
# fmt: off
_SRC4_SWEEPS = [
    ("mxfp4", 2048, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 2048, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 3072, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 4096, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 5120, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 6144, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 7168, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2560, 8192, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 3072, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 4096, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 5120, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 6144, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 7168, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 8192, 2560, 160, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 2048, 256, 6, 1, _SRC4_TOKENS_2),
    ("mxfp4", 2048, 3072, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp4", 2048, 5120, 256, 6, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 6144, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp4", 2048, 7168, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp4", 2048, 8192, 256, 6, 1, _SRC4_TOKENS_1),
    ("mxfp4", 3072, 2048, 256, 6, 1, _SRC4_TOKENS_1),
    ("mxfp4", 5120, 2048, 256, 6, 1, _SRC4_TOKENS_1),
    ("mxfp4", 6144, 2048, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp4", 7168, 2048, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp4", 8192, 2048, 256, 6, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 2048, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 3072, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 4096, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 5120, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 6144, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 7168, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 1280, 8192, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 3072, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 4096, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 5120, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 6144, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 7168, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 8192, 1280, 288, 8, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 2048, 512, 10, 1, _SRC4_TOKENS_2),
    ("mxfp4", 2048, 3072, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 5120, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 6144, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 7168, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 2048, 8192, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 3072, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 4096, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 5120, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 6144, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 7168, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp4", 8192, 2048, 512, 10, 1, _SRC4_TOKENS_1),
    ("mxfp8_e4m3", 2048, 2560, 160, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 2560, 2048, 160, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2560, 3072, 160, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 2560, 4096, 160, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2560, 5120, 160, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 2560, 6144, 160, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2560, 7168, 160, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 2560, 8192, 160, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 3072, 2560, 160, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 4096, 2560, 160, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 5120, 2560, 160, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 6144, 2560, 160, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 7168, 2560, 160, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 8192, 2560, 160, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 2048, 2048, 256, 6, 1, _SRC4_TOKENS_8),
    ("mxfp8_e4m3", 2048, 3072, 256, 6, 1, _SRC4_TOKENS_9),
    ("mxfp8_e4m3", 2048, 5120, 256, 6, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2048, 6144, 256, 6, 1, (1024, 3072, 12288, 49152)),
    ("mxfp8_e4m3", 2048, 7168, 256, 6, 1, _SRC4_TOKENS_9),
    ("mxfp8_e4m3", 2048, 8192, 256, 6, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 3072, 2048, 256, 6, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 5120, 2048, 256, 6, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 6144, 2048, 256, 6, 1, _SRC4_TOKENS_3),
    ("mxfp8_e4m3", 7168, 2048, 256, 6, 1, (1536, 3072, 6144, 12288, 24576, 49152, 98304)),
    ("mxfp8_e4m3", 8192, 2048, 256, 6, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 1280, 2048, 288, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 1280, 3072, 288, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 1280, 4096, 288, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 1280, 5120, 288, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 1280, 6144, 288, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 1280, 7168, 288, 8, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 1280, 8192, 288, 8, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2048, 1280, 288, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 3072, 1280, 288, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 4096, 1280, 288, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 5120, 1280, 288, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 6144, 1280, 288, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 7168, 1280, 288, 8, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 8192, 1280, 288, 8, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 2048, 2048, 512, 10, 1, _SRC4_TOKENS_8),
    ("mxfp8_e4m3", 2048, 3072, 512, 10, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2048, 5120, 512, 10, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 2048, 6144, 512, 10, 1, _SRC4_TOKENS_6),
    ("mxfp8_e4m3", 2048, 7168, 512, 10, 1, _SRC4_TOKENS_5),
    ("mxfp8_e4m3", 3072, 2048, 512, 10, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 4096, 2048, 512, 10, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 5120, 2048, 512, 10, 1, _SRC4_TOKENS_4),
    ("mxfp8_e4m3", 6144, 2048, 512, 10, 1, _SRC4_TOKENS_7),
    ("mxfp8_e4m3", 7168, 2048, 512, 10, 1, _SRC4_TOKENS_4),
]
# fmt: on
SRC4 = [c for s in _SRC4_SWEEPS for c in _sweep(s[0], "bm_src4", *s[1:])]

# src5
# W4A8 with uneven per-expert M at 32-32768 tokens per rank, as both mxfp4_mxfp8
# and int4_int8. Four N x K pairs: up (gate+up) and down of hidden 4096 /
# intermediate 1536 with 80 experts, and of hidden 2048 / intermediate 768 with 16.
# The per-expert M list sets the expert count; the token count only names the case.
# N, K, tokens per rank (names the row), per-expert M; every shape for each dtype in order
# fmt: off
_SRC5_SHAPES = [
    (3072, 4096, 32, [
        1, 5, 6, 2, 3, 4, 2, 5, 4, 2, 3, 4, 4, 4, 3, 2, 3, 3, 2, 4, 5, 1, 1, 3, 6, 1, 3, 1, 3, 2,
        2, 4, 2, 5, 4, 4, 2, 3, 2, 6, 2, 4, 3, 4, 3, 5, 3, 4, 3, 2, 4, 7, 5, 3, 2, 8, 1, 2, 2, 1,
        3, 2, 5, 4, 1, 4, 0, 1, 2, 4, 3, 0, 4, 0, 8, 5, 3, 2, 3, 6,
    ]),
    (3072, 4096, 64, [
        9, 2, 6, 8, 6, 8, 3, 5, 8, 5, 2, 6, 13, 7, 5, 6, 7, 4, 5, 7, 3, 6, 3, 10, 10, 11, 7, 2, 3,
        3, 17, 5, 5, 4, 5, 7, 8, 7, 7, 8, 7, 7, 8, 4, 5, 6, 7, 8, 7, 7, 7, 7, 8, 7, 5, 6, 8, 4, 6,
        5, 4, 5, 5, 4, 9, 10, 9, 3, 3, 8, 5, 7, 4, 5, 7, 7, 6, 4, 3, 4,
    ]),
    (3072, 4096, 128, [
        16, 11, 8, 16, 15, 16, 19, 10, 11, 14, 10, 13, 7, 8, 23, 17, 13, 12, 13, 12, 6, 21, 12, 18,
        9, 7, 13, 5, 13, 11, 14, 16, 12, 11, 15, 16, 10, 13, 9, 14, 8, 14, 15, 9, 10, 8, 12, 12,
        14, 11, 14, 12, 15, 16, 16, 8, 14, 12, 16, 9, 11, 14, 10, 18, 18, 15, 11, 14, 11, 14, 15,
        12, 17, 17, 7, 13, 8, 13, 12, 9,
    ]),
    (3072, 4096, 256, [
        20, 31, 22, 37, 34, 24, 18, 29, 27, 16, 19, 26, 29, 34, 36, 15, 27, 15, 17, 34, 30, 31, 20,
        24, 29, 30, 36, 25, 24, 16, 25, 22, 27, 22, 34, 19, 16, 25, 30, 26, 28, 30, 20, 22, 20, 29,
        23, 18, 30, 28, 24, 24, 27, 23, 27, 36, 27, 26, 25, 27, 26, 26, 29, 19, 39, 23, 21, 35, 29,
        23, 35, 29, 27, 23, 25, 19, 24, 28, 21, 31,
    ]),
    (3072, 4096, 1024, [
        101, 82, 108, 102, 90, 107, 99, 91, 97, 106, 107, 110, 114, 112, 102, 109, 108, 96, 96,
        103, 120, 104, 95, 101, 112, 109, 89, 108, 104, 124, 110, 100, 98, 98, 107, 108, 104, 100,
        108, 106, 111, 111, 83, 120, 92, 95, 95, 112, 118, 105, 91, 111, 120, 102, 93, 105, 90, 89,
        115, 125, 101, 104, 92, 101, 108, 116, 102, 83, 103, 101, 122, 99, 103, 100, 116, 130, 105,
        88, 103, 100,
    ]),
    (3072, 4096, 2048, [
        216, 199, 240, 180, 201, 226, 212, 223, 215, 230, 207, 204, 195, 177, 196, 198, 234, 199,
        202, 177, 214, 225, 173, 223, 175, 208, 204, 217, 219, 189, 214, 176, 198, 180, 204, 204,
        199, 218, 219, 213, 220, 185, 185, 221, 209, 199, 189, 201, 193, 203, 209, 191, 207, 210,
        205, 191, 187, 235, 234, 206, 182, 236, 233, 232, 215, 200, 219, 205, 218, 218, 212, 209,
        195, 194, 200, 240, 236, 193, 208, 187,
    ]),
    (3072, 4096, 4096, [
        408, 430, 407, 432, 407, 401, 417, 427, 409, 416, 435, 409, 399, 398, 401, 442, 431, 445,
        395, 461, 394, 403, 420, 435, 451, 405, 357, 404, 379, 395, 429, 446, 421, 401, 417, 440,
        418, 404, 440, 387, 401, 440, 401, 447, 409, 385, 421, 423, 394, 399, 409, 395, 382, 423,
        415, 417, 423, 369, 420, 406, 400, 448, 429, 442, 441, 404, 396, 423, 437, 420, 406, 424,
        404, 392, 401, 417, 422, 422, 403, 408,
    ]),
    (3072, 4096, 8192, [
        799, 855, 810, 800, 767, 795, 818, 797, 799, 822, 817, 837, 864, 831, 873, 807, 832, 806,
        792, 820, 825, 840, 788, 844, 838, 802, 817, 889, 799, 773, 840, 807, 848, 833, 834, 856,
        855, 807, 855, 836, 782, 860, 772, 822, 806, 839, 771, 843, 811, 833, 865, 827, 827, 824,
        870, 807, 848, 829, 822, 822, 814, 782, 863, 800, 845, 821, 850, 841, 873, 791, 822, 790,
        842, 774, 806, 841, 805, 842, 823, 817,
    ]),
    (3072, 4096, 16384, [
        1657, 1600, 1596, 1656, 1688, 1642, 1609, 1674, 1666, 1615, 1680, 1689, 1647, 1637, 1618,
        1596, 1657, 1612, 1635, 1646, 1635, 1669, 1600, 1543, 1664, 1616, 1576, 1637, 1602, 1638,
        1609, 1660, 1734, 1604, 1642, 1657, 1668, 1663, 1669, 1668, 1671, 1642, 1615, 1652, 1655,
        1674, 1677, 1718, 1667, 1618, 1602, 1628, 1589, 1674, 1654, 1683, 1640, 1680, 1650, 1673,
        1687, 1722, 1659, 1619, 1539, 1663, 1597, 1632, 1721, 1680, 1688, 1723, 1647, 1660, 1624,
        1666, 1564, 1648, 1694, 1652,
    ]),
    (3072, 4096, 32768, [
        3296, 3292, 3256, 3232, 3381, 3217, 3284, 3280, 3291, 3259, 3284, 3305, 3295, 3220, 3211,
        3370, 3364, 3357, 3252, 3269, 3245, 3303, 3293, 3338, 3300, 3254, 3299, 3320, 3255, 3253,
        3244, 3272, 3307, 3301, 3209, 3230, 3282, 3346, 3344, 3367, 3291, 3364, 3296, 3209, 3304,
        3328, 3281, 3364, 3188, 3270, 3257, 3245, 3289, 3274, 3289, 3250, 3210, 3319, 3151, 3311,
        3300, 3219, 3306, 3218, 3298, 3281, 3328, 3209, 3253, 3330, 3323, 3194, 3286, 3548, 3299,
        3328, 3214, 3211, 3312, 3409,
    ]),
    (1536, 2048, 128, [53, 66, 67, 61, 57, 58, 66, 63, 51, 59, 71, 68, 64, 69, 60, 58]),
    (1536, 2048, 256, [
        147, 143, 118, 123, 136, 126, 124, 126, 139, 133, 133, 122, 111, 114, 148, 116,
    ]),
    (1536, 2048, 1024, [
        484, 532, 520, 547, 523, 495, 528, 524, 496, 524, 513, 533, 524, 535, 514, 481,
    ]),
    (1536, 2048, 2048, [
        1074, 1037, 1056, 966, 1043, 1014, 996, 1015, 1062, 1014, 1019, 1041, 1021, 995, 1066,
        1023,
    ]),
    (1536, 2048, 4096, [
        2068, 2065, 2126, 2091, 2047, 2064, 2071, 2083, 2046, 1955, 2103, 2090, 2054, 2082, 2117,
        2046,
    ]),
    (1536, 2048, 8192, [
        4217, 4117, 4087, 4122, 4062, 4002, 4161, 4116, 4115, 4134, 4166, 4057, 4195, 4056, 4105,
        4179,
    ]),
    (1536, 2048, 16384, [
        8388, 8080, 8106, 8052, 8231, 8241, 8369, 8241, 8259, 8146, 8209, 8272, 8202, 8201, 8276,
        8228,
    ]),
    (1536, 2048, 32768, [
        16500, 16199, 16240, 16369, 16268, 16527, 16537, 16469, 16389, 16530, 16513, 16422, 16458,
        16530, 16449, 16321,
    ]),
    (4096, 1536, 32, [
        3, 3, 4, 4, 5, 4, 2, 1, 3, 4, 7, 2, 2, 2, 2, 3, 3, 4, 2, 3, 2, 4, 4, 2, 3, 1, 5, 5, 5, 2,
        4, 2, 4, 2, 3, 0, 3, 5, 3, 3, 3, 6, 3, 3, 2, 1, 2, 2, 1, 6, 3, 5, 5, 6, 3, 5, 5, 1, 3, 3,
        2, 3, 4, 6, 5, 3, 4, 1, 2, 2, 2, 7, 4, 0, 1, 1, 1, 2, 3, 3,
    ]),
    (4096, 1536, 64, [
        9, 2, 6, 8, 6, 8, 3, 5, 8, 5, 2, 6, 13, 7, 5, 6, 7, 4, 5, 7, 3, 6, 3, 10, 10, 11, 7, 2, 3,
        3, 17, 5, 5, 4, 5, 7, 8, 7, 7, 8, 7, 7, 8, 4, 5, 6, 7, 8, 7, 7, 7, 7, 8, 7, 5, 6, 8, 4, 6,
        5, 4, 5, 5, 4, 9, 10, 9, 3, 3, 8, 5, 7, 4, 5, 7, 7, 6, 4, 3, 4,
    ]),
    (4096, 1536, 128, [
        16, 11, 8, 16, 15, 16, 19, 10, 11, 14, 10, 13, 7, 8, 23, 17, 13, 12, 13, 12, 6, 21, 12, 18,
        9, 7, 13, 5, 13, 11, 14, 16, 12, 11, 15, 16, 10, 13, 9, 14, 8, 14, 15, 9, 10, 8, 12, 12,
        14, 11, 14, 12, 15, 16, 16, 8, 14, 12, 16, 9, 11, 14, 10, 18, 18, 15, 11, 14, 11, 14, 15,
        12, 17, 17, 7, 13, 8, 13, 12, 9,
    ]),
    (4096, 1536, 256, [
        20, 31, 22, 37, 34, 24, 18, 29, 27, 16, 19, 26, 29, 34, 36, 15, 27, 15, 17, 34, 30, 31, 20,
        24, 29, 30, 36, 25, 24, 16, 25, 22, 27, 22, 34, 19, 16, 25, 30, 26, 28, 30, 20, 22, 20, 29,
        23, 18, 30, 28, 24, 24, 27, 23, 27, 36, 27, 26, 25, 27, 26, 26, 29, 19, 39, 23, 21, 35, 29,
        23, 35, 29, 27, 23, 25, 19, 24, 28, 21, 31,
    ]),
    (4096, 1536, 1024, [
        101, 82, 108, 102, 90, 107, 99, 91, 97, 106, 107, 110, 114, 112, 102, 109, 108, 96, 96,
        103, 120, 104, 95, 101, 112, 109, 89, 108, 104, 124, 110, 100, 98, 98, 107, 108, 104, 100,
        108, 106, 111, 111, 83, 120, 92, 95, 95, 112, 118, 105, 91, 111, 120, 102, 93, 105, 90, 89,
        115, 125, 101, 104, 92, 101, 108, 116, 102, 83, 103, 101, 122, 99, 103, 100, 116, 130, 105,
        88, 103, 100,
    ]),
    (4096, 1536, 2048, [
        216, 199, 240, 180, 201, 226, 212, 223, 215, 230, 207, 204, 195, 177, 196, 198, 234, 199,
        202, 177, 214, 225, 173, 223, 175, 208, 204, 217, 219, 189, 214, 176, 198, 180, 204, 204,
        199, 218, 219, 213, 220, 185, 185, 221, 209, 199, 189, 201, 193, 203, 209, 191, 207, 210,
        205, 191, 187, 235, 234, 206, 182, 236, 233, 232, 215, 200, 219, 205, 218, 218, 212, 209,
        195, 194, 200, 240, 236, 193, 208, 187,
    ]),
    (4096, 1536, 4096, [
        408, 430, 407, 432, 407, 401, 417, 427, 409, 416, 435, 409, 399, 398, 401, 442, 431, 445,
        395, 461, 394, 403, 420, 435, 451, 405, 357, 404, 379, 395, 429, 446, 421, 401, 417, 440,
        418, 404, 440, 387, 401, 440, 401, 447, 409, 385, 421, 423, 394, 399, 409, 395, 382, 423,
        415, 417, 423, 369, 420, 406, 400, 448, 429, 442, 441, 404, 396, 423, 437, 420, 406, 424,
        404, 392, 401, 417, 422, 422, 403, 408,
    ]),
    (4096, 1536, 8192, [
        813, 793, 837, 771, 869, 789, 813, 804, 822, 796, 836, 842, 808, 804, 827, 860, 853, 845,
        839, 831, 801, 874, 827, 829, 800, 826, 800, 852, 828, 821, 784, 768, 840, 817, 860, 834,
        774, 857, 806, 841, 822, 803, 809, 805, 801, 858, 811, 786, 801, 788, 837, 815, 788, 820,
        823, 758, 838, 773, 818, 789, 827, 811, 851, 843, 799, 774, 817, 819, 858, 807, 812, 864,
        836, 831, 854, 809, 824, 823, 878, 849,
    ]),
    (4096, 1536, 16384, [
        1657, 1600, 1596, 1656, 1688, 1642, 1609, 1674, 1666, 1615, 1680, 1689, 1647, 1637, 1618,
        1596, 1657, 1612, 1635, 1646, 1635, 1669, 1600, 1543, 1664, 1616, 1576, 1637, 1602, 1638,
        1609, 1660, 1734, 1604, 1642, 1657, 1668, 1663, 1669, 1668, 1671, 1642, 1615, 1652, 1655,
        1674, 1677, 1718, 1667, 1618, 1602, 1628, 1589, 1674, 1654, 1683, 1640, 1680, 1650, 1673,
        1687, 1722, 1659, 1619, 1539, 1663, 1597, 1632, 1721, 1680, 1688, 1723, 1647, 1660, 1624,
        1666, 1564, 1648, 1694, 1652,
    ]),
    (4096, 1536, 32768, [
        3296, 3292, 3256, 3232, 3381, 3217, 3284, 3280, 3291, 3259, 3284, 3305, 3295, 3220, 3211,
        3370, 3364, 3357, 3252, 3269, 3245, 3303, 3293, 3338, 3300, 3254, 3299, 3320, 3255, 3253,
        3244, 3272, 3307, 3301, 3209, 3230, 3282, 3346, 3344, 3367, 3291, 3364, 3296, 3209, 3304,
        3328, 3281, 3364, 3188, 3270, 3257, 3245, 3289, 3274, 3289, 3250, 3210, 3319, 3151, 3311,
        3300, 3219, 3306, 3218, 3298, 3281, 3328, 3209, 3253, 3330, 3323, 3194, 3286, 3548, 3299,
        3328, 3214, 3211, 3312, 3409,
    ]),
    (2048, 768, 128, [67, 65, 64, 64, 58, 61, 68, 72, 65, 80, 57, 67, 53, 69, 77, 82]),
    (2048, 768, 256, [
        127, 122, 140, 129, 129, 125, 126, 114, 132, 137, 138, 132, 125, 125, 132, 145,
    ]),
    (2048, 768, 1024, [
        484, 532, 520, 547, 523, 495, 528, 524, 496, 524, 513, 533, 524, 535, 514, 481,
    ]),
    (2048, 768, 2048, [
        969, 956, 1039, 1051, 1049, 1032, 1029, 1057, 1021, 1016, 1079, 1051, 1069, 1037, 1017,
        974,
    ]),
    (2048, 768, 4096, [
        2068, 2065, 2126, 2091, 2047, 2064, 2071, 2083, 2046, 1955, 2103, 2090, 2054, 2082, 2117,
        2046,
    ]),
    (2048, 768, 8192, [
        4217, 4117, 4087, 4122, 4062, 4002, 4161, 4116, 4115, 4134, 4166, 4057, 4195, 4056, 4105,
        4179,
    ]),
    (2048, 768, 16384, [
        8223, 8284, 8107, 8194, 7991, 8274, 8225, 8249, 8351, 8281, 8245, 8183, 8324, 8334, 8328,
        8052,
    ]),
    (2048, 768, 32768, [
        16410, 16371, 16430, 16574, 16491, 16274, 16350, 16526, 16556, 16311, 16357, 16204, 16445,
        16556, 16425, 16501,
    ]),
]
# fmt: on
SRC5 = [
    _uneven(d, "bm_src5", *s)
    for d in ("mxfp4_mxfp8", "int4_int8")
    for s in _SRC5_SHAPES
]

# quick_benchmark: 100 shapes for every dtype, a subset of src0-src5 chosen to
# cover every range of M per expert, N, K, local experts, topk, ep_size and work
# size, N or K not a multiple of 256, and uneven or zero-M loads. The comment
# gives the source set, local experts, M per expert, N and K.
# fmt: off
_QUICK_BENCHMARK_SHAPES = [
    dict(m=16416, n=3584, k=1280, num_experts=96),  # src0 E=96 topk=1 ep=1 m_per_expert=171 N=3584 K=1280
    dict(m=81984, n=3584, k=1280, num_experts=192),  # src0 E=192 topk=1 ep=1 m_per_expert=427 N=3584 K=1280
    dict(m=16392, n=3584, k=1280, num_experts=24),  # src0 E=24 topk=1 ep=1 m_per_expert=683 N=3584 K=1280
    dict(m=65568, n=3584, k=1280, num_experts=48),  # src0 E=48 topk=1 ep=1 m_per_expert=1366 N=3584 K=1280
    dict(m=131088, n=3584, k=1280, num_experts=48),  # src0 E=48 topk=1 ep=1 m_per_expert=2731 N=3584 K=1280
    dict(m=131088, n=3584, k=1280, num_experts=24),  # src0 E=24 topk=1 ep=1 m_per_expert=5462 N=3584 K=1280
    dict(m=1, n=3072, k=4096, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=1 N=3072 K=4096
    dict(m=16, n=4096, k=1536, num_experts=128, topk=8, ep_size=8),  # src1 E=16 topk=8 ep=8 m_per_expert=1 N=4096 K=1536
    dict(m=64, n=4096, k=1536, num_experts=128, topk=8, ep_size=8),  # src1 E=16 topk=8 ep=8 m_per_expert=4 N=4096 K=1536
    dict(m=192, n=4096, k=1536, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=12 N=4096 K=1536
    dict(m=384, n=3072, k=4096, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=24 N=3072 K=4096
    dict(m=896, n=4096, k=1536, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=56 N=4096 K=1536
    dict(m=1024, n=4096, k=1536, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=64 N=4096 K=1536
    dict(m=4096, n=4096, k=1536, num_experts=128, topk=8, ep_size=8),  # src1 E=16 topk=8 ep=8 m_per_expert=256 N=4096 K=1536
    dict(m=10240, n=3072, k=4096, num_experts=128, topk=8, ep_size=4),  # src1 E=32 topk=8 ep=4 m_per_expert=640 N=3072 K=4096
    dict(m=32768, n=3072, k=4096, num_experts=128, topk=8, ep_size=8),  # src1 E=16 topk=8 ep=8 m_per_expert=2048 N=3072 K=4096
    dict(m=1, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=1 N=2048 K=4096
    dict(m=32, n=2048, k=4096, num_experts=128, topk=8, ep_size=8),  # src2 E=16 topk=8 ep=8 m_per_expert=2 N=2048 K=4096
    dict(m=32, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=2 N=2048 K=4096
    dict(m=32, n=4096, k=2048, num_experts=128, topk=8, ep_size=4),  # src2 E=32 topk=8 ep=4 m_per_expert=2 N=4096 K=2048
    dict(m=64, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=4 N=2048 K=4096
    dict(m=64, n=4096, k=2048, num_experts=128, topk=8, ep_size=4),  # src2 E=32 topk=8 ep=4 m_per_expert=4 N=4096 K=2048
    dict(m=128, n=2048, k=4096, num_experts=128, topk=8, ep_size=8),  # src2 E=16 topk=8 ep=8 m_per_expert=8 N=2048 K=4096
    dict(m=128, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=8 N=2048 K=4096
    dict(m=256, n=2048, k=4096, num_experts=128, topk=8, ep_size=8),  # src2 E=16 topk=8 ep=8 m_per_expert=16 N=2048 K=4096
    dict(m=512, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=32 N=2048 K=4096
    dict(m=1024, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=64 N=2048 K=4096
    dict(m=2048, n=2048, k=4096, num_experts=128, topk=8, ep_size=4),  # src2 E=32 topk=8 ep=4 m_per_expert=128 N=2048 K=4096
    dict(m=4096, n=4096, k=2048, num_experts=128, topk=8, ep_size=4),  # src2 E=32 topk=8 ep=4 m_per_expert=256 N=4096 K=2048
    dict(m=8192, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=512 N=2048 K=4096
    dict(m=16384, n=4096, k=2048, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=1024 N=4096 K=2048
    dict(m=32768, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=2048 N=2048 K=4096
    dict(m=65536, n=2048, k=4096, num_experts=128, topk=8, ep_size=16),  # src2 E=8 topk=8 ep=16 m_per_expert=4096 N=2048 K=4096
    dict(m=65536, n=2048, k=4096, num_experts=128, topk=8, ep_size=4),  # src2 E=32 topk=8 ep=4 m_per_expert=4096 N=2048 K=4096
    dict(m=1, n=320, k=2560, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=1 N=320 K=2560
    dict(m=1, n=512, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=1 N=512 K=6144
    dict(m=1, n=1536, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=1 N=1536 K=2048
    dict(m=1, n=5120, k=192, num_experts=160, topk=8),  # src3 E=160 topk=8 ep=1 m_per_expert=1 N=5120 K=192
    dict(m=1, n=5120, k=576, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=1 N=5120 K=576
    dict(m=64, n=256, k=2048, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=2 N=256 K=2048
    dict(m=32, n=704, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=2 N=704 K=4096
    dict(m=32, n=2048, k=192, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=2 N=2048 K=192
    dict(m=128, n=6144, k=7168, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=2 N=6144 K=7168
    dict(m=64, n=352, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=4 N=352 K=4096
    dict(m=256, n=768, k=7168, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=4 N=768 K=7168
    dict(m=128, n=2048, k=64, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=4 N=2048 K=64
    dict(m=128, n=6144, k=256, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=4 N=6144 K=256
    dict(m=256, n=512, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=8 N=512 K=6144
    dict(m=256, n=6144, k=512, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=8 N=6144 K=512
    dict(m=512, n=160, k=2560, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=10 N=160 K=2560
    dict(m=256, n=5120, k=192, num_experts=160, topk=8),  # src3 E=160 topk=8 ep=1 m_per_expert=12 N=5120 K=192
    dict(m=256, n=768, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=16 N=768 K=2048
    dict(m=256, n=1408, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=16 N=1408 K=4096
    dict(m=512, n=4096, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=16 N=4096 K=6144
    dict(m=512, n=6144, k=512, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=16 N=6144 K=512
    dict(m=1536, n=5120, k=1152, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=24 N=5120 K=1152
    dict(m=512, n=352, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=32 N=352 K=4096
    dict(m=1024, n=512, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=32 N=512 K=6144
    dict(m=512, n=2048, k=768, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=32 N=2048 K=768
    dict(m=2048, n=7168, k=384, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=32 N=7168 K=384
    dict(m=1024, n=384, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=64 N=384 K=2048
    dict(m=2048, n=1024, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=64 N=1024 K=6144
    dict(m=2048, n=6144, k=256, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=64 N=6144 K=256
    dict(m=4096, n=4096, k=128, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=80 N=4096 K=128
    dict(m=3072, n=512, k=4096, num_experts=288, topk=8),  # src3 E=288 topk=8 ep=1 m_per_expert=85 N=512 K=4096
    dict(m=8192, n=2048, k=64, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=160 N=2048 K=64
    dict(m=6144, n=4096, k=256, num_experts=288, topk=8),  # src3 E=288 topk=8 ep=1 m_per_expert=170 N=4096 K=256
    dict(m=12288, n=576, k=5120, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=192 N=576 K=5120
    dict(m=16384, n=1152, k=5120, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=256 N=1152 K=5120
    dict(m=4096, n=2048, k=192, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=256 N=2048 K=192
    dict(m=8192, n=6144, k=512, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=256 N=6144 K=512
    dict(m=8192, n=352, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=512 N=352 K=4096
    dict(m=8192, n=2048, k=192, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=512 N=2048 K=192
    dict(m=16384, n=6144, k=512, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=512 N=6144 K=512
    dict(m=32768, n=640, k=2560, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=640 N=640 K=2560
    dict(m=16384, n=352, k=4096, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=1024 N=352 K=4096
    dict(m=16384, n=768, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=1024 N=768 K=2048
    dict(m=98304, n=2560, k=640, num_experts=512, topk=10),  # src3 E=512 topk=10 ep=1 m_per_expert=1920 N=2560 K=640
    dict(m=65536, n=128, k=2048, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=2048 N=128 K=2048
    dict(m=32768, n=384, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=2048 N=384 K=2048
    dict(m=131072, n=7168, k=384, num_experts=384, topk=6),  # src3 E=384 topk=6 ep=1 m_per_expert=2048 N=7168 K=384
    dict(m=65536, n=384, k=2048, num_experts=64, topk=4),  # src3 E=64 topk=4 ep=1 m_per_expert=4096 N=384 K=2048
    dict(m=131072, n=512, k=6144, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=4096 N=512 K=6144
    dict(m=65536, n=4096, k=704, num_experts=128, topk=8),  # src3 E=128 topk=8 ep=1 m_per_expert=4096 N=4096 K=704
    dict(m=131072, n=6144, k=256, num_experts=256, topk=8),  # src3 E=256 topk=8 ep=1 m_per_expert=4096 N=6144 K=256
    dict(m=1536, n=2048, k=1280, num_experts=288, topk=8),  # src4 E=288 topk=8 ep=1 m_per_expert=42 N=2048 K=1280
    dict(m=1536, n=2048, k=2560, num_experts=160, topk=8),  # src4 E=160 topk=8 ep=1 m_per_expert=76 N=2048 K=2560
    dict(m=3072, n=6144, k=2560, num_experts=160, topk=8),  # src4 E=160 topk=8 ep=1 m_per_expert=153 N=6144 K=2560
    dict(m=12288, n=2048, k=6144, num_experts=256, topk=6),  # src4 E=256 topk=6 ep=1 m_per_expert=288 N=2048 K=6144
    dict(m=24576, n=1280, k=6144, num_experts=288, topk=8),  # src4 E=288 topk=8 ep=1 m_per_expert=682 N=1280 K=6144
    dict(m=49152, n=6144, k=1280, num_experts=288, topk=8),  # src4 E=288 topk=8 ep=1 m_per_expert=1365 N=6144 K=1280
    dict(m=49152, n=2560, k=6144, num_experts=160, topk=8),  # src4 E=160 topk=8 ep=1 m_per_expert=2457 N=2560 K=6144
    dict(m=32, n=4096, k=1536, m_per_expert=[
        3, 3, 4, 4, 5, 4, 2, 1, 3, 4, 7, 2, 2, 2, 2, 3, 3, 4, 2, 3, 2, 4, 4, 2, 3, 1, 5, 5, 5, 2,
        4, 2, 4, 2, 3, 0, 3, 5, 3, 3, 3, 6, 3, 3, 2, 1, 2, 2, 1, 6, 3, 5, 5, 6, 3, 5, 5, 1, 3, 3,
        2, 3, 4, 6, 5, 3, 4, 1, 2, 2, 2, 7, 4, 0, 1, 1, 1, 2, 3, 3,
    ]),  # src5 E=80 topk=1 ep=1 m_per_expert=3.1 avg, max 7, 2 zero N=4096 K=1536
    dict(m=128, n=3072, k=4096, m_per_expert=[
        16, 11, 8, 16, 15, 16, 19, 10, 11, 14, 10, 13, 7, 8, 23, 17, 13, 12, 13, 12, 6, 21, 12, 18,
        9, 7, 13, 5, 13, 11, 14, 16, 12, 11, 15, 16, 10, 13, 9, 14, 8, 14, 15, 9, 10, 8, 12, 12,
        14, 11, 14, 12, 15, 16, 16, 8, 14, 12, 16, 9, 11, 14, 10, 18, 18, 15, 11, 14, 11, 14, 15,
        12, 17, 17, 7, 13, 8, 13, 12, 9,
    ]),  # src5 E=80 topk=1 ep=1 m_per_expert=12.7 avg, max 23, 0 zero N=3072 K=4096
    dict(m=128, n=1536, k=2048, m_per_expert=[
        53, 66, 67, 61, 57, 58, 66, 63, 51, 59, 71, 68, 64, 69, 60, 58,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=61.9 avg, max 71, 0 zero N=1536 K=2048
    dict(m=128, n=2048, k=768, m_per_expert=[
        67, 65, 64, 64, 58, 61, 68, 72, 65, 80, 57, 67, 53, 69, 77, 82,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=66.8 avg, max 82, 0 zero N=2048 K=768
    dict(m=256, n=1536, k=2048, m_per_expert=[
        147, 143, 118, 123, 136, 126, 124, 126, 139, 133, 133, 122, 111, 114, 148, 116,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=128.7 avg, max 148, 0 zero N=1536 K=2048
    dict(m=2048, n=1536, k=2048, m_per_expert=[
        1074, 1037, 1056, 966, 1043, 1014, 996, 1015, 1062, 1014, 1019, 1041, 1021, 995, 1066,
        1023,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=1027.6 avg, max 1074, 0 zero N=1536 K=2048
    dict(m=4096, n=1536, k=2048, m_per_expert=[
        2068, 2065, 2126, 2091, 2047, 2064, 2071, 2083, 2046, 1955, 2103, 2090, 2054, 2082, 2117,
        2046,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=2069.2 avg, max 2126, 0 zero N=1536 K=2048
    dict(m=8192, n=1536, k=2048, m_per_expert=[
        4217, 4117, 4087, 4122, 4062, 4002, 4161, 4116, 4115, 4134, 4166, 4057, 4195, 4056, 4105,
        4179,
    ]),  # src5 E=16 topk=1 ep=1 m_per_expert=4118.2 avg, max 4217, 0 zero N=1536 K=2048
]
# fmt: on
QUICK_BENCHMARK = [
    _perf(d, "bm_template", **s) for d in DTYPES for s in _QUICK_BENCHMARK_SHAPES
]

# The dtypes with a fused gate/up kernel (fp8_block has none).
GATE_UP_DTYPES = (
    "bf16",
    "fp8_tensor",
    "mxfp8_e4m3",
    "mxfp4",
    "mxfp4_mxfp8",
    "int4_int8",
)

# smoke
# fmt: off
SMOKE = [
    # Tiny CRI cases checked against a host reference outside the timing interval.
    _smoke("bf16", "smoke", n=128, k=128, m_per_expert=[8, 3]),
    _smoke("fp8_tensor", "smoke", n=128, k=128, m_per_expert=[8, 3]),
    _smoke("mxfp8_e4m3", "smoke", n=128, k=128, m_per_expert=[8, 3]),
    _smoke("mxfp4", "smoke", n=128, k=128, m_per_expert=[8, 3]),
    *(_smoke(d, "smoke", n=128, k=128, m_per_expert=[8, 3], gate_up=True) for d in GATE_UP_DTYPES),
]
# fmt: on

# sanity
# fmt: off
SANITY = [
    # MoE grouped-GEMM CRI / Xe3p correctness sanity: tests/test_moe_gemm_sanity.py runs
    # every row through deepklox.moe_gemm. At least one row per code path the host
    # selection and the device scheduler can take: every flavor (family, mid384, narrow
    # 256/320/384, small K, mxfp4 BigK at both prefetch distances), every kernel kind
    # (Tiny / Mid / Normal / All), every tail and floor-bucket case, the SLM decode plan,
    # the plain dynamic scan and the atomic tile handout, the small-memory small-M ladder, the
    # mxfp4 D-store policies, prepacked-B K/N tails, plus one 128-expert stress row per
    # dtype, plus two router rows per dtype (uneven, vLLM-router-derived per-expert M
    # instead of an explicit m_per_expert list). The `# path:` line above a row names
    # the path it hits with exact per-expert counts. Through moe_gemm, dynamic M passes
    # the exact row total as both the total and the max rows, plus a best-guess row
    # tiles (grouped_gemm_xe3_interface.hpp), so the decode plan and tile handout gates
    # can pick differently from the path line.
    # Section J2 adds the mxfp8 D-store policies and device variant 1's host tuning.
    #
    # Not forced by any row: the mxfp4 Normal kernel without the K-loop barrier,
    # which needs tiles > 12 * the card's Xe-core count (a device property).
    #
    # Every row uses verify="device" except section (V), which keeps verify="host"
    # tested; a verify mismatch fails the test.
    #
    # A routed row gives router (and its keys topk, scoring_func, num_expert_group,
    # topk_group, e_score_correction_bias, num_fused_shared_experts) or
    # routing_simulation_strategy plus m instead of m_per_expert;
    # benchmark_moe_gemm.py's route_counts() derives the per-expert M (see "(R)
    # ROUTED LOADS" below).
    # ===========================================================================
    # (A) FLAVOR SELECT -- family default (BLK_N=512, mid_n=256, is_bigk=false).
    #     N=4096 K=2048 E=10 is outside the narrow-N and mid384 windows, and for mxfp4
    #     it has too few BigK tiles (tiles=10*16=160, *K=327680 > 2^18) to take BigK.
    # ===========================================================================
    # path: flavor=family dynamic_m All
    _check(
        "fp8_tensor", "path_fp8_tensor_family", n=4096, k=2048,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),
    # path: flavor=family dynamic_m All
    _check(
        "bf16", "path_bf16_family", n=4096, k=2048,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),
    # path: flavor=family dynamic_m All
    _check(
        "fp8_block", "path_fp8_block_family", n=4096, k=2048, weight_block_size=128,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),
    # path: flavor=family dynamic_m All
    _check(
        "mxfp8_e4m3", "path_mxfp8_family", n=4096, k=2048,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),
    # path: flavor=family (not BigK) dynamic_m All
    _check(
        "mxfp4", "path_mxfp4_family", n=4096, k=2048,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),

    # ===========================================================================
    # (B) FLAVOR SELECT -- mid384 variant (mid_tile_n(N)=384 for N in {1536,3072}).
    #     bf16 / fp8_tensor have no small-K or narrow sibling at N=1536, so every N=1536
    #     row below already runs mid384. mxfp8 / mxfp4 only reach it once K >= 1024
    #     disables the small-K check first (k1920 > 1024, so small-K does not win).
    # ===========================================================================
    # path: flavor=mid384 dynamic_m All
    _check(
        "fp8_tensor", "path_fp8_tensor_mid384_dynamic", n=1536, k=512,
        m_per_expert=[200, 512, 683, 1024],
    ),
    # path: flavor=mid384 dynamic_m All
    _check("bf16", "path_bf16_mid384_dynamic", n=1536, k=512, m_per_expert=[200, 512, 683, 1024]),
    # path: flavor=mid384 uniform_m Normal (K>=1024 so small-K does not win)
    _check(
        "mxfp8_e4m3", "path_mxfp8_mid384_normal_k1920", n=3072, k=1920,
        m_per_expert=[683, 683, 683, 683],
    ),
    # path: flavor=mid384 (not BigK: tiles=4*12=48, tiles*K=92160<=2^18) uniform_m Normal
    _check(
        "mxfp4", "path_mxfp4_mid384_normal_k1920", n=3072, k=1920,
        m_per_expert=[683, 683, 683, 683],
    ),

    # ===========================================================================
    # (C) FLAVOR SELECT -- narrow-N (BLK_N 256 / 320 / 384, no Mid kind).
    #     bf16 / fp8_tensor / fp8_block have no small-K sibling, so a dynamic-M row at
    #     any K already reaches the registered narrow flavor. mxfp8 / mxfp4 DO have a
    #     small-K flavor, and small-K is checked first in pick_flavor before narrow-N
    #    : at K=512 a dynamic-M
    #     row makes want_small_k true, so the small-K flavor wins there instead of
    #     narrow-N. The mxfp8 / mxfp4 rows below use K=2048 (>= kSmallKMaxK=1024) to
    #     disable small-K and land on the real narrow flavor.
    # ===========================================================================
    # path: flavor=narrow256
    _check("bf16", "smalln_bf16_n256_p2", n=256, k=512, m_per_expert=[64, 65, 100, 128]),
    # path: flavor=narrow320
    _check("bf16", "smalln_bf16_n320_p2", n=320, k=512, m_per_expert=[64, 65, 100, 128]),
    # path: flavor=narrow384
    _check("bf16", "smalln_bf16_n384_p2", n=384, k=512, m_per_expert=[64, 65, 100, 128]),
    # path: flavor=narrow256
    _check("fp8_tensor", "smalln_fp8t_n256_p2", n=256, k=512, m_per_expert=[64, 65, 100, 128]),
    # path: flavor=narrow384 (N=320 also maps here for fp8_tensor: no 320-wide flavor, pick_narrow_n(320,{256,384})=384)
    _check("fp8_tensor", "smalln_fp8t_n384_p2", n=384, k=512, m_per_expert=[64, 65, 100, 128]),
    # path: flavor=narrow256 (fp8_block has no 320/384 flavor; N=320/384 both stay family)
    _check(
        "fp8_block", "smalln_fp8blk_n640_p2", n=640, k=512, weight_block_size=128,
        m_per_expert=[64, 65, 100, 128],
    ),
    # path: flavor=narrow256 (K>=1024 disables small-K)
    _check(
        "mxfp8_e4m3", "path_mxfp8_narrow256_k2048", n=256, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),
    # path: flavor=narrow320
    _check(
        "mxfp8_e4m3", "path_mxfp8_narrow320_k2048", n=320, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),
    # path: flavor=narrow384
    _check(
        "mxfp8_e4m3", "path_mxfp8_narrow384_k2048", n=384, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),
    # path: flavor=narrow256 (K>=1024 disables small-K; narrow is picked before the BigK check so BigK never applies here)
    _check(
        "mxfp4", "path_mxfp4_narrow256_k2048", n=256, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),
    # path: flavor=narrow320
    _check(
        "mxfp4", "path_mxfp4_narrow320_k2048", n=320, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),
    # path: flavor=narrow384
    _check(
        "mxfp4", "path_mxfp4_narrow384_k2048", n=384, k=2048,
        m_per_expert=[0, 37, 129, 300, 683, 1500],
    ),

    # ===========================================================================
    # (D) FLAVOR SELECT -- small-K flavor (want_small_k: K < 1024, and dynamic M or a
    #     uniform M the family itself would run Normal). mxfp8 / mxfp4 only: the uniform
    #     K=64 rows exercise the static-M case, the K=512 dynamic-M rows the other.
    # ===========================================================================
    # path: flavor=small_k uniform_m Normal
    _check(
        "mxfp8_e4m3", "moe_mxfp8_small_k_uniform683_k64", n=2048, k=64,
        m_per_expert=[683, 683, 683, 683],
    ),
    # path: flavor=small_k uniform_m Normal
    _check(
        "mxfp4", "moe_mxfp4_small_k_uniform683_k64", n=2048, k=64,
        m_per_expert=[683, 683, 683, 683],
    ),
    # path: flavor=small_k dynamic_m All (K<1024 so dynamic_m alone wins small-K, ahead of mid384)
    _check("mxfp8_e4m3", "moe_mxfp8_dynamic_m", n=1536, k=512, m_per_expert=[200, 512, 683, 1024]),
    # path: flavor=small_k dynamic_m All
    _check("mxfp4", "moe_mxfp4_dynamic_m", n=1536, k=512, m_per_expert=[200, 512, 683, 1024]),

    # ===========================================================================
    # (E) FLAVOR SELECT -- mxfp4 BigK (N512 K256 tiny tile instead of base N256 K128),
    #     both the plain-N512 and mid384-window variants, at both prefetch distances.
    #     want_mxfp4_bigk requires tiles=E*ceil(N/256)>=48 and tiles*K<=2^18; the three
    #     rows below are shaped to satisfy both.
    # ===========================================================================
    # path: flavor=bigk_n512 prefetch_distance=2 (tiles=64,tiles*K=131072<=2^18; tiny_tiles=64<96 and K=2048>768)
    _check(
        "mxfp4", "path_mxfp4_bigk_n512_prefetch2", n=2048, k=2048,
        m_per_expert=[1, 8, 32, 100, 257, 513, 1024, 2048],
    ),
    # path: flavor=bigk_n512 prefetch_distance=0 (tiles=64,tiles*K=49152<=2^18; K<=768 forces distance 0)
    _check(
        "mxfp4", "path_mxfp4_bigk_n512_prefetch0", n=2048, k=768,
        m_per_expert=[1, 8, 32, 100, 257, 513, 1024, 2048],
    ),
    # path: flavor=bigk_mid384 (tiles=8*6=48,tiles*K=98304<=2^18; N in mid window)
    _check(
        "mxfp4", "path_mxfp4_bigk_mid384", n=1536, k=2048,
        m_per_expert=[1, 8, 32, 100, 257, 513, 1024, 1536],
    ),

    # ===========================================================================
    # (F) FLAVOR SELECT -- single-flavor dtypes (int4_int8_moe, mxfp4_mxfp8_moe/W4A8):
    #     only one compiled flavor (n512) registered for each, so no small-K / narrow-N /
    #     BigK / mid384 branch exists to enumerate; only the KIND (All/Tiny/Mid/Normal)
    #     varies.
    # ===========================================================================
    # path: flavor=family(only) dynamic_m All
    _check(
        "int4_int8", "moe_int4_int8_dynamic_m", n=1536, k=512, m_per_expert=[200, 512, 683, 1024],
    ),
    # path: flavor=family(only) uniform_m Normal
    _check(
        "int4_int8", "moe_int4_int8_uniform683", n=1536, k=512, m_per_expert=[683, 683, 683, 683],
    ),
    # path: flavor=family(only) uniform_m Tiny
    _check("int4_int8", "moe_int4_int8_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: flavor=family(only) uniform_m Mid
    _check(
        "int4_int8", "moe_int4_int8_mid_uniform384", n=4096, k=2048,
        m_per_expert=[384, 384, 384, 384],
    ),
    # path: flavor=family(only) dynamic_m All
    _check("mxfp4_mxfp8", "moe_w4a8_dynamic_m", n=1536, k=512, m_per_expert=[200, 512, 683, 1024]),
    # path: flavor=family(only) uniform_m Normal
    _check("mxfp4_mxfp8", "moe_w4a8_uniform683", n=1536, k=512, m_per_expert=[683, 683, 683, 683]),
    # path: flavor=family(only) uniform_m Tiny
    _check("mxfp4_mxfp8", "moe_w4a8_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: flavor=family(only) uniform_m Mid (mxfp4 weights with fp8 activations, whole 512-wide N tiles, K > 4096)
    _check(
        "mxfp4_mxfp8", "moe_w4a8_mid_uniform256", n=4096, k=5120,
        m_per_expert=[256, 256, 256, 256],
    ),

    # ===========================================================================
    # (F2) MID LIMIT -- mid_max_m by dtype and K (moe_kernel_flavor_select.hpp): one dynamic-M
    #     scan per rule with experts on each side of the Tiny cut and of the Mid limit.
    # ===========================================================================
    # path: dynamic_m All, the grid's default Mid limit (320): 129 and 320 Mid, 321 Normal
    _check("bf16", "mid_limit_bf16_default", n=4096, k=2048, m_per_expert=[128, 129, 320, 321]),
    # path: dynamic_m All, int8 activations above K 1280: 760 Mid, 761 Normal
    _check("int4_int8", "mid_limit_int4_int8_tall", n=4096, k=2048, m_per_expert=[128, 129, 760, 761]),
    # path: dynamic_m All, int8 activations up to K 1280: no Mid
    _check("int4_int8", "mid_limit_int4_int8_none", n=4096, k=1280, m_per_expert=[128, 129, 320, 321]),
    # path: dynamic_m All, block-scaled fp8 above K 1280: no Mid
    _check(
        "fp8_block", "mid_limit_fp8_block_none", n=4096, k=2048, weight_block_size=128,
        m_per_expert=[128, 129, 320, 321],
    ),
    # path: dynamic_m All, mxfp4 weights with fp8 activations above K 4096: 512 Mid, 513 Normal
    _check("mxfp4_mxfp8", "mid_limit_w4a8_tall", n=4096, k=5120, m_per_expert=[128, 129, 512, 513]),
    # path: dynamic_m All, mxfp4 weights with fp8 activations, whole 512-wide N tiles, up to K 4096: no Mid
    _check("mxfp4_mxfp8", "mid_limit_w4a8_none", n=4096, k=4096, m_per_expert=[128, 129, 320, 321]),

    # ===========================================================================
    # (G) KERNEL KIND -- uniform-M Tiny / Mid / Normal and dynamic-M All, every dtype.
    #     683 = Normal LOOK-2, 1366 = Normal LOOK-2 two-small tail, 8/12/128 = Tiny
    #     tiny-tiny/pad/exact.
    # ===========================================================================
    # path: kind=Tiny
    _check("fp8_tensor", "moe_fp8_tensor_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: kind=Tiny
    _check("bf16", "moe_bf16_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: kind=Tiny (small_k flavor, K<1024)
    _check("mxfp8_e4m3", "moe_mxfp8_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: kind=Tiny (small_k flavor, K<1024)
    _check("mxfp4", "moe_mxfp4_tiny_uniform8", n=1536, k=512, m_per_expert=[8, 8, 8, 8]),
    # path: kind=Normal single-leftover LOOK-2 tail
    _check(
        "fp8_tensor", "moe_fp8_tensor_uniform683", n=1536, k=512,
        m_per_expert=[683, 683, 683, 683],
    ),
    # path: kind=Normal single-leftover LOOK-2 tail
    _check("bf16", "moe_bf16_uniform683", n=1536, k=512, m_per_expert=[683, 683, 683, 683]),
    # path: kind=Normal two-small LOOK-2 tail
    _check(
        "fp8_tensor", "moe_fp8_tensor_uniform1366", n=1536, k=512,
        m_per_expert=[1366, 1366, 1366, 1366],
    ),
    # path: kind=Normal two-small LOOK-2 tail
    _check("bf16", "moe_bf16_uniform1366", n=1536, k=512, m_per_expert=[1366, 1366, 1366, 1366]),
    # path: kind=All, one scan over Tiny+Mid+Normal experts (fp8_block's own ladder: 128/64/32; Mid only up to K 1280)
    _check(
        "fp8_block", "moe_fp8_block_dynamic_all_kinds", n=1024, k=1024,
        m_per_expert=[8, 64, 200, 256, 683, 1024],
    ),

    # ===========================================================================
    # (H) PER-EXPERT TILE RULES -- normal-ladder floor bucket, exact multiple, empty
    #     experts.
    # ===========================================================================
    # path: NormalExpertFloorBucket (M=256*2+8)
    _check("bf16", "moe_bf16_floor_uniform520", n=1536, k=512, m_per_expert=[520, 520, 520, 520]),
    # path: NormalExpertFloorBucket
    _check("mxfp4", "moe_mxfp4_floor_uniform520", n=1536, k=512, m_per_expert=[520, 520, 520, 520]),
    # path: NormalExpertFloorBucket
    _check(
        "mxfp8_e4m3", "moe_mxfp8_floor_uniform520", n=1536, k=512,
        m_per_expert=[520, 520, 520, 520],
    ),
    # path: NormalExpertFloorBucket
    _check(
        "fp8_tensor", "moe_fp8_tensor_floor_uniform520", n=1536, k=512,
        m_per_expert=[520, 520, 520, 520],
    ),
    # path: NormalExpertFloorBucket + narrow (N=1280) half-stripe, All kind mixed Tiny/Normal
    _check("bf16", "moe_bf16_floor_mixed_n1280", n=1280, k=1024, m_per_expert=[
        1, 8, 32, 40, 100, 128, 257, 280, 288, 520, 539, 544, 800, 1032, 1300, 2075,
    ]),
    # path: exact-multiple tail (M=2048=8x256, no LOOK-2 pair for that expert) + empty expert (M=0) in the same dynamic scan
    _check(
        "mxfp4", "moe_mxfp4_claim_one_full_tile", n=4096, k=2048,
        m_per_expert=[2048, 16, 300, 0, 700, 64, 1500, 33, 4096, 8],
    ),

    # ===========================================================================
    # (I) SCHEDULER -- dynamic-M atomic tile handout (want_work_stealing) vs the decode
    #     plan (want_decode_plan) vs the plain serial scan.
    #     (1) handout: the (A) rows above hit it too -- N=4096 K=2048 E=10, K>1536,
    #         tiles in (64,2048].
    #     (2) decode plan: E>=32, max rows<=128, fits SLM.
    #     (3) plain serial scan: the row below has E=20<32 (no plan) and K=512<1536
    #         kWorkStealingMinK (no handout), so it falls through to the scan.
    # ===========================================================================
    # path: scheduler=decode plan (E=64>=32, max_rows=122<=128)
    _check("fp8_tensor", "plan_fp8_tensor_moe_mostly_zero_e64", n=1536, k=512, m_per_expert=[
        122, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 112, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 58,
        85, 0, 0, 0, 0, 118, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        102, 84, 0, 0, 0, 5,
    ]),
    # path: scheduler=decode plan (E=47>=32, max_rows=128<=128)
    _check("bf16", "plan_bf16_moe_random_e47", n=1536, k=512, m_per_expert=[
        82, 128, 91, 100, 118, 67, 53, 107, 45, 90, 63, 113, 24, 118, 51, 35, 60, 16, 69, 83, 29,
        11, 81, 102, 47, 16, 46, 36, 26, 19, 48, 91, 87, 113, 44, 87, 18, 15, 72, 65, 120, 2, 4,
        16, 58, 113, 84,
    ]),
    # path: scheduler=plain serial scan (E=20<32 so no plan; K=512<1536 kWorkStealingMinK so no handout)
    _check("mxfp4", "path_mxfp4_scan_no_plan_no_steal", n=1536, k=512, m_per_expert=[
        1, 8, 32, 40, 100, 128, 200, 257, 683, 1024, 2048, 4096, 0, 16, 64, 256, 512, 1500, 3000,
        99,
    ]),

    # ===========================================================================
    # (J) MXFP4-ONLY KERNEL POLICIES -- small-memory small-M ladder (taken on a small-memory
    #     card; deepklox reads the card's memory configuration, there is no flag for it), its
    #     D-store branches, and the Normal (non-ladder) kernel's D store policy on large memory.
    #     store0/1/2 are picked by shape alone (M multiple of LargeM, K threshold), not
    #     by the card's SM count, so they are deterministic on any device.
    # ===========================================================================
    # path: mxfp8 has no small-memory small-M ladder -- runs Config's own Tiny instead (control row)
    _check(
        "mxfp8_e4m3", "moe_mxfp8_bands_uniform150", n=1536, k=512,
        m_per_expert=[150, 150, 150, 150],
    ),
    # path: small-memory ladder, one-tile band, store=2 (scales ahead)
    _check("mxfp4", "moe_mxfp4_bands_uniform97", n=1536, k=512, m_per_expert=[97, 97, 97, 97]),
    # path: small-memory ladder, two-tile band, store=1 (in place)
    _check(
        "mxfp4", "moe_mxfp4_bands_store1_uniform200", n=1536, k=512,
        m_per_expert=[200, 200, 200, 200],
    ),
    # path: small-memory ladder, E>16 slot, store=2
    _check("mxfp4", "moe_mxfp4_bands_store2_uniform80_e32", n=2048, k=1024, m_per_expert=[
        80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80, 80,
        80, 80, 80, 80, 80, 80, 80, 80, 80,
    ]),
    # path: Normal kernel (barrier ON), D store policy 0 (deferred): M=1024 is an exact multiple of LargeM=256, K>=2048
    _check(
        "mxfp4", "path_mxfp4_normal_store0", n=2048, k=4096, m_per_expert=[1024, 1024, 1024, 1024],
    ),
    # path: Normal kernel (barrier ON, forced by K<2048), D store policy 1 (in place): M=300 is not a multiple of LargeM=256 (partial_m)
    _check("mxfp4", "path_mxfp4_normal_store1", n=4096, k=1024, m_per_expert=[300, 300, 300, 300]),
    # path: Normal kernel (barrier ON, M=300<=768 forces it), D store policy 2 (in place, scales ahead): partial_m and few_full, K>=2048, N<4096
    _check("mxfp4", "path_mxfp4_normal_store2", n=2048, k=4096, m_per_expert=[300, 300, 300, 300]),

    # ===========================================================================
    # (J2) DEVICE VARIANT 1 HOST TUNING -- the mxfp8 D-store kernels and the mxfp4 variant 1 store
    #     rule, taken on a variant 1 card in the large memory configuration
    #     (any other card runs D store policy 0 on these rows).
    # ===========================================================================
    # path: variant 1, small-K Normal, D store policy 1 (in place): K=512<=640
    _check(
        "mxfp8_e4m3", "path_mxfp8_variant1_normal_store1_small_k", n=2048, k=512,
        m_per_expert=[300, 300, 300, 300],
    ),
    # path: variant 1, small-K Normal, D store policy 2 (in place, scales ahead): 640<K<1024, E>=160, N>=1536
    _check("mxfp8_e4m3", "path_mxfp8_variant1_normal_store2_small_k", n=1536, k=768, m_per_expert=[
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
        200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200,
    ]),
    # path: variant 1, family Normal, D store policy 2: K>=1024, E>=160, N>=1536
    _check("mxfp8_e4m3", "path_mxfp8_variant1_normal_store2", n=2048, k=1024, m_per_expert=[
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
        640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640, 640,
    ]),
    # path: variant 1, mid384 Normal, D store policy 2: K>=1024, E>=160, N=1536
    _check("mxfp8_e4m3", "path_mxfp8_variant1_normal_store2_mid384", n=1536, k=1024, m_per_expert=[
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
        300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300, 300,
    ]),
    # path: variant 1, family Tiny, D store policy 2: K>=7168
    _check(
        "mxfp8_e4m3", "path_mxfp8_variant1_tiny_store2", n=2048, k=7168, m_per_expert=[64, 64, 64, 64],
    ),
    # path: variant 1, mid384 Tiny, D store policy 2: K>=7168
    _check(
        "mxfp8_e4m3", "path_mxfp8_variant1_tiny_store2_mid384", n=1536, k=7168,
        m_per_expert=[64, 64, 64, 64],
    ),
    # path: variant 1, family Mid, D store policy 2: N>=4608
    _check(
        "mxfp8_e4m3", "path_mxfp8_variant1_mid_store2", n=4608, k=1024,
        m_per_expert=[300, 300, 300, 300],
    ),
    # path: variant 1, BigK Normal (barrier ON, forced by K<2048), D store policy 2: N 2560-3584, K=1024 (default: policy 1)
    _check(
        "mxfp4", "path_mxfp4_variant1_normal_store2", n=3584, k=1024,
        m_per_expert=[1024, 1024, 1024, 1024, 1024, 1024, 1024, 1024],
    ),

    # ===========================================================================
    # (K) K TAIL (K not a whole DPAS atom group) and PREPACKED / VNNI-PACKED B, one row
    #     per prepacked-B dtype.
    # ===========================================================================
    # path: K tail, RCR (K-contiguous) prepacked B, dynamic scan incl. empty expert
    _check(
        "mxfp4", "ktail_mxfp4_n2560_k160_dyn", n=2560, k=160,
        m_per_expert=[0, 1, 8, 33, 100, 129, 257, 384],
    ),
    # path: K tail, prepacked B, dynamic scan
    _check(
        "mxfp4_mxfp8", "ktail_w4a8_n2560_k160_dyn", n=2560, k=160,
        m_per_expert=[0, 1, 8, 33, 100, 129, 257, 384],
    ),
    # path: prepacked B (RRR), every tile family in one scan
    _check("mxfp8_e4m3", "vnni_mxfp8_all_tiles", n=1536, k=3072, m_per_expert=[
        1, 8, 31, 64, 127, 200, 320, 383, 384, 512, 1000, 2048,
    ]),
    # path: K tail (1056=16.5x BLK_K 64) and N tail (544=17x32), prepacked B
    _check(
        "fp8_tensor", "vnni_fp8t_kntail", n=544, k=1056, m_per_expert=[3, 64, 200, 384, 700, 1100],
    ),
    # path: partial last K/N scale groups, prepacked B
    _check(
        "fp8_block", "vnni_fp8blk_partial", n=800, k=1088, weight_block_size=128,
        m_per_expert=[100, 257, 512, 9],
    ),
    # path: N tail, prepacked B, empty and 1-row experts
    _check(
        "bf16", "vnni_bf16_ntail_dyn", n=1056, k=2080,
        m_per_expert=[0, 1, 37, 256, 683, 0, 1500, 8],
    ),

    # Stress: one row per dtype, 128 experts, every tile-height edge in one skewed scan.
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("bf16", "stress_bf16_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("fp8_tensor", "stress_fp8_tensor_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("fp8_block", "stress_fp8_block_e128_skewed", n=3072, k=4096, weight_block_size=128, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("mxfp8_e4m3", "stress_mxfp8_e4m3_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("mxfp4", "stress_mxfp4_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("int4_int8", "stress_int4_int8_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),
    # path: stress: E=128 skewed dynamic M (36309 rows; 0/1/tile-edge +-1/4099 experts), every kind in one scan, many K-tiles
    _check("mxfp4_mxfp8", "stress_mxfp4_mxfp8_e128_skewed", n=3072, k=4096, m_per_expert=[
        252, 46, 58, 44, 135, 614, 60, 2801, 32, 4099, 55, 50, 73, 102, 266, 50, 120, 95, 311, 256,
        38, 36, 128, 64, 767, 41, 200, 77, 82, 51, 46, 44, 78, 357, 476, 65, 87, 85, 92, 330, 60,
        47, 73, 1305, 191, 31, 129, 7, 162, 103, 843, 104, 62, 148, 51, 4101, 64, 59, 236, 119, 47,
        48, 62, 132, 33, 109, 56, 290, 199, 95, 66, 511, 0, 39, 544, 2047, 87, 111, 0, 74, 46, 71,
        1025, 49, 513, 1022, 182, 49, 156, 57, 50, 137, 383, 437, 97, 159, 39, 44, 127, 52, 59,
        175, 706, 65, 257, 46, 57, 1797, 63, 114, 255, 74, 1023, 216, 122, 1, 230, 72, 51, 176, 60,
        392, 128, 53, 69, 87, 76, 82,
    ]),


    # Atomic tile handout, 20 back-to-back dynamic launches on one counter: nothing in this
    # harness reads the tile counters back (that readback is greedy_tile_counters_clean,
    # a check only the standalone sycl-tla benchmark runner has, not this pytest path), so
    # each row's device verify is the only check: a launch that saw a
    # counter the previous launch left dirty would hand out wrong tiles and fail verify.
    _check(
        "bf16", "moe_bf16_claim_low_edge", n=4096, k=2048, iterations=20,
        m_per_expert=[256, 256, 256, 256, 1, 0, 0, 0],
    ),
    _check("fp8_block", "moe_fp8_block_claim_k_tail", n=3072, k=1600, iterations=20, weight_block_size=128, m_per_expert=[
        256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256,
    ]),
    _check("mxfp4", "moe_mxfp4_claim_bigk0", n=256, k=2048, iterations=20, m_per_expert=[
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200, 300, 200,
        300, 200,
    ]),

    # ===========================================================================
    # (R) ROUTED LOADS -- router / routing_simulation_strategy rows
    #     (benchmark_moe_gemm.py route_counts): uneven, zero-heavy per-expert M
    #     from vLLM-style routers.
    #     (a) zero-heavy decode with a fused shared expert (DeepSeek V3 style):
    #         256 experts, 32 tokens, grouped_topk -- most experts land at M=0,
    #         the appended shared expert gets M = tokens // ep_size = 32.
    #     (b) prefill-ish uneven load: 128 experts, 512 tokens, fused_topk.
    # ===========================================================================
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "bf16", "route_bf16_decode_shared", m=32, n=3072, k=4096, num_experts=256, topk=8,
        num_expert_group=8, topk_group=4, e_score_correction_bias=True, num_fused_shared_experts=1,
        scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "bf16", "route_bf16_prefill_uneven", m=512, n=3072, k=4096, num_experts=128, topk=8,
        router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "fp8_block", "route_fp8_block_decode_shared", m=32, n=3072, k=4096, num_experts=256,
        topk=8, weight_block_size=128, num_expert_group=8, topk_group=4,
        e_score_correction_bias=True, num_fused_shared_experts=1, scoring_func='sigmoid',
        router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "fp8_block", "route_fp8_block_prefill_uneven", m=512, n=3072, k=4096, num_experts=128,
        topk=8, weight_block_size=128, router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "fp8_tensor", "route_fp8_tensor_decode_shared", m=32, n=3072, k=4096, num_experts=256,
        topk=8, num_expert_group=8, topk_group=4, e_score_correction_bias=True,
        num_fused_shared_experts=1, scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "fp8_tensor", "route_fp8_tensor_prefill_uneven", m=512, n=3072, k=4096, num_experts=128,
        topk=8, router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "int4_int8", "route_int4_int8_decode_shared", m=32, n=3072, k=4096, num_experts=256,
        topk=8, num_expert_group=8, topk_group=4, e_score_correction_bias=True,
        num_fused_shared_experts=1, scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "int4_int8", "route_int4_int8_prefill_uneven", m=512, n=3072, k=4096, num_experts=128,
        topk=8, router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "mxfp4", "route_mxfp4_decode_shared", m=32, n=3072, k=4096, num_experts=256, topk=8,
        num_expert_group=8, topk_group=4, e_score_correction_bias=True, num_fused_shared_experts=1,
        scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "mxfp4", "route_mxfp4_prefill_uneven", m=512, n=3072, k=4096, num_experts=128, topk=8,
        router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "mxfp4_mxfp8", "route_mxfp4_mxfp8_decode_shared", m=32, n=3072, k=4096, num_experts=256,
        topk=8, num_expert_group=8, topk_group=4, e_score_correction_bias=True,
        num_fused_shared_experts=1, scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "mxfp4_mxfp8", "route_mxfp4_mxfp8_prefill_uneven", m=512, n=3072, k=4096, num_experts=128,
        topk=8, router='fused_topk',
    ),
    # path: router=grouped_topk decode, zero-heavy, + 1 fused shared expert (last count = 32)
    _check(
        "mxfp8_e4m3", "route_mxfp8_e4m3_decode_shared", m=32, n=3072, k=4096, num_experts=256,
        topk=8, num_expert_group=8, topk_group=4, e_score_correction_bias=True,
        num_fused_shared_experts=1, scoring_func='sigmoid', router='grouped_topk',
    ),
    # path: router=fused_topk prefill-ish uneven load
    _check(
        "mxfp8_e4m3", "route_mxfp8_e4m3_prefill_uneven", m=512, n=3072, k=4096, num_experts=128,
        topk=8, router='fused_topk',
    ),
    # ===========================================================================
    # (X) EXPERT-PARALLEL DECODE -- one decode launch per dtype for each grid
    #     moe_kernel_flavor_select.hpp picks for it (the branch is on each row's path line):
    #     E=128 top-8 at ep 4/8/16 (32/16/8 local experts), K->N 4096->2048 and
    #     2048->4096, rank 0's per-expert counts.
    # ===========================================================================
    # path: half_width_lt_cores, ep4 2 tokens/gpu, 2 rows over 2 of 32 experts
    _check("bf16", "ep_decode_bf16_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    # path: full_width, ep4 4 tokens/gpu, 4 rows over 4 of 32 experts
    _check("bf16", "ep_decode_bf16_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    # path: persistent, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("bf16", "ep_decode_bf16_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    # path: direct_full, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("bf16", "ep_decode_bf16_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    # path: packed_noplan, ep8 16 tokens/gpu, 16 rows over 16 of 16 experts
    _check("bf16", "ep_decode_bf16_ep8_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16),
    # path: half_width_lt_cores, ep4 2 tokens/gpu, 2 rows over 2 of 32 experts
    _check("fp8_tensor", "ep_decode_fp8_tensor_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    # path: full_width, ep4 4 tokens/gpu, 4 rows over 4 of 32 experts
    _check("fp8_tensor", "ep_decode_fp8_tensor_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    # path: packed_noplan, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("fp8_tensor", "ep_decode_fp8_tensor_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    # path: direct_full, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("fp8_tensor", "ep_decode_fp8_tensor_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    # path: half_width_lt_cores, ep4 2 tokens/gpu, 2 rows over 2 of 32 experts
    _check("mxfp8_e4m3", "ep_decode_mxfp8_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    # path: mx_wide, ep4 4 tokens/gpu, 4 rows over 4 of 32 experts
    _check("mxfp8_e4m3", "ep_decode_mxfp8_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    # path: full_width, ep4 8 tokens/gpu, 8 rows over 8 of 32 experts
    _check("mxfp8_e4m3", "ep_decode_mxfp8_ep4_n2048_k4096_m8", n=2048, k=4096, m_per_expert=[1] * 8 + [0] * 24),
    # path: packed_noplan, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("mxfp8_e4m3", "ep_decode_mxfp8_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    # path: direct_full, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("mxfp8_e4m3", "ep_decode_mxfp8_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    # path: half_width_lt_cores, ep4 2 tokens/gpu, 2 rows over 2 of 32 experts
    _check("mxfp4", "ep_decode_mxfp4_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    # path: mx_wide, ep4 4 tokens/gpu, 4 rows over 4 of 32 experts
    _check("mxfp4", "ep_decode_mxfp4_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    # path: full_width, ep4 8 tokens/gpu, 8 rows over 8 of 32 experts
    _check("mxfp4", "ep_decode_mxfp4_ep4_n2048_k4096_m8", n=2048, k=4096, m_per_expert=[1] * 8 + [0] * 24),
    # path: direct_full, ep4 16 tokens/gpu, 16 rows over 16 of 32 experts
    _check("mxfp4", "ep_decode_mxfp4_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    # path: packed_noplan, ep8 16 tokens/gpu, 16 rows over 16 of 16 experts
    _check("mxfp4", "ep_decode_mxfp4_ep8_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16),
    # Expert-parallel decode shapes for the dtypes without a per-row path note: fp8 block,
    # W4A8 (mxfp4 x mxfp8) and INT4 x INT8.
    _check("fp8_block", "ep_decode_fp8_block_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    _check("fp8_block", "ep_decode_fp8_block_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    _check("fp8_block", "ep_decode_fp8_block_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    _check("fp8_block", "ep_decode_fp8_block_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    _check("fp8_block", "ep_decode_fp8_block_ep8_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16),
    _check("mxfp4_mxfp8", "ep_decode_w4a8_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    _check("mxfp4_mxfp8", "ep_decode_w4a8_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    _check("mxfp4_mxfp8", "ep_decode_w4a8_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    _check("mxfp4_mxfp8", "ep_decode_w4a8_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    _check("mxfp4_mxfp8", "ep_decode_w4a8_ep8_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16),
    _check("int4_int8", "ep_decode_int4_int8_ep4_n2048_k4096_m2", n=2048, k=4096, m_per_expert=[1] * 2 + [0] * 30),
    _check("int4_int8", "ep_decode_int4_int8_ep4_n2048_k4096_m4", n=2048, k=4096, m_per_expert=[1] * 4 + [0] * 28),
    _check("int4_int8", "ep_decode_int4_int8_ep4_n2048_k4096_m16", n=2048, k=4096, m_per_expert=[1] * 16 + [0] * 16),
    _check("int4_int8", "ep_decode_int4_int8_ep4_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16 + [0] * 16),
    _check("int4_int8", "ep_decode_int4_int8_ep8_n4096_k2048_m16", n=4096, k=2048, m_per_expert=[1] * 16),
    # ===========================================================================
    # (V) VERIFY MODE -- verify="host": inputs and reference built on the host.
    #     One int4_int8 row (its one-K-group exact fp32 sum) and one fp8_tensor row.
    # ===========================================================================
    # path: verify="host", int4_int8
    _check(
        "int4_int8", "verify_host_int4_int8", n=256, k=512, m_per_expert=[64, 17], verify='host',
    ),
    # path: verify="host", fp8_tensor
    _check(
        "fp8_tensor", "verify_host_fp8_tensor", n=256, k=512, m_per_expert=[64, 17], verify='host',
    ),
]
# fmt: on

# bias_sanity
# fmt: off
_DECODE_BIAS_DTYPES = (
    "bf16", "fp8_tensor", "mxfp8_e4m3", "mxfp4", "fp8_block", "mxfp4_mxfp8", "int4_int8"
)
# A dynamic-M scan of 16 experts that the work-stealing rule picks at K = 2048, N = 1536.
_WORK_STEALING_M = [53, 66, 67, 61, 57, 58, 66, 63, 51, 59, 71, 68, 64, 69, 60, 58]
BIAS_SANITY = [
    # MoE grouped-GEMM CRI / Xe3p correctness sanity for the epilogue bias
    # (VendorTensorMapping::bias, the bias kernels): D = A B + bias[e][n] in fp32,
    # rounded once, as sglang's fused_experts bias. tests/test_moe_gemm_sanity.py also runs each
    # row with a bf16 / fp16 bias and with a bias at a storage offset.
    #
    # tests/test_moe_gemm_sanity.py runs every row through deepklox.moe_gemm. Per dtype: one
    # dynamic-M row (an empty expert, tiny and normal experts in one scan: the All kernel), then
    # uniform-M rows that pick the Tiny, Mid and Normal kernels. A
    # uniform row also runs without the uniform_m hint (the All kernel). Each row has bias=True,
    # verify="device" and iterations=1; the bias has the product's own spread (benchmark_moe_gemm.py
    # make_bias), so a kernel that drops it fails the compare.
    #
    # A bias launch runs D store policy 0 (select_kernel): the `# path:` line gives the kind and
    # the store policy the same launch picks without a bias (store=1 -> 0: the bias kernel replaces
    # an in-place store), on a large-memory default-class card; "small memory:" is what a
    # small-memory card picks instead.
    # Two more paths: the mxfp4 Normal kernel without the k-loop barrier, and bf16 dynamic M on
    # the atomic tile handout (work stealing, K > 1536).

    # ---- bf16_moe
    # path: dynamic_m All
    _check(
        "bf16", "moe_bf16_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=mid384 uniform_m Tiny
    _check("bf16", "moe_bf16_bias_tiny64", n=1536, k=512, bias=True, m_per_expert=[64, 64, 64, 64]),
    # path: flavor=family uniform_m Mid
    _check(
        "bf16", "moe_bf16_bias_mid256", n=4096, k=2048, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "bf16", "moe_bf16_bias_normal512", n=4096, k=2048, bias=True,
        m_per_expert=[512, 512, 512, 512],
    ),

    # ---- fp8_tensor_moe
    # path: dynamic_m All
    _check(
        "fp8_tensor", "moe_fp8_tensor_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=mid384 uniform_m Tiny
    _check(
        "fp8_tensor", "moe_fp8_tensor_bias_tiny64", n=1536, k=512, bias=True,
        m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=family uniform_m Mid
    _check(
        "fp8_tensor", "moe_fp8_tensor_bias_mid256", n=4096, k=2048, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "fp8_tensor", "moe_fp8_tensor_bias_normal384", n=4096, k=2048, bias=True,
        m_per_expert=[384, 384, 384, 384],
    ),

    # ---- fp8_block_moe
    # path: dynamic_m All
    _check(
        "fp8_block", "moe_fp8_block_bias_dynamic_m", n=1536, k=512, weight_block_size=128,
        bias=True, m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=family uniform_m Tiny
    _check(
        "fp8_block", "moe_fp8_block_bias_tiny64", n=1536, k=512, weight_block_size=128, bias=True,
        m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=family uniform_m Mid (block-scaled fp8: Mid only up to K 1280)
    _check(
        "fp8_block", "moe_fp8_block_bias_mid256", n=4096, k=1024, weight_block_size=128, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "fp8_block", "moe_fp8_block_bias_normal384", n=4096, k=2048, weight_block_size=128,
        bias=True, m_per_expert=[384, 384, 384, 384],
    ),

    # ---- mxfp8_e4m3_moe
    # path: dynamic_m All
    _check(
        "mxfp8_e4m3", "moe_mxfp8_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=mid384 uniform_m Tiny
    _check(
        "mxfp8_e4m3", "moe_mxfp8_bias_tiny64", n=1536, k=512, bias=True, m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=family uniform_m Mid (small memory: the small-M ladder Tiny)
    _check(
        "mxfp8_e4m3", "moe_mxfp8_bias_mid256", n=4096, k=2048, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "mxfp8_e4m3", "moe_mxfp8_bias_normal384", n=4096, k=2048, bias=True,
        m_per_expert=[384, 384, 384, 384],
    ),

    # ---- mxfp4_moe
    # path: dynamic_m All
    _check(
        "mxfp4", "moe_mxfp4_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=family uniform_m Tiny, store=1 -> 0 (small memory: the small-M ladder Tiny, store=2 -> 0)
    _check(
        "mxfp4", "moe_mxfp4_bias_tiny64", n=2048, k=2048, bias=True, m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=BigK family uniform_m Mid, store=1 -> 0 (small memory: the small-M ladder Tiny, store=1 -> 0)
    _check(
        "mxfp4", "moe_mxfp4_bias_mid256", n=4096, k=2048, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=BigK family uniform_m Normal with the k-loop barrier, store=1 -> 0
    _check(
        "mxfp4", "moe_mxfp4_bias_normal384", n=4096, k=2048, bias=True,
        m_per_expert=[384, 384, 384, 384],
    ),

    # ---- mxfp4_mxfp8_moe
    # path: dynamic_m All
    _check(
        "mxfp4_mxfp8", "moe_w4a8_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=family uniform_m Tiny
    _check(
        "mxfp4_mxfp8", "moe_w4a8_bias_tiny64", n=1536, k=512, bias=True, m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=family uniform_m Mid (mxfp4 weights with fp8 activations, whole 512-wide N tiles, K > 4096)
    _check(
        "mxfp4_mxfp8", "moe_w4a8_bias_mid256", n=4096, k=5120, bias=True,
        m_per_expert=[256, 256, 256, 256],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "mxfp4_mxfp8", "moe_w4a8_bias_normal384", n=4096, k=2048, bias=True,
        m_per_expert=[384, 384, 384, 384],
    ),

    # ---- int4_int8_moe
    # path: dynamic_m All
    _check(
        "int4_int8", "moe_int4_int8_bias_dynamic_m", n=1536, k=512, bias=True,
        m_per_expert=[200, 512, 0, 683, 1024, 8],
    ),
    # path: flavor=family uniform_m Tiny
    _check(
        "int4_int8", "moe_int4_int8_bias_tiny64", n=1536, k=512, bias=True,
        m_per_expert=[64, 64, 64, 64],
    ),
    # path: flavor=family uniform_m Mid (int8 activations above K 1280: Mid up to 760 rows)
    _check(
        "int4_int8", "moe_int4_int8_bias_mid384", n=4096, k=2048, bias=True,
        m_per_expert=[384, 384, 384, 384],
    ),
    # path: flavor=family uniform_m Normal
    _check(
        "int4_int8", "moe_int4_int8_bias_normal1024", n=4096, k=2048, bias=True,
        m_per_expert=[1024, 1024, 1024, 1024],
    ),

    # ---- the mxfp4 no-k-loop-barrier kernel and bf16 work stealing
    # path: flavor=family uniform_m Normal without the k-loop barrier (large memory)
    _check(
        "mxfp4", "moe_mxfp4_bias_normal_no_barrier", n=2048, k=2048, bias=True,
        m_per_expert=[1024, 1024, 1024, 1024],
    ),
    # path: flavor=mid384 dynamic_m All, work stealing (K = 2048 > 1536, 64 < tiles <= 2048)
    _check("bf16", "moe_bf16_bias_work_stealing", n=1536, k=2048, bias=True,
           m_per_expert=_WORK_STEALING_M),

    # ---- the decode kernels (xe_moe_gemm_decode.hpp), one row per decode dtype
    # path: decode, packed grid, dynamic M (12 rows, an empty expert)
    *[
        _check(d, f"moe_{d}_bias_decode", n=512, k=4096, bias=True, m_per_expert=[3, 0, 8, 1])
        for d in _DECODE_BIAS_DTYPES
    ],
]
# fmt: on

# gate_up_sanity
# Fused gate/up GEMM with SiLU (deepklox.moe_gemm activation="silu"): D = silu(A B_gate) * (A B_up),
# [M, N / 2] bf16. A gate_up case is two rows, the fused kernel and the unfused moe_gemm +
# torch silu(gate) * up; tests/test_moe_gemm_sanity.py runs the fused rows and the bf16
# unfused ones. Per dtype: one dynamic-M case (an empty expert, tiny and normal experts in one
# scan), then uniform M of 8, 256 and 512; a uniform case also runs without the uniform_m hint.
# One bf16 dynamic-M case reaches the gate/up work-stealing kernel.
_GATE_UP_SANITY_NAMES = {"mxfp8_e4m3": "mxfp8", "mxfp4_mxfp8": "w4a8"}
# (name suffix, N, K, m_per_expert)
_GATE_UP_SANITY_SHAPES = [
    ("dynamic_m", 1536, 512, [200, 512, 0, 683, 1024, 8]),
    ("tiny8", 1536, 512, [8] * 4),
    ("mid256", 4096, 2048, [256] * 4),
    ("normal512", 4096, 2048, [512] * 4),
]
GATE_UP_SANITY = [
    _check(
        d,
        f"moe_{_GATE_UP_SANITY_NAMES.get(d, d)}_gate_up_{name}",
        n=n,
        k=k,
        m_per_expert=counts,
        gate_up=True,
    )
    for d in GATE_UP_DTYPES
    for name, n, k, counts in _GATE_UP_SANITY_SHAPES
] + [
    # path: dynamic_m All, work stealing (K = 2048 > 1536, 64 < tiles <= 2048)
    _check(
        "bf16",
        "moe_bf16_gate_up_work_stealing",
        n=1536,
        k=2048,
        gate_up=True,
        m_per_expert=_WORK_STEALING_M,
    ),
]

# gate_up: E128 top-8, K4096, N = gate + up = 2 x 768 | 2 x 1536. Uniform: m tokens over
# 128 experts gives M per expert m * 8 / 128 = 8, 64, 512. Routed: fused_topk, 1 / 64 / 4096
# tokens.
GATE_UP = [
    dict(
        dtype=d,
        bm_name="gate_up",
        gate_up=True,
        num_experts=128,
        topk=8,
        m=m,
        n=n,
        k=4096,
        iterations=30,
        **router,
    )
    for d in GATE_UP_DTYPES
    for n in (1536, 3072)
    for router, tokens in (
        ({}, (128, 1024, 8192)),
        ({"router": "fused_topk"}, (1, 64, 4096)),
    )
    for m in tokens
]

# ---- CI regression (benchmarks/regression/entries/gemm.py): a 128-expert top-8
# MoE layer, up (N 3072, K 4096) and down (N 4096, K 1536), decode to long prefill.
_REGRESSION_PROJ = {"up": (3072, 4096), "down": (4096, 1536)}
# Group name: (its dtypes, its smoke rows as (dtype, proj, tokens)). Each group is
# one CI entry; regression_full holds every group's dtypes.
REGRESSION_GROUPS = {
    "bf16": (
        ("bf16",),
        [("bf16", "up", 64), ("bf16", "up", 4096), ("bf16", "down", 64)],
    ),
    "fp8": (
        ("fp8_tensor", "fp8_block"),
        [("fp8_tensor", "up", 64), ("fp8_tensor", "up", 4096), ("fp8_block", "up", 64)],
    ),
    "mx": (
        ("mxfp8_e4m3", "mxfp4", "mxfp4_mxfp8"),
        [("mxfp8_e4m3", "up", 64), ("mxfp4", "up", 64), ("mxfp4_mxfp8", "up", 64)],
    ),
}
_REGRESSION_TOKENS = (16, 64, 256, 1024, 4096, 16384)


def _regression(dtype, proj, tokens):
    n, k = _REGRESSION_PROJ[proj]
    return dict(
        dtype=dtype,
        bm_name=proj,
        num_experts=128,
        topk=8,
        m=tokens,
        n=n,
        k=k,
        iterations=50,
    )


# decode_bias: the decode-range quick_benchmark shapes (<= 256 rows on the rank, plus
# _DECODE_BIAS_PLAN_FREE) of
# the decode dtypes, each without and with the fp32 [E, N] bias, at even M and
# through the fused_topk router.
_DECODE_BIAS_SHAPES = [
    s
    for s in _QUICK_BENCHMARK_SHAPES
    if sum(
        build_counts(
            s["m"],
            s.get("topk", 1),
            s.get("ep_size", 1),
            s.get("num_experts"),
            s.get("m_per_expert"),
        )
    )
    <= 256
]
# Over 256 rows at even M: the quick_benchmark shapes that plan-free decode takes with a
# bias, per dtype, as (num_experts, m, n, k).
_DECODE_BIAS_PLAN_FREE = {
    "bf16": [(384, 1, 5120, 576), (256, 256, 6144, 512)],
    "fp8_tensor": [(256, 64, 256, 2048)],
    "mxfp4": [(512, 1, 320, 2560), (256, 64, 256, 2048)],
}
DECODE_BIAS = [
    _perf(d, "decode_bias", **s) | extra | dict(bias=bias)
    for d in _DECODE_BIAS_DTYPES
    for s in _DECODE_BIAS_SHAPES
    + [
        s
        for s in _QUICK_BENCHMARK_SHAPES
        if (s.get("num_experts"), s["m"], s["n"], s["k"])
        in _DECODE_BIAS_PLAN_FREE.get(d, [])
    ]
    for extra in [{}] + ([] if "m_per_expert" in s else [dict(router="fused_topk")])
    for bias in (False, True)
]


# decode: the quick_benchmark shapes the decode gate can take (at most 128 rows, or at
# most 8 rows an expert), every dtype, at even M and through the fused_topk router.
def _decode_range(shape):
    counts = build_counts(
        shape["m"],
        shape.get("topk", 1),
        shape.get("ep_size", 1),
        shape.get("num_experts"),
        shape.get("m_per_expert"),
    )
    return sum(counts) <= max(128, 8 * len(counts))


DECODE = [
    _perf(d, "decode", **s) | extra
    for d in DTYPES
    for s in _QUICK_BENCHMARK_SHAPES
    if _decode_range(s)
    for extra in [{}] + ([] if "m_per_expert" in s else [dict(router="fused_topk")])
]


def regression_smoke_set(group):
    """The CASE_SETS name of a REGRESSION_GROUPS group's smoke rows."""
    return f"regression_smoke_{group}"


REGRESSION_FULL = [
    _regression(d, p, t)
    for dtypes, _ in REGRESSION_GROUPS.values()
    for d in dtypes
    for p in _REGRESSION_PROJ
    for t in _REGRESSION_TOKENS
]

CASE_SETS = {
    "smoke": SMOKE,
    "quick_benchmark": QUICK_BENCHMARK,
    "src0": SRC0,
    "src1": SRC1,
    "src2": SRC2,
    "src3": SRC3,
    "src4": SRC4,
    "src5": SRC5,
    "sanity": SANITY,
    "bias_sanity": BIAS_SANITY,
    "decode_bias": DECODE_BIAS,
    "decode": DECODE,
    "gate_up_sanity": GATE_UP_SANITY,
    "gate_up": GATE_UP,
    "regression_full": REGRESSION_FULL,
    # The moe_gemm.gate_up CI entry: the up projection's w13, fused and unfused rows.
    "regression_smoke_gate_up": [
        _regression(d, "up", 64) | {"gate_up": True} for d in GATE_UP_DTYPES
    ],
    "regression_full_gate_up": [
        _regression(d, "up", t) | {"gate_up": True}
        for d in GATE_UP_DTYPES
        for t in _REGRESSION_TOKENS
    ],
    **{
        regression_smoke_set(group): [_regression(*row) for row in smoke]
        for group, (_, smoke) in REGRESSION_GROUPS.items()
    },
}
