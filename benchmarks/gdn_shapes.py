# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Shape sets of the GDN model benchmark, by name.

  set      Hk  Hv          prefill B x S        decode B x T          gating
  tp4       4  12          1 x 4096             1, 64, 256 x 1        fused
  tp2       8  24          1 x 32768            10 x 4                fused
  qwen38    8  24          1 x 8192, 32768      2-20 x 1              fused
  qwen38-mtp 8 24          none                 2-32 x 4              fused
  fused    16  32/48/128   1-64 x 1-32768 (*)   1-1024 x 1 (*)        fused

(*) every power of two in the range.

tp4 and tp2 are Qwen3.8-Flash-Next on one card at TP4 and TP2. qwen38 and
qwen38-mtp are the batch sizes of its model profile (decode steps; MTP steps of
4 tokens per sequence), for the benchmark's "stream" op. fused is
benchmark_op_gdn.py's --sweep grid, which the op benchmark still keeps as its
own constants until it reads them here
(tests/gdn/test_gdn_shapes.py holds the two equal). K = V = 128 and conv width 4
throughout. Decode T > 1 is an MTP step of T tokens per sequence.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ShapeSet:
    name: str
    num_k_heads: int
    num_v_heads: tuple
    prefill_batch_sizes: tuple
    prefill_seq_lens: tuple
    decode_batch_sizes: tuple
    decode_tokens: tuple  # tokens per sequence: 1 = decode, > 1 = MTP
    gating: str  # "fused" or "precomputed"
    head_k_dim: int = 128
    head_v_dim: int = 128
    d_conv: int = 4


# 1, 2, 4, ..., 32768
_POW2 = tuple(1 << i for i in range(16))

SHAPE_SETS = {
    s.name: s
    for s in (
        ShapeSet("tp4", 4, (12,), (1,), (4096,), (1, 64, 256), (1,), "fused"),
        ShapeSet("tp2", 8, (24,), (1,), (32768,), (10,), (4,), "fused"),
        ShapeSet(
            "qwen38",
            8,
            (24,),
            (1,),
            (8192, 32768),
            (2, 3, 8, 13, 14, 16, 20),
            (1,),
            "fused",
        ),
        ShapeSet(
            "qwen38-mtp",
            8,
            (24,),
            (),
            (),
            (2, 4, 5, 12, 16, 19, 20, 22, 24, 28, 30, 32),
            (4,),
            "fused",
        ),
        # B 1-64, S 1-32768, decode B 1-1024.
        ShapeSet(
            "fused", 16, (32, 48, 128), _POW2[:7], _POW2, _POW2[:11], (1,), "fused"
        ),
    )
}
