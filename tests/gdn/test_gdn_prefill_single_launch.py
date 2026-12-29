# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The single-launch GDN prefill (csrc/gdn/xe_3/gdn_prefill_xe3.h).

The Xe3p adapter of chunk_gated_delta_rule alone picks the chunked prefill: the
kernel in csrc/gdn/kernels/gdn_attention/xe35_single_launch_prefill*.hpp where
that kernel covers the problem and the problem lies in a shape class where it
was measured faster, the two chunk launches otherwise. Tiny prefills take the
recurrent route first.

The path that ran is read from the profiled kernel names: the single-launch
kernel, the two chunk kernels, or the recurrent kernel of the tiny route.

ROUTES lists problems whose path is the adapter's choice, with the path it must
take and why. The other tests use problems the adapter sends to the single
launch, and so hold that kernel to the fp32 token recurrence of
reference_delta_rule.py, or such problems changed in one way the kernel does
not take, which must run the two launches and match the reference too.
"""

from __future__ import annotations

import os
from typing import Callable, NamedTuple

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from .reference_delta_rule import (
    exclusive_cumsum,
    gdn_gates,
    verify_delta_rule,
    verify_delta_rule_varlen,
)
from .test_gdn_prefill import _checkpoint_cu_starts, _known_max_seqlen, _state_ref_atol
from .test_gdn_prefill_exact_path import _rel_rmse
from ..utils import get_scope_params, get_test_scope
from deepklox import _C
from deepklox.gdn_interface import _prefill_backend, chunk_gated_delta_rule

pytestmark = pytest.mark.skipif(
    not hasattr(_C, "chunk_gated_delta_rule"),
    reason="chunk_gated_delta_rule needs a deepklox build with the gdn kernel group",
)

SINGLE, TWO, RECURRENT = "single launch", "two launches", "recurrent route"
HEAD = 128  # K = V, the only head size the single launch covers
# < 64, == 64, 65 (a one-token tail), empty, two whole chunks and a long
# sequence: a mean past the classes of short sequences carved out of the
# families (RAGGED), or past the shortest mean of every family that starts at
# a longer one (RAGGED_LONG).
RAGGED = [1, 63, 64, 65, 0, 128, 1700]
RAGGED_LONG = [1, 65, 0, 4100]
# A mean of at most kShortSeqTokens (256): at G = 3 in at most
# kL1ReadMaxRounds (4) rounds, prefill_l1_reads takes the instance that reads
# the initial state and v L1-only; in one round, a mean of at most
# kL1ReadOneRoundTokens (1024, ONE_ROUND).
SHORT = [1, 63, 64, 65, 0, 128, 256]
ONE_ROUND = [64, 1000, 1700, 1]
_LENS = {"ragged": RAGGED, "long": RAGGED_LONG, "short": SHORT}


def _units(batch: int, hk: int, hv: int) -> int:
    """Default (sequence, K head, group of V heads) units: three V heads a
    group at ratio 3, two otherwise."""
    kv = hv // hk
    return batch * hk * (kv // (3 if kv == 3 else 2))


def _select_g(batch: int, hk: int, hv: int, xe: int) -> int:
    """Effective V heads per work-group (select_heads_per_group in
    xe35_single_launch_prefill.hpp)."""
    kv = hv // hk
    g_def = 3 if kv == 3 else 2
    u_def = batch * hk * (kv // g_def)
    u_g1 = batch * hv
    if u_def < xe and u_g1 <= xe and 4 * u_g1 >= 3 * xe:
        return 1
    return g_def


def _fills(units: int, xe: int) -> bool:
    """A unit for every Xe-core, and units in at least three quarters of the
    rounds' Xe-core slots (default-G case of prefill_fills_device)."""
    return units >= xe and 4 * units >= 3 * xe * -(-units // xe)


def _fills_device(batch: int, hk: int, hv: int, xe: int) -> bool:
    """Whether ``batch`` sequences fill ``xe`` Xe-cores, including the single-
    wave G = 1 split (prefill_fills_device in xe35_single_launch_prefill.hpp)."""
    g = _select_g(batch, hk, hv, xe)
    units = batch * (hv // g)
    rounds = -(-units // xe)
    if g == 1 and rounds == 1:
        return 4 * units >= 3 * xe
    return units >= xe and 4 * units >= 3 * xe * rounds


class Route(NamedTuple):
    """A problem the single launch covers, and the path the adapter must take
    for it.

    ``lens`` may be a function of the device's Xe-core count, for rows sized
    against it. A unit is a (sequence, K head, group of V heads): three V
    heads a group at V/K ratio 3, two otherwise."""

    name: str  # the test id
    hk: int  # K heads
    kv: int  # V heads per K head
    lens: list[int] | Callable[[int], list[int]]  # tokens per sequence
    path: str  # SINGLE or TWO
    reason: str  # why, in plain words
    state: torch.dtype = torch.float32
    initial_state: str = "batch"  # an _initial_state kind
    gating: str = "fused"  # "fused" or "precomputed"
    # Pass cu_seqlens_cpu, so the op knows the longest sequence when no
    # sequence is empty.
    host_offsets: bool = False


def _seqs_filling(xe: int, hk: int, kv: int, at_least: int = 1) -> int:
    """The fewest sequences, at least ``at_least``, whose units fill the
    device."""
    n = at_least
    while not _fills(_units(n, hk, hk * kv), xe):
        n += 1
    return n


def _seqs(length: int, hk: int, kv: int, at_least: int = 1):
    """``lens`` for a Route: the fewest sequences of ``length`` tokens, at least
    ``at_least``, that fill the device."""
    return lambda xe: [length] * _seqs_filling(xe, hk, kv, at_least)


def _few(length: int):
    """``lens`` for a Route at Hk 8, ratio 4: two sequences of ``length``
    tokens (few_seqs of the bf16 fused family). Skips where they do not fill
    the device or form a partial G = 1 wave past kG1PartWaveMaxTokens."""

    def lens(xe: int) -> list[int]:
        if not _fills_device(2, 8, 32, xe):
            pytest.skip(f"2 sequences do not fill {xe} Xe-cores")
        if (
            _select_g(2, 8, 32, xe) == 1
            and 2 * 32 < xe
            and length > G1_PART_WAVE_MAX_TOKENS
        ):
            pytest.skip(f"2 sequences are a partial G = 1 wave on {xe} Xe-cores")
        return [length] * 2

    return lens


def _one_seq(xe: int) -> list[int]:
    """One sequence at Hk 8, ratio 4 that fills the device (G = 1 included)
    and is within every G = 1 cap, so only min_seqs keeps it off the single
    launch."""
    if not _fills_device(1, 8, 32, xe):
        pytest.skip(f"1 sequence does not fill {xe} Xe-cores")
    return [1024]


def _one_long(length: int):
    """``lens`` for a Route at Hk 16, ratio 2: one sequence of ``length``
    tokens. Skips where it does not fill the device or forms a partial G = 1
    wave past kG1PartWaveMaxTokens."""

    def lens(xe: int) -> list[int]:
        if not _fills_device(1, 16, 32, xe):
            pytest.skip(f"1 sequence does not fill {xe} Xe-cores")
        if (
            _select_g(1, 16, 32, xe) == 1
            and 32 < xe
            and length > G1_PART_WAVE_MAX_TOKENS
        ):
            pytest.skip(f"1 sequence is a partial G = 1 wave on {xe} Xe-cores")
        return [length]

    return lens


def _part_wave(length: int, seqs: int = 1):
    """``lens`` for a Route at Hk 8, ratio 3: ``seqs`` sequences of ``length``
    tokens. Skips where they are not a partial G = 1 wave."""

    def lens(xe: int) -> list[int]:
        if _select_g(seqs, 8, 24, xe) != 1 or 24 * seqs >= xe:
            pytest.skip(f"Hk 8, ratio 3 is not a partial G = 1 wave on {xe} Xe-cores")
        return [length] * seqs

    return lens


# max_very_short_rounds and max_short_rounds of the bf16 Hk 8, ratio 3
# families (kAutoFamilies).
VERY_SHORT_MAX_ROUNDS, SHORT_MAX_ROUNDS = 3, 8
# kG1PartWaveMaxTokens.
G1_PART_WAVE_MAX_TOKENS = 1536
SHORT_SEQ_TOKENS, MAX_SHORT_SEQS = 256, 64  # kShortSeqTokens, kMaxShortSeqs


def _in_rounds(length: int, rounds: int, past_edge: bool = False):
    """``lens`` for a Route at Hk 8, ratio 3: the most sequences of ``length``
    tokens whose units fit in ``rounds`` rounds of the device's Xe-cores, or
    one more. Skips where that is more than the kMaxShortSeqs short sequences
    the rule takes, a cap the row does not test."""

    def lens(xe: int) -> list[int]:
        n = rounds * xe // _units(1, 8, 24) + past_edge
        if length < SHORT_SEQ_TOKENS and n > MAX_SHORT_SEQS:
            pytest.skip(f"{n} short sequences pass kMaxShortSeqs on {xe} Xe-cores")
        return [length] * n

    return lens


def _very_short(length: int, past_edge: bool = False):
    return _in_rounds(length, VERY_SHORT_MAX_ROUNDS, past_edge)


# The routing policy (prefill_pays_off in xe35_single_launch_prefill.hpp), one
# row per rule cell: every measured family the single launch takes, every
# class carved out of them and the unmeasured families, which keep the two
# launches. The ratio-8 cap on very large calls has no row, its calls are
# too large for the reference:
# test_single_launch_wide_ratio_large_call_route checks its path. To change
# the policy, change or add rows here; add a row's name to CI_ROUTES to run it
# in CI too.
# fmt: off
ROUTES = [
    # The measured families: (state dtype, K heads, V/K ratio, gating).
    Route("fp32-hk16-kv2", 16, 2, _seqs(256, 16, 2), SINGLE,
          "fp32 state, Hk 16, ratio 2, fused gating"),
    Route("fp32-hk16-kv3", 16, 3, _seqs(256, 16, 3), SINGLE,
          "fp32 state, Hk 16, ratio 3, fused gating"),
    Route("fp32-hk16-kv8", 16, 8, _seqs(256, 16, 8), SINGLE,
          "fp32 state, Hk 16, ratio 8, fused gating"),
    Route("fp32-hk16-kv2-precomputed", 16, 2, _seqs(256, 16, 2), SINGLE,
          "fp32 state, Hk 16, ratio 2, precomputed gates", gating="precomputed"),
    Route("fp32-hk16-kv3-precomputed", 16, 3, _seqs(256, 16, 3), SINGLE,
          "fp32 state, Hk 16, ratio 3, precomputed gates", gating="precomputed"),
    Route("fp32-hk16-kv8-precomputed", 16, 8, _seqs(256, 16, 8), SINGLE,
          "fp32 state, Hk 16, ratio 8, precomputed gates", gating="precomputed"),
    Route("fp32-hk8-kv2-precomputed", 8, 2, _seqs(1024, 8, 2), SINGLE,
          "fp32 state, Hk 8, ratio 2, precomputed gates on long enough sequences",
          gating="precomputed"),
    Route("fp32-hk8-kv3-precomputed", 8, 3, _seqs(64, 8, 3), SINGLE,
          "fp32 state, Hk 8, ratio 3, precomputed gates",
          gating="precomputed"),
    Route("fp32-hk8-kv3-fused", 8, 3, _seqs(64, 8, 3), SINGLE,
          "fp32 state, Hk 8, ratio 3, fused gating"),
    Route("fp32-hk8-kv4-precomputed", 8, 4, _seqs(1024, 8, 4), SINGLE,
          "fp32 state, Hk 8, ratio 4, precomputed gates on long enough sequences",
          gating="precomputed"),
    Route("bf16-hk16-kv2", 16, 2, _seqs(256, 16, 2), SINGLE,
          "bf16 state, Hk 16, ratio 2, fused gating", torch.bfloat16),
    Route("bf16-hk16-kv3", 16, 3, _seqs(256, 16, 3), SINGLE,
          "bf16 state, Hk 16, ratio 3, fused gating", torch.bfloat16, "indices"),
    Route("bf16-hk16-kv2-precomputed", 16, 2, _seqs(256, 16, 2), SINGLE,
          "bf16 state, Hk 16, ratio 2, precomputed gates", torch.bfloat16,
          gating="precomputed"),
    Route("bf16-hk16-kv2-precomputed-one-seq-at-cap", 16, 2, _one_long(8192),
          SINGLE, "bf16 state, Hk 16, ratio 2, precomputed gates: 1 sequence at "
          "the 8192-token cap", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk16-kv2-precomputed-one-seq-long", 16, 2, _one_long(16384),
          TWO, "bf16 state, Hk 16, ratio 2, precomputed gates: 1 sequence past "
          "a mean of 8192", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk16-kv3-precomputed", 16, 3, _seqs(256, 16, 3), SINGLE,
          "bf16 state, Hk 16, ratio 3, precomputed gates", torch.bfloat16,
          gating="precomputed"),
    Route("bf16-hk8-kv3-precomputed", 8, 3, _seqs(64, 8, 3), SINGLE,
          "bf16 state, Hk 8, ratio 3, precomputed gates from one chunk on",
          torch.bfloat16, gating="precomputed"),
    Route("bf16-hk8-kv3-fused", 8, 3, _seqs(128, 8, 3), SINGLE,
          "bf16 state, Hk 8, ratio 3, fused gating", torch.bfloat16),
    Route("bf16-hk8-kv3-shortest", 8, 3, _seqs(64, 8, 3), SINGLE,
          "bf16 state, Hk 8, ratio 3, at the shortest mean measured",
          torch.bfloat16),
    Route("bf16-hk16-kv8", 16, 8, _seqs(768, 16, 8), SINGLE,
          "bf16 state, Hk 16, ratio 8, fused gating, at the 768-token mean cap",
          torch.bfloat16),
    Route("bf16-hk16-kv8-long", 16, 8, _seqs(769, 16, 8), TWO,
          "bf16 state, Hk 16, ratio 8: a mean past 768 tokens", torch.bfloat16),
    Route("bf16-hk16-kv8-precomputed", 16, 8, _seqs(768, 16, 8), SINGLE,
          "bf16 state, Hk 16, ratio 8, precomputed gates, at the 768-token "
          "mean cap", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk16-kv8-precomputed-long", 16, 8, _seqs(769, 16, 8), TWO,
          "bf16 state, Hk 16, ratio 8, precomputed gates: a mean past 768 "
          "tokens", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk16-kv8-precomputed-many-long", 16, 8, [385] * 9, TWO,
          "bf16 state, Hk 16, ratio 8, precomputed gates: many sequences past "
          "a mean of 384", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk16-kv8-few-at-cap", 16, 8, [768] * 8, SINGLE,
          "bf16 state, Hk 16, ratio 8: few sequences at the 768-token mean cap",
          torch.bfloat16),
    Route("bf16-hk16-kv8-many", 16, 8, [384] * 9, SINGLE,
          "bf16 state, Hk 16, ratio 8: many sequences up to a mean of 384",
          torch.bfloat16),
    Route("bf16-hk16-kv8-many-long", 16, 8, [385] * 9, TWO,
          "bf16 state, Hk 16, ratio 8: many sequences past a mean of 384",
          torch.bfloat16),
    Route("fp32-hk16-kv8-many-long", 16, 8, [385] * 9, SINGLE,
          "fp32 state, Hk 16, ratio 8: many sequences past a mean of 384"),
    Route("bf16-hk8-kv4-precomputed", 8, 4, _seqs(64, 8, 4), SINGLE,
          "bf16 state, Hk 8, ratio 4, precomputed gates from one chunk on",
          torch.bfloat16, gating="precomputed"),
    Route("precomputed-one-chunk", 8, 4, _seqs(64, 8, 4), SINGLE,
          "precomputed gates at ratio 4 from one chunk on", gating="precomputed"),
    Route("bf16-hk8-kv4-fused", 8, 4, _seqs(1024, 8, 4, at_least=2), SINGLE,
          "bf16 state, Hk 8, ratio 4, fused gating on long enough sequences",
          torch.bfloat16),
    Route("bf16-hk8-kv4-fused-one-seq", 8, 4, _one_seq, TWO,
          "bf16 state, Hk 8, ratio 4, fused gating: 1 sequence, below min_seqs",
          torch.bfloat16),
    Route("bf16-hk8-kv4-fused-few-at-cap", 8, 4, _few(8192), SINGLE,
          "bf16 state, Hk 8, ratio 4, fused gating: 2 sequences at the 8192-token cap",
          torch.bfloat16),
    Route("bf16-hk8-kv4-fused-few-long", 8, 4, _few(8193), TWO,
          "bf16 state, Hk 8, ratio 4, fused gating: 2 sequences past a mean of 8192",
          torch.bfloat16),
    Route("bf16-hk8-kv4-fused-long", 8, 4, _seqs(8193, 8, 4, at_least=3), SINGLE,
          "bf16 state, Hk 8, ratio 4, fused gating: 3 sequences past a mean of 8192",
          torch.bfloat16),
    Route("hk4-hv12-pool", 4, 3, _seqs(256, 4, 3), SINGLE,
          "vLLM's Qwen heads (Hk 4, ratio 3), fp32 state, fused gating",
          initial_state="indices"),
    Route("bf16-hk4-kv3", 4, 3, _seqs(256, 4, 3), SINGLE,
          "bf16 state, Hk 4, ratio 3, fused gating", torch.bfloat16),
    # The fill rule, inside a family.
    Route("fewer-units-than-xe-cores", 4, 3,
          lambda xe: (
              pytest.skip(f"one sequence at Hk 4, ratio 3 fills {xe} Xe-cores")
              if _fills_device(1, 4, 12, xe)
              else [300]
          ),
          TWO, "one sequence: fewer units than Xe-cores even under G = 1"),
    Route("single-sequence-g1", 16, 2, [300], SINGLE,
          "one sequence at Hk 16, ratio 2 fills one wave with G = 1"),
    Route("single-sequence-g1-bf16", 16, 2, [300], SINGLE,
          "one sequence at Hk 16, ratio 2, bf16 state, fills one wave with G = 1",
          torch.bfloat16),
    Route("g1-hk8-kv2-precomputed", 8, 2, [1024, 1024], SINGLE,
          "two sequences at Hk 8, ratio 2, precomputed gates, G = 1",
          gating="precomputed"),
    Route("g1-hk8-kv3-part-wave-edge", 8, 3, [1536], SINGLE,
          "partial-wave G = 1 at Hk 8, ratio 3, at kG1PartWaveMaxTokens"),
    Route("g1-bf16-hk8-kv3-part-wave", 8, 3, [512], SINGLE,
          "partial-wave G = 1 at Hk 8, ratio 3, bf16 state, fused gating",
          torch.bfloat16),
    Route("g1-hk8-kv3-precomputed", 8, 3, [512], SINGLE,
          "partial-wave G = 1 at Hk 8, ratio 3, precomputed gates",
          gating="precomputed"),
    Route("g1-bf16-hk8-kv3-precomputed", 8, 3, [512], SINGLE,
          "partial-wave G = 1 at Hk 8, ratio 3, bf16 state, precomputed gates",
          torch.bfloat16, gating="precomputed"),
    Route("g1-hk8-kv3-part-wave-cap", 8, 3, _part_wave(1537),
          TWO, "partial-wave G = 1 at Hk 8, ratio 3, past kG1PartWaveMaxTokens"),
    Route("g1-hk8-kv3-precomputed-part-wave-edge", 8, 3, _part_wave(8192),
          SINGLE, "partial-wave G = 1 at Hk 8, ratio 3, precomputed gates, at "
          "the family's g1_part_wave_max_tokens", gating="precomputed"),
    Route("g1-hk8-kv3-precomputed-part-wave-cap", 8, 3, _part_wave(8193),
          TWO, "partial-wave G = 1 at Hk 8, ratio 3, precomputed gates, past "
          "the family's g1_part_wave_max_tokens", gating="precomputed"),
    Route("g1-hk8-kv3-precomputed-part-wave-two-seqs", 8, 3,
          _part_wave(4096, 2), TWO, "partial-wave G = 1 at Hk 8, ratio 3, "
          "precomputed gates, two sequences keep kG1PartWaveMaxTokens",
          gating="precomputed"),
    Route("g1-bf16-hk8-kv3-precomputed-part-wave-cap", 8, 3, _part_wave(1537),
          TWO, "partial-wave G = 1 at Hk 8, ratio 3, bf16 state, precomputed "
          "gates, past kG1PartWaveMaxTokens", torch.bfloat16,
          gating="precomputed"),
    Route("g1-hk4-kv3-part-wave", 4, 3, [256, 256], SINGLE,
          "partial-wave G = 1 at Hk 4, ratio 3, fp32 state"),
    Route("g1-bf16-hk4-kv3-part-wave", 4, 3, [256, 256], SINGLE,
          "partial-wave G = 1 at Hk 4, ratio 3, bf16 state", torch.bfloat16),
    Route("g1-hk8-kv4-precomputed", 8, 4, [1024], SINGLE,
          "wide-ratio G = 1 at Hk 8, ratio 4, within kG1WideRatioMaxTokens",
          gating="precomputed"),
    Route("g1-hk8-kv4-precomputed-cap", 8, 4,
          lambda xe: (
              [8193]
              if _select_g(1, 8, 32, xe) == 1
              else pytest.skip(
                  f"Hk 8, ratio 4 does not select G = 1 on {xe} Xe-cores"
              )
          ),
          TWO, "wide-ratio G = 1 at Hk 8, ratio 4, past kG1WideRatioMaxTokens",
          gating="precomputed"),
    Route("g1-bf16-hk8-kv4-precomputed", 8, 4, [1024], SINGLE,
          "wide-ratio G = 1 at Hk 8, ratio 4, bf16 state, within "
          "kG1WideRatioMaxTokens", torch.bfloat16, gating="precomputed"),
    Route("g1-bf16-hk8-kv4-precomputed-cap", 8, 4,
          lambda xe: (
              [8193]
              if _select_g(1, 8, 32, xe) == 1
              else pytest.skip(
                  f"Hk 8, ratio 4 does not select G = 1 on {xe} Xe-cores"
              )
          ),
          TWO, "wide-ratio G = 1 at Hk 8, ratio 4, bf16 state, past "
          "kG1WideRatioMaxTokens", torch.bfloat16, gating="precomputed"),
    Route("one-sequence-past-a-round", 8, 3,
          lambda xe: [1024] * (xe // 8 + 1), TWO,
          "one sequence past a full round leaves most of the second round empty",
          gating="precomputed"),
    # The classes carved out of the families.
    Route("no-initial-state", 16, 2, _seqs(256, 16, 2), TWO,
          "no initial state: every measured call started from one",
          initial_state="none"),
    Route("precomputed-short", 8, 4, _seqs(63, 8, 4), TWO,
          "precomputed gates at ratio 4 on sequences shorter than one chunk",
          gating="precomputed"),
    Route("precomputed-short-kv2", 8, 2, _seqs(1023, 8, 2), TWO,
          "precomputed gates at ratio 2 on sequences shorter than measured",
          gating="precomputed"),
    Route("bf16-fused-short", 8, 3, _seqs(63, 8, 3), TWO,
          "a bf16 state, fused gating, one token short of the shortest mean measured",
          torch.bfloat16),
    Route("fp32-hk8-kv3-short-band", 8, 3, _seqs(64, 8, 3, at_least=17), TWO,
          "an fp32 state with many short-to-medium sequences"),
    Route("bf16-precomputed-short", 8, 4, _seqs(63, 8, 4), TWO,
          "a bf16 state, precomputed gates on sequences shorter than one chunk",
          torch.bfloat16, gating="precomputed"),
    Route("bf16-precomputed-short-kv3", 8, 3, _seqs(63, 8, 3), TWO,
          "a bf16 state at ratio 3, precomputed gates on sequences shorter than "
          "one chunk", torch.bfloat16, gating="precomputed"),
    Route("fp32-hk8-kv3-short-band-low-edge", 8, 3, _seqs(32, 8, 3, at_least=17),
          SINGLE, "an fp32 state with many sequences at the short band's low edge"),
    Route("bf16-hk8-very-short-edge", 8, 3, _very_short(65), SINGLE,
          "a bf16 state at Hk 8 with as many rounds of very short sequences as "
          "still won", torch.bfloat16),
    Route("bf16-hk8-very-short", 8, 3, _very_short(65, True), TWO,
          "a bf16 state at Hk 8 with many very short sequences", torch.bfloat16),
    Route("bf16-hk8-one-chunk-edge", 8, 3, _very_short(64), SINGLE,
          "a bf16 state at Hk 8 with one-chunk sequences in as many rounds as "
          "the very-short bound allows", torch.bfloat16),
    Route("bf16-hk8-precomputed-one-chunk-edge", 8, 3, _very_short(64), SINGLE,
          "a bf16 state at Hk 8, precomputed gates, with one-chunk sequences in "
          "as many rounds as the very-short bound allows", torch.bfloat16,
          gating="precomputed"),
    Route("bf16-hk8-precomputed-one-chunk", 8, 3, _very_short(64, True), TWO,
          "a bf16 state at Hk 8, precomputed gates, with many one-chunk sequences",
          torch.bfloat16, gating="precomputed"),
    Route("bf16-hk8-very-short-127", 8, 3, _very_short(127, True), TWO,
          "a bf16 state at Hk 8 with many very short sequences, at the edge",
          torch.bfloat16),
    Route("bf16-hk8-very-short-128", 8, 3, _very_short(128, True), SINGLE,
          "a bf16 state at Hk 8 with many sequences that are not very short",
          torch.bfloat16),
    Route("bf16-hk8-short-rounds-edge", 8, 3, _in_rounds(128, SHORT_MAX_ROUNDS),
          SINGLE, "a bf16 state at Hk 8 with as many rounds of short sequences "
          "as still won", torch.bfloat16),
    Route("bf16-hk8-short-rounds", 8, 3, _in_rounds(128, SHORT_MAX_ROUNDS, True),
          TWO, "a bf16 state at Hk 8 with many short sequences", torch.bfloat16),
    Route("bf16-hk8-short-rounds-255", 8, 3,
          _in_rounds(255, SHORT_MAX_ROUNDS, True), TWO,
          "a bf16 state at Hk 8 with many short sequences, at the edge",
          torch.bfloat16),
    Route("bf16-hk8-short-rounds-256", 8, 3,
          _in_rounds(256, SHORT_MAX_ROUNDS, True), SINGLE,
          "a bf16 state at Hk 8 with many sequences that are not short",
          torch.bfloat16),
    Route("bf16-hk8-short-rounds-precomputed", 8, 3,
          _in_rounds(128, SHORT_MAX_ROUNDS, True), TWO,
          "a bf16 state at Hk 8, precomputed gates, many short sequences",
          torch.bfloat16, gating="precomputed"),
    Route("bf16-hk8-very-short-precomputed-edge", 8, 3, _very_short(65), SINGLE,
          "a bf16 state at Hk 8, precomputed gates, as many rounds of very short "
          "sequences as still won", torch.bfloat16, gating="precomputed"),
    Route("bf16-hk8-very-short-precomputed", 8, 3, _very_short(65, True), TWO,
          "a bf16 state at Hk 8, precomputed gates, many very short sequences",
          torch.bfloat16, gating="precomputed"),
    Route("bf16-kv4-fused-short-edge", 8, 4, _seqs(1023, 8, 4, 2), TWO,
          "a bf16 state at ratio 4, fused gating, one token short of the "
          "shortest mean measured", torch.bfloat16),
    Route("many-short-sequences-edge", 16, 2, [32] * 64, SINGLE,
          "as many short sequences as were measured"),
    Route("many-short-sequences", 16, 2, [32] * 65, TWO,
          "more short sequences than were measured"),
    Route("many-sequences-of-255", 16, 2, [255] * 65, TWO,
          "more short sequences than were measured, at the short edge",
          torch.bfloat16),
    Route("many-sequences-of-256", 16, 2, [256] * 65, SINGLE,
          "many sequences that are not short", torch.bfloat16),
    Route("fp32-short-band-edge", 16, 3, [64] * 16, SINGLE,
          "an fp32 state with as few short-to-medium sequences as still won"),
    Route("fp32-short-band", 16, 3, _seqs(64, 16, 3, at_least=17), TWO,
          "an fp32 state with many short-to-medium sequences"),
    Route("fp32-short-band-255", 16, 3, [255] * 17, TWO,
          "an fp32 state with many short-to-medium sequences, at the short edge"),
    Route("fp32-short-band-256", 16, 3, [256] * 17, SINGLE,
          "an fp32 state with many sequences that are not short"),
    Route("bf16-short-band", 16, 3, _seqs(65, 16, 3, at_least=17), SINGLE,
          "a bf16 state with many short-to-medium sequences", torch.bfloat16),
    Route("bf16-one-chunk-many", 16, 3, [64] * 16, SINGLE,
          "a bf16 state at ratio 3 with many sequences of one chunk", torch.bfloat16),
    Route("bf16-sub-chunk-many", 16, 3, [16] * 64, SINGLE,
          "a bf16 state at ratio 3 with as many sequences shorter than one chunk "
          "as were measured", torch.bfloat16),
    Route("bf16-one-chunk-many-kv2", 16, 2, [64] * 16, SINGLE,
          "a bf16 state with many one-chunk sequences at ratio 2", torch.bfloat16),
    Route("bf16-one-chunk-many-hk4", 4, 3, _seqs(64, 4, 3, at_least=16), SINGLE,
          "a bf16 state at ratio 3 with many one-chunk sequences on 4 K heads",
          torch.bfloat16),
    # Uneven lengths: the longest sequence against the mean, where the host
    # offsets give it, which they do only when no sequence is empty.
    Route("uneven-two-sequences", 16, 2, [2048, 64], TWO,
          "two sequences, the longest far longer than the mean",
          host_offsets=True),
    Route("uneven-lengths", 16, 2, [2048, 64, 64, 64], TWO,
          "a longest sequence far longer than the mean", host_offsets=True),
    Route("uneven-lengths-edge", 16, 2, [768, 768, 576, 192], SINGLE,
          "a longest sequence a third longer than the mean", host_offsets=True),
    Route("uneven-lengths-past-edge", 16, 2, [769, 767, 576, 192], TWO,
          "a longest sequence more than a third longer than the mean",
          host_offsets=True),
    Route("uneven-lengths-unknown", 16, 2, [2048, 64, 64, 64], SINGLE,
          "no host offsets: the mean length decides"),
    Route("uneven-lengths-empty", 16, 2, [2048, 0, 0, 0], SINGLE,
          "an empty sequence: the op passes no longest sequence even with host "
          "offsets, so the mean length decides", host_offsets=True),
    Route("uneven-lengths-empty-unknown", 16, 2, [2048, 0, 0, 0], SINGLE,
          "empty sequences, no host offsets: the mean length decides"),
    Route("equal-lengths-host-offsets", 16, 2, _seqs(256, 16, 2), SINGLE,
          "equal lengths with the host offsets", host_offsets=True),
    # Unmeasured families.
    Route("fp32-hk16-kv4", 16, 4, _seqs(256, 16, 4), TWO,
          "fp32 state, Hk 16, ratio 4, fused gating: measured at one shape only"),
    Route("fp32-hk4-kv2", 4, 2, _seqs(256, 4, 2), TWO,
          "fp32 state, Hk 4, ratio 2, fused gating: not measured"),
]
# fmt: on
CI_ROUTES = [
    "fp32-hk16-kv2",
    "fp32-hk16-kv8",
    "fp32-hk16-kv3-precomputed",
    "bf16-hk16-kv8-precomputed",
    "bf16-hk16-kv2-precomputed-one-seq-at-cap",
    "bf16-hk16-kv2-precomputed-one-seq-long",
    "fp32-hk8-kv3-precomputed",
    "g1-hk8-kv3-precomputed-part-wave-edge",
    "g1-hk8-kv3-precomputed-part-wave-two-seqs",
    "g1-bf16-hk8-kv3-precomputed-part-wave-cap",
    "fp32-hk8-kv3-fused",
    "bf16-hk8-kv3-fused",
    "bf16-hk8-very-short",
    "bf16-hk16-kv3",
    "bf16-hk8-kv4-fused",
    "bf16-hk8-kv4-fused-few-long",
    "bf16-hk8-kv4-fused-one-seq",
    "bf16-one-chunk-many",
    "bf16-hk8-one-chunk-edge",
    "bf16-hk8-precomputed-one-chunk-edge",
    "fewer-units-than-xe-cores",
    "single-sequence-g1",
    "single-sequence-g1-bf16",
    "g1-hk8-kv2-precomputed",
    "g1-hk8-kv3-part-wave-edge",
    "g1-bf16-hk8-kv3-part-wave",
    "g1-hk8-kv3-precomputed",
    "g1-bf16-hk8-kv3-precomputed",
    "g1-hk8-kv3-part-wave-cap",
    "g1-hk4-kv3-part-wave",
    "g1-bf16-hk4-kv3-part-wave",
    "g1-hk8-kv4-precomputed",
    "g1-bf16-hk8-kv4-precomputed",
    "no-initial-state",
    "fp32-short-band",
    "hk4-hv12-pool",
    "uneven-two-sequences",
    "equal-lengths-host-offsets",
]
# Problems the adapter sends to the single launch, (K heads, V heads, gating,
# lengths): V/K ratios 2, 3, 4 and 8, in families of kAutoFamilies, each with
# an initial state and filled to a unit for every Xe-core by _filled. A call
# without an initial state runs the two launches (ROUTES: no-initial-state).
ROUTED = [
    (16, 32, "fused", "ragged"),
    (16, 48, "fused", "ragged"),
    (16, 128, "fused", "ragged"),
    (4, 12, "fused", "ragged"),
    (8, 24, "fused", "ragged"),
    (16, 32, "fused", "long"),
    (16, 32, "precomputed", "ragged"),
    (16, 48, "precomputed", "ragged"),
    (16, 128, "precomputed", "ragged"),
    (8, 16, "precomputed", "long"),
    (8, 24, "precomputed", "long"),
    (8, 32, "precomputed", "long"),
]
_ROUTES = {r.name: r for r in ROUTES}
assert len(_ROUTES) == len(ROUTES), "two ROUTES rows share a name"

# ROUTES rows that launch_mode forces both ways: auto takes the single launch
# on the first two and the two launches on the rest (the fill rule, no initial
# state, an unmeasured family, and a bf16 state outside the measured classes).
FORCED_ROUTES = [
    "fp32-hk16-kv2",
    "bf16-hk16-kv3",
    "fewer-units-than-xe-cores",
    "no-initial-state",
    "fp32-hk16-kv4",
    "bf16-precomputed-short",
]

FULL_SCOPE_PARAMS = {
    "test_single_launch_auto_route": {"route": list(_ROUTES)},
    "test_single_launch_matches_reference": {
        "hk, hv, gating, lens": ROUTED,
        "initial_state": ["batch", "indices", "in_place"],
    },
    "test_single_launch_options": {
        "hk, hv": [(16, 32), (16, 48), (16, 128), (4, 12)],
        "case": ["pool_indices", "prenormalized_negative_scale"],
    },
    "test_single_launch_negative_scale_in_kernel_norm": {
        "hk, hv": [(16, 32), (16, 48), (16, 128), (4, 12)]
    },
    "test_single_launch_bf16_state": {
        # The bf16 families at ratios 2, 3, 4 (Hk 8) and 8 (Hk 16), then Hk 16
        # at ratio 4, which keeps the two launches.
        "hk, hv, gating, initial_state": [
            (hk, hv, gating, initial_state)
            for hk, hv, gating in [
                (16, 32, "fused"),
                (16, 48, "fused"),
                (4, 12, "fused"),
                (8, 24, "fused"),
                (8, 24, "precomputed"),
                (8, 32, "fused"),
                (8, 32, "precomputed"),
                (16, 128, "fused"),
                (16, 32, "precomputed"),
                (16, 48, "precomputed"),
                (16, 128, "precomputed"),
                (16, 64, "fused"),
            ]
            for initial_state in ["batch", "indices", "in_place"]
        ],
    },
    "test_single_launch_initial_state_other_stride": {
        "kv": [2, 3, 4, 8],
        "state_dtype": [torch.float32, torch.bfloat16],
    },
    "test_single_launch_falls_through": {
        "case": [
            "half_line_stride",
            "kv_5",
            "state_stride_zero",
            "head_64",
            "kv_1",
        ],
    },
    "test_single_launch_repeats_bit_identical": {
        "hk, hv, state_dtype": [
            (16, 48, torch.float32),
            (16, 128, torch.float32),
            (16, 32, torch.bfloat16),
            (16, 48, torch.bfloat16),
        ],
    },
    # Chunk decays of 126 nats (factored masks, at their limit), 189 (per-element
    # masks; the factored form would overflow there), 378 and 1134; hv 48 =
    # three chains, 32 = two, 12 = one (Hk 4, two sequences).
    "test_single_launch_steep_decay": {
        "log_decay": [2.0, 3.0, 6.0, 18.0],
        "hv": [48, 32, 12],
    },
    "test_single_launch_factored_mask_extremes": {
        "case": [
            "huge_scale",
            "huge_scale_raw",
            "huge_rows",
            "one_huge_row",
            "huge_first_decay",
            "pivot_tie",
            "prefix_round",
            "prefix_rise",
            "scan_rise",
            "scale_in_range",
            "tiny_beta",
        ],
        "hv": [48, 32, 12],
    },
    "test_single_launch_checkpoints": {
        "hk, hv, gating, lens, state_dtype, every": [
            (hk, hv, gating, lens, state_dtype, every)
            for hk, hv, gating, lens in [
                (16, 32, "fused", "ragged"),
                (16, 48, "fused", "ragged"),
                (16, 128, "fused", "ragged"),
                (4, 12, "fused", "ragged"),
                (4, 12, "fused", "g1"),
                (8, 24, "fused", "ragged"),
                (8, 32, "precomputed", "long"),
                (8, 32, "fused", "long"),
                (16, 48, "precomputed", "ragged"),
                (16, 48, "fused", "short"),
                (8, 24, "precomputed", "short"),
                (4, 12, "fused", "short"),
            ]
            for state_dtype in [torch.float32, torch.bfloat16]
            for every in [64, 192]
        ],
    },
    "test_single_launch_checkpoint_row_bounds": {
        "case": [
            "negative-start",
            "fewer-rows",
            "no-rows",
            "short-buffer",
            "decreasing-starts",
        ],
    },
    "test_launch_mode_forces_the_path": {
        "route": FORCED_ROUTES,
        "launch_mode": ["single", "two"],
    },
    "test_launch_mode_single_rejects_uncovered": {
        "case": ["kv_5", "head_64", "state_other_stride"],
    },
    # Ratios 2 and 8 run the single launch's bf16-row instance; ratio 3 and
    # rows off a 64 B line run launch 2's.
    "test_single_launch_bf16_checkpoint_rows": {
        "hk, hv, off_line": [
            (16, 32, False),
            (16, 128, False),
            (8, 24, False),
            (16, 32, True),
        ],
    },
}
CI_SCOPE_PARAMS = {
    "test_single_launch_auto_route": {"route": CI_ROUTES},
    "test_single_launch_matches_reference": {
        "hk, hv, gating, lens": [
            (16, 32, "fused", "ragged"),
            (16, 48, "precomputed", "ragged"),
            (4, 12, "fused", "ragged"),
            (8, 24, "fused", "ragged"),
            (8, 24, "precomputed", "long"),
        ],
        "initial_state": ["batch", "indices"],
    },
    "test_single_launch_options": {"hk, hv": [(16, 48), (4, 12)]},
    "test_single_launch_negative_scale_in_kernel_norm": {"hk, hv": [(16, 48)]},
    # Routed (ratios 2 and 3, ratio 4 at Hk 8, ratio 8 at Hk 16): each gating
    # and initial-state form; Hk 16 at ratio 4 runs the two launches.
    "test_single_launch_bf16_state": {
        "hk, hv, gating, initial_state": [
            (16, 32, "fused", "batch"),
            (16, 48, "fused", "indices"),
            (16, 32, "fused", "in_place"),
            (8, 24, "precomputed", "batch"),
            (8, 32, "precomputed", "indices"),
            (8, 32, "fused", "batch"),
            (4, 12, "fused", "indices"),
            (8, 24, "fused", "batch"),
            (16, 64, "fused", "batch"),
            (16, 128, "fused", "in_place"),
        ],
    },
    "test_single_launch_initial_state_other_stride": {"kv": [8]},
    "test_single_launch_falls_through": {
        "case": ["half_line_stride", "kv_5", "state_stride_zero"],
    },
    "test_single_launch_repeats_bit_identical": {
        "hk, hv, state_dtype": [
            (16, 48, torch.float32),
            (16, 32, torch.bfloat16),
        ],
    },
    "test_single_launch_steep_decay": {"log_decay": [2.0, 6.0], "hv": [48, 32, 12]},
    "test_single_launch_factored_mask_extremes": {
        "case": [
            "huge_scale",
            "huge_scale_raw",
            "huge_rows",
            "one_huge_row",
            "huge_first_decay",
            "pivot_tie",
            "prefix_round",
            "prefix_rise",
            "scan_rise",
            "scale_in_range",
            "tiny_beta",
        ],
        "hv": [32, 12],
    },
    # Each checkpoint instance (G = 1, 2 and 3, each state dtype) once, half of
    # them storing every third chunk.
    "test_single_launch_checkpoints": {
        "hk, hv, gating, lens, state_dtype, every": [
            (4, 12, "fused", "g1", torch.float32, 64),
            (4, 12, "fused", "g1", torch.bfloat16, 192),
            (16, 32, "fused", "ragged", torch.float32, 64),
            (16, 32, "fused", "ragged", torch.bfloat16, 192),
            (8, 24, "fused", "ragged", torch.float32, 192),
            (8, 24, "fused", "ragged", torch.bfloat16, 64),
            # Without checkpoints these take the kL1 instances.
            (16, 48, "fused", "short", torch.float32, 64),
            (8, 24, "precomputed", "short", torch.bfloat16, 192),
        ],
    },
    # Rows off either end of the buffer; both kernels bound rows with
    # checkpoint_rows_end and checkpoint_stored.
    "test_single_launch_checkpoint_row_bounds": {
        "case": ["negative-start", "short-buffer"],
    },
    "test_launch_mode_forces_the_path": {
        "route": ["fp32-hk16-kv2", "fewer-units-than-xe-cores", "fp32-hk16-kv4"],
        "launch_mode": ["single", "two"],
    },
    "test_launch_mode_single_rejects_uncovered": {
        "case": ["kv_5", "state_other_stride"],
    },
    # The single launch's bf16-row instance, and launch 2's at ratio 3.
    "test_single_launch_bf16_checkpoint_rows": {
        "hk, hv, off_line": [(16, 32, False), (8, 24, False)],
    },
}
SP = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _require_xe3p() -> None:
    if not torch.xpu.is_available() or _prefill_backend(torch.device("xpu")) != "xe3p":
        pytest.skip("the single-launch prefill is an Xe3p kernel")


@pytest.fixture
def xe3p():
    """Skips the test unless the XPU runs the Xe3p prefill, before it
    allocates anything."""
    _require_xe3p()


def _xe_cores() -> int:
    _require_xe3p()
    props = torch.xpu.get_device_properties()
    if not hasattr(props, "gpu_subslice_count"):
        pytest.skip("this torch build does not report the Xe-core count")
    return props.gpu_subslice_count


# kAutoFamilies in xe35_single_launch_prefill.hpp: (bf16 state, K heads, V/K
# ratio, fused gating) -> (shortest, longest mean routed; 0: no bound[, few_seqs,
# few_seqs_max_mean_tokens, min_seqs]); the round caps are ROUND_CAPS.
AUTO_FAMILIES = {
    (False, 16, 2, True): (0, 0),
    (False, 16, 3, True): (0, 0),
    (False, 16, 8, True): (0, 0),
    (True, 16, 2, True): (0, 0),
    (True, 16, 3, True): (0, 0),
    (True, 16, 8, True): (0, 768),
    (False, 16, 2, False): (0, 0),
    (False, 16, 3, False): (0, 0),
    (False, 16, 8, False): (0, 0),
    (True, 16, 2, False): (0, 0, 1, 8192, 0),
    (True, 16, 3, False): (0, 0),
    (True, 16, 8, False): (0, 768),
    (False, 8, 3, True): (0, 0),
    (False, 8, 3, False): (0, 0),
    (True, 8, 3, True): (64, 0),
    (True, 8, 3, False): (64, 0),
    (True, 8, 4, True): (1024, 0, 2, 8192, 2),
    (False, 8, 2, False): (1024, 0),
    (False, 8, 4, False): (64, 0),
    (True, 8, 4, False): (64, 0),
    (False, 4, 3, True): (0, 0),
    (True, 4, 3, True): (0, 0),
}


def _family(bf16: bool, hk: int, hv: int, gating: str):
    return AUTO_FAMILIES.get((bf16, hk, hv // hk, gating == "fused"))


# max_very_short_rounds, max_short_rounds of kAutoFamilies (0: no cap): the most
# rounds routed below a mean of 128 and of 256 tokens.
ROUND_CAPS = {(True, 8, 3, True): (3, 8), (True, 8, 3, False): (3, 8)}
MAX_SHORT_SEQS = 64  # kMaxShortSeqs: below a mean of 256, at most this many sequences
FP32_BAND = (32, 16)  # kFp32ShortBandMinTokens, kFp32ShortBandMaxSeqs


def _rounds(batch: int, hk: int, hv: int, xe: int) -> int:
    """prefill_rounds: rounds of Xe-cores the call's units fill, at the G the
    call selects."""
    return -(-batch * (hv // _select_g(batch, hk, hv, xe)) // xe)


def _routed(bf16: bool, hk: int, hv: int, gating: str, lens: list[int]) -> bool:
    """Whether the automatic route sends ``lens`` to the single launch on this
    device: the family's mean bounds, the short-sequence exclusions and the
    round caps of prefill_pays_off (the balance rule is left out: the tests pass
    no cu_seqlens_cpu, so the longest sequence is unknown)."""
    f = _family(bf16, hk, hv, gating)
    if f is None:
        return False
    xe = _xe_cores()
    n = len(lens)
    mean = sum(lens) // n
    if not _fills_device(n, hk, hv, xe):
        return False
    few, few_max, min_seqs = f[2:] if len(f) > 2 else (0, 0, 0)
    if n < min_seqs or (few and n <= few and mean > few_max):
        return False
    if mean < f[0] or (f[1] and mean > f[1]):
        return False
    if mean < 256 and n > MAX_SHORT_SEQS:
        return False
    very_short, short = ROUND_CAPS.get((bf16, hk, hv // hk, gating == "fused"), (0, 0))
    rounds = _rounds(n, hk, hv, xe)
    if (very_short and mean < 128 and rounds > very_short) or (
        short and mean < 256 and rounds > short
    ):
        return False
    if not bf16 and n > FP32_BAND[1] and FP32_BAND[0] < mean < 256:
        return False
    if hv // hk == 8 and bf16 and n > 8 and mean > 384:
        return False
    return True


def _filled(lens: list[int], hk: int, hv: int) -> list[int]:
    """``lens`` repeated until there is a unit for every Xe-core and the units
    fill at least three quarters of the rounds' Xe-core slots, so every
    work-group runs and the grid holds more than one sequence."""
    xe = _xe_cores()
    reps = 1
    while not _fills(_units(len(lens) * reps, hk, hv), xe):
        reps += 1
    return lens * reps


def _lens_for(hk: int, hv: int, gating: str) -> list[int]:
    """RAGGED, or RAGGED_LONG where a family of the cell (either state dtype)
    starts past RAGGED's mean."""
    for bf16 in (True, False):
        f = _family(bf16, hk, hv, gating)
        if f is not None and not _routed(bf16, hk, hv, gating, _filled(RAGGED, hk, hv)):
            return RAGGED_LONG
    return RAGGED


def _inputs(lens, hk, hv, *, head=HEAD, seed=0, prenormalized=False, on_device=False):
    """bf16 q/k/v, raw fp32 gate projections a/b with A_log/dt_bias (a
    moderate decay, so a carried state still shows in the output) and int64
    cu_seqlens, on the XPU. ``on_device`` draws them on the XPU, q/k/v in bf16,
    for calls too large to draw on the host."""
    draw = torch.device("xpu") if on_device else torch.device("cpu")
    qkv = torch.bfloat16 if on_device else torch.float32
    gen = torch.Generator(draw).manual_seed(seed)
    total = sum(lens)
    q = torch.randn(total, hk, head, generator=gen, device=draw, dtype=qkv)
    k = torch.randn(total, hk, head, generator=gen, device=draw, dtype=qkv)
    if prenormalized:
        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)
    v = torch.randn(total, hv, head, generator=gen, device=draw, dtype=qkv)
    a = torch.randn(total, hv, generator=gen, device=draw) - 2.0
    b = torch.randn(total, hv, generator=gen, device=draw)
    A_log = torch.randn(hv, generator=gen, device=draw) * 0.1
    dt_bias = torch.randn(hv, generator=gen, device=draw) * 0.1
    dev = torch.device("xpu")
    return dict(
        q=q.to(dev, torch.bfloat16),
        k=k.to(dev, torch.bfloat16),
        v=v.to(dev, torch.bfloat16),
        a=a.to(dev),
        b=b.to(dev),
        A_log=A_log.to(dev),
        dt_bias=dt_bias.to(dev),
        cu=torch.tensor(exclusive_cumsum(lens), dtype=torch.int64, device=dev),
        lens=lens,
    )


def _gates(x):
    """The exp-space decay and post-sigmoid beta of the raw projections, in fp32."""
    return gdn_gates(x["a"], x["b"], x["A_log"], x["dt_bias"])


def _max_row_err(got: torch.Tensor, ref: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Per v-head, the largest relative error of one row (the last dim), over
    the larger of the row's reference norm and a tenth of the head's median
    row norm: an error confined to a few rows, which a pooled RMSE dilutes."""
    err = (got.float() - ref.float()).norm(dim=-1).movedim(head_dim, 0).flatten(1)
    norm = ref.float().norm(dim=-1).movedim(head_dim, 0).flatten(1)
    floor = 0.1 * norm.median(dim=1, keepdim=True).values
    return (err / torch.maximum(norm, floor).clamp_min(1e-30)).amax(dim=1)


_SINGLE_KERNEL = "SingleLaunchPrefillKernel"
_V2_PREFILL_KERNELS = (
    "GdnPrefillFullChipKernel",
    "GdnPrefillMidBatchKernel",
    "GdnPrefillSmallBatchP1Kernel",
)
_TWO_LAUNCH_KERNELS = ("ChunkComputeAO2InvKernel", "ChunkFwdOKernel")
# RecurrentGdnKernel, RecurrentGdnMtpChunkKernel, or v2 Decode/StepDpas.
_RECURRENT_KERNELS = ("RecurrentGdn", "GdnDecodeSlmRmwKernel", "GdnStepDpasKernel")
V2 = "v2 prefill"


def _path(names: list[str]) -> str:
    """The prefill path the profiled kernel ``names`` show; exactly one ran."""
    ran = {
        SINGLE: any(_SINGLE_KERNEL in n for n in names),
        V2: any(k in n for n in names for k in _V2_PREFILL_KERNELS),
        TWO: any(k in n for n in names for k in _TWO_LAUNCH_KERNELS),
        RECURRENT: any(k in n for n in names for k in _RECURRENT_KERNELS),
    }
    paths = [path for path, seen in ran.items() if seen]
    assert len(paths) == 1, (
        f"expected the kernels of one prefill path, saw {paths}: "
        f"{sorted(set(names))[:20]}"
    )
    return paths[0]


class Run(NamedTuple):
    out: torch.Tensor
    state: torch.Tensor
    path: str  # SINGLE, V2, TWO or RECURRENT, from the profiled kernel names
    names: tuple[str, ...] = ()  # every profiled kernel name, one per launch
    v2_gate: bool = False  # the v2 prefill gate's mirror for this call


def _run(
    x,
    *,
    gating="fused",
    initial_state=None,
    initial_state_indices=None,
    output_state=None,
    scale=None,
    l2norm=True,
    state_dtype=torch.float32,
    host_offsets=False,
    launch_mode="auto",
    copy=True,
    checkpoints=None,
):
    """One chunk_gated_delta_rule call under the profiler: the output and the
    final state, both pre-filled with NaN so that an unwritten row fails, and
    the path that ran. The final state is allocated in initial_state's dtype,
    or in ``state_dtype`` without one. ``host_offsets`` passes
    cu_seqlens_cpu; ``checkpoints`` holds the checkpoint arguments.
    ``copy=False`` returns the op's tensors uncopied."""
    q, v = x["q"], x["v"]
    hv = v.size(1)
    out = torch.full(
        (q.size(0), hv, v.size(2)), float("nan"), dtype=torch.bfloat16, device=q.device
    )
    if output_state is None:
        dtype = initial_state.dtype if initial_state is not None else state_dtype
        output_state = torch.full(
            (len(x["lens"]), hv, v.size(2), q.size(2)),
            float("nan"),
            dtype=dtype,
            device=q.device,
        )
    if gating == "fused":
        g, beta = x["a"], x["b"]
        extra = dict(use_fused_gdn_gating=True, A_log=x["A_log"], dt_bias=x["dt_bias"])
    else:
        g, beta = _gates(x)
        extra = {}
    cu = x["cu"]
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        o, s = chunk_gated_delta_rule(
            q,
            x["k"],
            v,
            g=g,
            beta=beta,
            scale=scale,
            initial_state=initial_state,
            initial_state_indices=initial_state_indices,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=cu.cpu() if host_offsets else None,
            use_qk_l2norm_in_kernel=l2norm,
            output=out,
            output_state=output_state,
            launch_mode=launch_mode,
            **extra,
            **(checkpoints or {}),
        )
        torch.xpu.synchronize()
    if copy:
        o, s = o.clone(), s.clone()
    names = tuple(e.name for e in prof.events())
    ckpt_ok = True
    if checkpoints is not None:
        ckpt_rows = checkpoints["state_checkpoints"]
        ckpt_every = checkpoints["checkpoint_every_n_tokens"]
        ckpt_ok = ckpt_rows.size(0) == 0 or (
            ckpt_rows.data_ptr() % 64 == 0 and ckpt_every > 0 and ckpt_every % 64 == 0
        )
    v2_gate = (
        launch_mode == "auto"
        and ckpt_ok
        and q.size(2) == HEAD
        and v.size(2) == HEAD
        and all(t.data_ptr() % 64 == 0 for t in (q, x["k"], v, output_state))
        and (output_state.stride(0) * output_state.element_size()) % 64 == 0
        and out.data_ptr() % 16 == 0
        # The kernels read the initial state in place only on output_state's
        # leading stride (another stride is copied into output_state first);
        # a pool read through indices reaches them as the op's own copy.
        and (
            initial_state is None
            or initial_state_indices is not None
            or initial_state.stride(0) != output_state.stride(0)
            or initial_state.data_ptr() % 64 == 0
        )
        and _prefill_backend(q.device) == "xe3p"
        and not (
            checkpoints is None
            and host_offsets
            and output_state.dtype != torch.bfloat16
            and _ragged_split_takes(x["lens"], q.size(1), hv)
        )
        and _v2_takes(
            x["lens"],
            q.size(1),
            hv,
            host_offsets,
            has_checkpoints=checkpoints is not None,
        )
    )
    return Run(o, s, _path(list(names)), names, v2_gate)


def _same(a, b) -> bool:
    """Output and final state equal bit for bit."""
    return torch.equal(a.out, b.out) and torch.equal(a.state, b.state)


def _expect(got: Run, path: str, why: str = "") -> None:
    """``got`` ran ``path``. The v2 prefill kernels sit ahead of the single
    launch and the two launches in the router, so a call inside their gate
    (Run.v2_gate, the mirror of gdn_prefill_xe3.cpp) must show them, and a
    call outside it must not."""
    if path in (SINGLE, TWO) and got.v2_gate:
        path, why = V2, " (inside the v2 prefill gate)"
    assert got.path == path, (
        f"expected the {path}{why}; the profiled kernels show the {got.path}"
    )


def _reference(x, scale, start=None, l2norm=True):
    """verify_delta_rule, the fp32 token recurrence, over each sequence from
    ``start`` ([N, Hv, V, K]; None: zeros): output [T, Hv, V] and final state
    [N, Hv, V, K], on the CPU."""
    out, final, _ = verify_delta_rule_varlen(
        x["q"],
        x["k"],
        x["v"],
        x["a"],
        x["b"],
        x["A_log"],
        x["dt_bias"],
        x["lens"],
        scale,
        start=start,
        use_l2_norm=l2norm,
    )
    return out, final


def _reference_checkpoints(x, scale, start, every):
    """As _reference, the state of each sequence after every ``every`` of its
    tokens: one list of [Hv, V, K] states per sequence, on the CPU."""
    hv, V, K = x["v"].size(1), x["v"].size(2), x["q"].size(2)
    states, first = [], 0
    for s, n in enumerate(x["lens"]):
        st = (
            torch.zeros(1, hv, K, V)
            if start is None
            else start[s : s + 1].float().cpu().transpose(-1, -2)
        )
        seq = []
        for j in range(n // every):
            rows = slice(first + j * every, first + (j + 1) * every)
            _, st, _ = verify_delta_rule(
                q=x["q"][rows][None].float().cpu(),
                k=x["k"][rows][None].float().cpu(),
                v=x["v"][rows][None].float().cpu(),
                state=st,
                A_log=x["A_log"].cpu(),
                a=x["a"][rows][None].cpu(),
                dt_bias=x["dt_bias"].cpu(),
                b=x["b"][rows][None].cpu(),
                scale_factor=scale,
            )
            seq.append(st[0].transpose(-1, -2))
        states.append(seq)
        first += n
    return states


# The suite's tolerance against the fp32 reference, as in
# _check_state_continuation (test_gdn_prefill.py).
REF_TOL = dict(atol=1e-2, rtol=1e-2)


def _check(got: Run, ref) -> None:
    """``got`` against the fp32 reference ``ref``."""
    assert torch.isfinite(got.out).all() and torch.isfinite(got.state.float()).all()
    torch.testing.assert_close(got.out.float().cpu(), ref[0], **REF_TOL)
    torch.testing.assert_close(got.state.float().cpu(), ref[1], **REF_TOL)


def _initial_state(kind, lens, hv, device, dtype=torch.float32, head=HEAD):
    """The initial_state / initial_state_indices / output_state arguments and
    the reference's start state for ``kind``, with the states in ``dtype``."""
    n = len(lens)
    gen = torch.Generator().manual_seed(11)
    if kind == "none":
        return {}, None
    pool = (torch.randn(n + 2, hv, head, head, generator=gen) * 0.5).to(device, dtype)
    if kind == "batch":
        start = pool[:n].contiguous()
        return dict(initial_state=start), start
    if kind == "indices":
        # A pool with more slots than sequences, read through indices; -1
        # starts a sequence from zeros.
        idx = torch.arange(n, device=device).flip(0)
        idx[1] = -1
        start = pool.index_select(0, idx.clamp_min(0))
        start[1] = 0
        return dict(
            initial_state=pool, initial_state_indices=idx.to(torch.int32)
        ), start
    assert kind == "in_place"  # initial_state is output_state
    start = pool[:n].contiguous()
    state = start.clone()
    return dict(initial_state=state, output_state=state), start


def _as_fp32(state_args):
    """``state_args`` with each state as an fp32 copy holding the same values;
    an initial_state that is output_state stays one tensor."""
    out = dict(state_args)
    copies = {}
    for name in ("initial_state", "output_state"):
        t = state_args.get(name)
        if t is not None:
            if id(t) not in copies:
                copies[id(t)] = t.float()
            out[name] = copies[id(t)]
    return out


@pytest.mark.parametrize("route", SP["test_single_launch_auto_route"]["route"])
def test_single_launch_auto_route(route):
    """Each ROUTES row: the profiled kernels show the row's path, and the
    output and final state match the fp32 reference."""
    r = _ROUTES[route]
    xe = _xe_cores()
    lens = r.lens(xe) if callable(r.lens) else r.lens
    hv = r.hk * r.kv
    if r.path == SINGLE and not _fills_device(len(lens), r.hk, hv, xe):
        pytest.skip(f"the row's {len(lens)} sequences do not fill {xe} Xe-cores")
    x = _inputs(lens, r.hk, hv, seed=41)
    scale = HEAD**-0.5
    args, start = _initial_state(r.initial_state, lens, hv, x["q"].device, r.state)
    got = _run(
        x,
        gating=r.gating,
        scale=scale,
        state_dtype=r.state,
        host_offsets=r.host_offsets,
        **args,
    )
    _expect(got, r.path, f" ({r.reason})")
    _check(got, _reference(x, scale, start))


# kWideRatioMaxTokens and kWideRatioMaxSeqTokens in
# xe35_single_launch_prefill.hpp.
_WIDE_RATIO_MAX_TOKENS = 131072
_WIDE_RATIO_MAX_SEQ_TOKENS = 4096
# Token rows compared per step, to bound the fp32 copies of a large output.
_COMPARE_ROWS = 8192


def _with_lens(x, lens):
    """``x`` with its tokens split into ``lens`` instead."""
    assert sum(lens) == sum(x["lens"])
    cu = torch.tensor(exclusive_cumsum(lens), dtype=torch.int64, device=x["cu"].device)
    return dict(x, cu=cu, lens=lens)


def _assert_runs_close(got: Run, ref: Run) -> None:
    """``got`` against ``ref`` within REF_TOL, on the device."""
    for t0 in range(0, ref.out.size(0), _COMPARE_ROWS):
        rows = slice(t0, t0 + _COMPARE_ROWS)
        torch.testing.assert_close(
            got.out[rows].float(), ref.out[rows].float(), **REF_TOL
        )
    torch.testing.assert_close(got.state.float(), ref.state.float(), **REF_TOL)


def _v2_takes(
    lens: list[int],
    hk: int,
    hv: int,
    host_offsets: bool,
    *,
    has_checkpoints: bool = False,
) -> bool:
    """The size gate of the v2 prefill kernels (gdn_prefill_xe3.cpp) for
    aligned inputs and K = V = 128: G = 3 (Hv = 3 Hk), or the even-G form when
    Hv is a multiple of 2 Hk. Only SmallBatch (G = 3, 3 * B * Hk <= X, n >= 256,
    B = 1 or eager host_offsets) takes checkpoints. The length it reads is the
    longest sequence when the op has the host offsets and no sequence is empty,
    else the call's token count (the G = 3 gates: the mean length, rounded up)."""
    is_g3 = hv == 3 * hk
    if not is_g3 and hv % (2 * hk) != 0:
        return False
    xe = _xe_cores()
    known = len(lens) == 1 or (host_offsets and min(lens) >= 1)
    n = max(lens) if known else sum(lens)
    if not is_g3:
        if has_checkpoints:
            return False
        u = len(lens) * (hv // 2)
        return (
            (2 * u > xe and n >= 128)
            or (8 * u >= 3 * xe and 2 * u <= xe and n >= 128)
            or (4 * u >= xe and 8 * u < 3 * xe and 128 <= n <= 1024)
        )
    bh = len(lens) * hk
    if not known:
        n = -(-sum(lens) // len(lens))
    if has_checkpoints:
        return (len(lens) == 1 or host_offsets) and 3 * bh <= xe and n >= 256
    return (
        (4 * bh >= 3 * xe and n >= 1024)
        or (2 * bh >= xe and 4 * bh < 3 * xe and n >= 256)
        or (4 * bh >= 3 * xe and 64 <= n < 1024 and (n >= 256 or bh <= xe))
        or (2 * bh < xe and n >= 256)
    )


def _ragged_split_takes(lens: list[int], hk: int, hv: int) -> bool:
    """find_ragged_split and its head layout (gdn_prefill_xe3.cpp), for an
    eager call with host offsets, an fp32 state and no checkpoints: one long
    sequence at either end and a rest of shorter ones. The v2 prefill kernels
    leave such a call to the router's later rules."""
    if (hk, hv) != (8, 24) or len(lens) < 2 or min(lens) < 1:
        return False
    for long, rest in ((lens[0], lens[1:]), (lens[-1], lens[:-1])):
        tokens = sum(rest)
        if (
            16384 <= long <= 32768
            and tokens <= 2 * long
            and long <= 2 * tokens
            and tokens >= 14336
            and 7 <= len(rest) <= 31
            and 512 <= tokens // len(rest) <= 2048
        ):
            return True
    return False


def _past_one_round(hk: int, hv: int) -> list[int] | None:
    """Sequences of 200 and 255 tokens that fill two rounds of Xe-cores: with
    the host offsets the router keeps such a G = 3 call on the single launch
    (shorter than 256 tokens past one round), inside the kL1 gate."""
    lens = _lens_in_rounds(2, 228, hk, hv, _xe_cores())
    return None if lens is None else [255 if i % 2 else 200 for i in range(len(lens))]


def _assert_kl1(got: Run, kl1: bool = True) -> None:
    """The single launch ran its kL1 instance (the kernel name's last template
    argument) when ``kl1``, the default one otherwise."""
    assert got.path == SINGLE, (
        f"expected the {SINGLE}; the profiled kernels show the {got.path}"
    )
    ran = [n for n in got.names if _SINGLE_KERNEL in n]
    assert ran and all(n.rstrip().endswith(_KL1_SUFFIX) == kl1 for n in ran), ran


def _l1_reads(lens: list[int], hk: int, hv: int) -> bool:
    """prefill_l1_reads in xe35_single_launch_prefill.hpp (no checkpoints):
    G = 3, a mean of at most 256 tokens in at most 4 rounds or of at most 1024
    in one round."""
    xe = _xe_cores()
    g = _select_g(len(lens), hk, hv, xe)
    rounds = -(-(len(lens) * (hv // g)) // xe)
    max_mean = 1024 if rounds <= 1 else 256
    return g == 3 and rounds <= 4 and sum(lens) <= max_mean * len(lens)


# The kL1 instance's kernel name: kL1 true, then InitFlags false (the last two
# template arguments).
_KL1_SUFFIX = ", true, false>"


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "hk, hv, gating, lens",
    [
        (16, 48, "fused", "short"),
        (8, 24, "fused", "short"),
        (8, 24, "precomputed", "short"),
        (4, 12, "fused", "short"),
        (8, 24, "precomputed", "one_round"),
        (4, 12, "fused", "one_round"),
        (16, 48, "fused", "past_one_round"),
        (8, 24, "precomputed", "past_one_round"),
        (4, 12, "fused", "past_one_round"),
    ],
)
def test_single_launch_l1_reads(hk, hv, gating, lens, state_dtype):
    """Short sequences in few rounds, or longer ones in one round: the G = 3
    instance that reads the initial state and v L1-only (kL1) runs the call
    and matches the reference."""
    host = lens == "past_one_round"
    if host:
        lens = _past_one_round(hk, hv)
    else:
        lens = _filled(SHORT if lens == "short" else ONE_ROUND, hk, hv)
    bf16 = state_dtype == torch.bfloat16
    if lens is None or not (
        _l1_reads(lens, hk, hv) and _routed(bf16, hk, hv, gating, lens)
    ):
        pytest.skip("these sequences do not take the kL1 instance here")
    if _v2_takes(lens, hk, hv, host):
        pytest.skip("the v2 prefill kernels take this call")
    x = _inputs(lens, hk, hv, seed=41)
    scale = HEAD**-0.5
    args, start = _initial_state("batch", lens, hv, x["q"].device, state_dtype)
    got = _run(x, gating=gating, scale=scale, host_offsets=host, **args)
    _assert_kl1(got)
    _check(got, _reference(x, scale, start))


def _lens_in_rounds(rounds: int, mean: int, hk: int, hv: int, xe: int):
    """The most sequences of ``mean`` tokens that fill ``rounds`` rounds of
    ``xe`` Xe-cores at the G the call selects, or None when no count does."""
    for n in range(rounds * xe, 0, -1):
        if _rounds(n, hk, hv, xe) == rounds:
            return [mean] * n
    return None


@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "hk, hv, gating", [(16, 48, "fused"), (8, 24, "precomputed"), (4, 12, "fused")]
)
@pytest.mark.parametrize(
    "rounds, mean, kl1",
    [
        (1, 1024, True),  # kL1ReadOneRoundTokens
        (1, 1025, False),
        (2, 256, True),  # kShortSeqTokens, kL1ReadMaxRounds
        (2, 257, False),
        (4, 256, True),
        (4, 257, False),
        (5, 192, False),  # one round past kL1ReadMaxRounds
    ],
)
def test_single_launch_l1_reads_gate(hk, hv, gating, rounds, mean, kl1, state_dtype):
    """The kL1 gate of prefill_l1_reads at its edges: a mean of 256 tokens in
    2 and 4 rounds and 1024 in one round take the kL1 instance, one token more
    or the fifth round does not; a call outside the gate stays on the default
    single-launch instance (the kernel name's last template argument)."""
    xe = _xe_cores()
    lens = _lens_in_rounds(rounds, mean, hk, hv, xe)
    bf16 = state_dtype == torch.bfloat16
    if lens is None or not _routed(bf16, hk, hv, gating, lens):
        pytest.skip(f"{rounds} rounds of {mean} tokens are not routed here")
    if _select_g(len(lens), hk, hv, xe) != 3:
        pytest.skip(f"{len(lens)} sequences do not select G = 3 on {xe} Xe-cores")
    assert _l1_reads(lens, hk, hv) == kl1, "the test's gate mirror disagrees"
    if _v2_takes(lens, hk, hv, False):
        pytest.skip("the v2 prefill kernels take this call")
    x = _inputs(lens, hk, hv, seed=59)
    args, _ = _initial_state("batch", lens, hv, x["q"].device, state_dtype)
    got = _run(x, gating=gating, scale=HEAD**-0.5, **args)
    _assert_kl1(got, kl1)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("state_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("hk, hv, gating", [(16, 48, "fused"), (8, 24, "precomputed")])
def test_single_launch_l1_reads_graph_replay(hk, hv, gating, state_dtype, monkeypatch):
    """A call that takes the kL1 instance (no checkpoints, G = 3, sequences
    under 256 tokens past one round, the host offsets given) captures in an
    XPU graph. After v, the initial state and the
    sequence offsets are rewritten in place (same shapes), a replay matches an
    eager call bit for bit, in the output and the final state."""
    lens = _past_one_round(hk, hv)
    bf16 = state_dtype == torch.bfloat16
    if lens is None or not (
        _l1_reads(lens, hk, hv) and _routed(bf16, hk, hv, gating, lens)
    ):
        pytest.skip("these sequences do not take the kL1 instance here")
    if _v2_takes(lens, hk, hv, True):
        pytest.skip("the v2 prefill kernels take this call")
    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    x = _inputs(lens, hk, hv, seed=61)
    # The route reads the longest sequence from the host offsets; the
    # reversed lengths of the replays keep it.
    cu_cpu = x["cu"].cpu()
    args, _ = _initial_state("batch", lens, hv, x["q"].device, state_dtype)
    first = _run(
        x, gating=gating, scale=HEAD**-0.5, copy=False, host_offsets=True, **args
    )
    _assert_kl1(first)
    g, beta = (x["a"], x["b"]) if gating == "fused" else _gates(x)
    extra = (
        dict(use_fused_gdn_gating=True, A_log=x["A_log"], dt_bias=x["dt_bias"])
        if gating == "fused"
        else {}
    )

    def call(out, state):
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        chunk_gated_delta_rule(
            x["q"],
            x["k"],
            x["v"],
            g=g,
            beta=beta,
            scale=HEAD**-0.5,
            initial_state=args["initial_state"],
            output_final_state=True,
            cu_seqlens=x["cu"],
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=True,
            output=out,
            output_state=state,
            **extra,
        )

    graph_out = torch.empty_like(x["v"])
    graph_state = torch.empty_like(args["initial_state"])
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        call(graph_out, graph_state)
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        call(graph_out, graph_state)

    eager_out = torch.empty_like(graph_out)
    eager_state = torch.empty_like(graph_state)
    gen = torch.Generator(x["q"].device).manual_seed(67)
    for replay in range(2):
        if replay:
            x["v"].normal_(generator=gen)
            args["initial_state"].copy_(
                torch.randn(
                    args["initial_state"].shape, generator=gen, device=x["q"].device
                )
                * 0.1
            )
            # The same sequence count and tokens, the lengths reversed.
            cu_cpu.copy_(torch.tensor(exclusive_cumsum(lens[::-1])))
            x["cu"].copy_(cu_cpu.to(x["cu"].device))
        graph.replay()
        call(eager_out, eager_state)
        torch.xpu.synchronize()
        assert torch.equal(graph_out, eager_out), f"replay {replay}: output differs"
        assert torch.equal(graph_state, eager_state), f"replay {replay}: state differs"


def test_single_launch_wide_ratio_large_call_route():
    """At V/K ratio 8, a call of kWideRatioMaxTokens tokens or more takes the
    single launch only where the host knows the longest sequence
    (cu_seqlens_cpu) and it has at most kWideRatioMaxSeqTokens tokens. The fp32 reference does not fit
    in host memory at this size, so the single launch is checked against the
    two launches on the same inputs. The kWideRatioManyMaxTokens bound is too
    large for a test."""
    _xe_cores()
    hk, hv = 16, 128
    seqs = _WIDE_RATIO_MAX_TOKENS // _WIDE_RATIO_MAX_SEQ_TOKENS
    x = _inputs([_WIDE_RATIO_MAX_SEQ_TOKENS] * seqs, hk, hv, seed=43, on_device=True)
    run = dict(scale=HEAD**-0.5, copy=False)

    # One sequence fewer over the same tokens, so the longest is longer: the
    # two launches.
    longer = [-(-_WIDE_RATIO_MAX_TOKENS // (seqs - 1))] * (seqs - 1)
    longer[-1] = _WIDE_RATIO_MAX_TOKENS - sum(longer[:-1])
    x_longer = _with_lens(x, longer)
    args, _ = _initial_state("batch", longer, hv, x["q"].device)
    got = _run(x_longer, host_offsets=True, **args, **run)
    _expect(got, TWO, " with a longer longest sequence")
    del got, x_longer, args

    args, _ = _initial_state("batch", x["lens"], hv, x["q"].device)
    single = _run(x, host_offsets=True, **args, **run)
    _expect(single, SINGLE, " with short sequences and cu_seqlens_cpu")
    two = _run(x, host_offsets=False, **args, **run)
    _expect(two, TWO, " without cu_seqlens_cpu")
    _assert_runs_close(single, two)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_single_launch_wide_ratio_large_call_graph_replay(monkeypatch):
    """The routed call of test_single_launch_wide_ratio_large_call_route
    captures in an XPU graph: the route reads only cu_seqlens_cpu and sizes.
    After its device inputs are rewritten in place, a replay matches an eager
    call bit for bit."""
    _xe_cores()
    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)
    hk, hv = 16, 128
    seqs = _WIDE_RATIO_MAX_TOKENS // _WIDE_RATIO_MAX_SEQ_TOKENS
    x = _inputs([_WIDE_RATIO_MAX_SEQ_TOKENS] * seqs, hk, hv, seed=47, on_device=True)
    args, _ = _initial_state("batch", x["lens"], hv, x["q"].device)
    _expect(_run(x, host_offsets=True, copy=False, **args), SINGLE)
    cu_cpu = x["cu"].cpu()

    def call(out, state):
        out.fill_(float("nan"))
        state.fill_(float("nan"))
        chunk_gated_delta_rule(
            x["q"],
            x["k"],
            x["v"],
            g=x["a"],
            beta=x["b"],
            scale=HEAD**-0.5,
            initial_state=args["initial_state"],
            output_final_state=True,
            cu_seqlens=x["cu"],
            cu_seqlens_cpu=cu_cpu,
            use_qk_l2norm_in_kernel=True,
            output=out,
            output_state=state,
            use_fused_gdn_gating=True,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
        )

    graph_out = torch.empty_like(x["v"])
    graph_state = torch.empty_like(args["initial_state"])
    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        call(graph_out, graph_state)
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        call(graph_out, graph_state)

    eager_out = torch.empty_like(graph_out)
    eager_state = torch.empty_like(graph_state)
    gen = torch.Generator(x["q"].device).manual_seed(53)
    for replay in range(2):
        if replay:
            for name in ("q", "k", "v", "a", "b"):
                x[name].normal_(generator=gen)
            x["a"].sub_(2.0)
        graph.replay()
        call(eager_out, eager_state)
        torch.xpu.synchronize()
        assert torch.equal(graph_out, eager_out), f"replay {replay}: output differs"
        assert torch.equal(graph_state, eager_state), f"replay {replay}: state differs"


_SP = SP["test_single_launch_matches_reference"]


@pytest.mark.parametrize("initial_state", _SP["initial_state"])
@pytest.mark.parametrize("hk, hv, gating, lens", _SP["hk, hv, gating, lens"])
def test_single_launch_matches_reference(hk, hv, gating, lens, initial_state):
    """Ragged and tail lengths (short, whole-chunk, one-token tail, empty,
    long), fused or precomputed gates, each initial-state form: the single
    launch runs the call and matches the reference."""
    lens = _filled(_LENS[lens], hk, hv)
    x = _inputs(lens, hk, hv)
    scale = HEAD**-0.5
    args, start = _initial_state(initial_state, lens, hv, x["q"].device)
    got = _run(x, gating=gating, scale=scale, **args)
    _expect(got, SINGLE)
    _check(got, _reference(x, scale, start))


_SP = SP["test_single_launch_bf16_state"]


@pytest.mark.parametrize(
    "hk, hv, gating, initial_state", _SP["hk, hv, gating, initial_state"]
)
def test_single_launch_bf16_state(hk, hv, gating, initial_state):
    """A bf16 initial and final state: held to the reference started from the
    same bf16 values and, where the single launch runs the call, rounded once:
    the kernel holds the state in fp32, so the call with the same start values
    held as fp32, which the single launch runs too, gives the same output bit
    for bit, and its final state rounded to bf16 is this call's final state
    bit for bit. That equality assumes the fp32 and bf16 kernel instances
    compile the shared fp32 math the same way: a failure of it alone points at
    code generation first; it is checked where an fp32 family exists too.
    Outside the bf16 families (Hk 16 at ratio 4 here) the two launches run the
    call."""
    lens = _filled(_lens_for(hk, hv, gating), hk, hv)
    x = _inputs(lens, hk, hv, seed=33)
    device = x["q"].device
    bf16 = torch.bfloat16
    kw = dict(gating=gating, scale=HEAD**-0.5)

    def state_args():
        return _initial_state(initial_state, lens, hv, device, bf16)

    args, start = state_args()
    covered = _routed(True, hk, hv, gating, lens)
    got = _run(x, **kw, **args)
    assert got.state.dtype == bf16
    _expect(got, SINGLE if covered else TWO)
    _check(got, _reference(x, kw["scale"], start))
    if not covered or not _routed(False, hk, hv, gating, lens):
        return
    fp32 = _run(x, **kw, **_as_fp32(state_args()[0]))
    assert fp32.state.dtype == torch.float32
    _expect(fp32, SINGLE, " for the fp32 copy of the state")
    assert torch.equal(got.out, fp32.out), "the output differs from the fp32-state run"
    assert torch.equal(got.state, fp32.state.to(bf16)), (
        "the final state is not the fp32-state run's rounded once to bf16"
    )


_SP = SP["test_single_launch_options"]


@pytest.mark.parametrize("case", _SP["case"])
@pytest.mark.parametrize("hk, hv", _SP["hk, hv"])
def test_single_launch_options(hk, hv, case):
    """An initial state from a pool with more slots than sequences, read
    through initial_state_indices with one -1 (the vLLM pattern); prenormalized
    q/k with a negative scale (the kernel negates the fp32 output) and a
    batch-ordered initial state. The single launch runs both."""
    lens = _filled(RAGGED, hk, hv)
    prenorm = case == "prenormalized_negative_scale"
    x = _inputs(lens, hk, hv, seed=3, prenormalized=prenorm)
    scale = -(HEAD**-0.5) if prenorm else HEAD**-0.5
    kind = "batch" if prenorm else "indices"
    args, start = _initial_state(kind, lens, hv, x["q"].device)
    got = _run(x, scale=scale, l2norm=not prenorm, **args)
    _expect(got, SINGLE)
    _check(got, _reference(x, scale, start, l2norm=not prenorm))


@pytest.mark.parametrize(
    "hk, hv", SP["test_single_launch_negative_scale_in_kernel_norm"]["hk, hv"]
)
def test_single_launch_negative_scale_in_kernel_norm(hk, hv):
    """A negative scale with q/k normalized in the kernel: q's row factor takes
    the scale's magnitude and the fp32 output is negated."""
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv, seed=31)
    scale = -(HEAD**-0.5)
    args, start = _initial_state("batch", lens, hv, x["q"].device)
    got = _run(x, scale=scale, **args)
    _expect(got, SINGLE)
    _check(got, _reference(x, scale, start))


_SP = SP["test_single_launch_initial_state_other_stride"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("kv", _SP["kv"])
def test_single_launch_initial_state_other_stride(kv, state_dtype):
    """One sequence at Hk 16 whose initial state has another stride than
    output_state (a size-1 batch dimension keeps it contiguous): the adapter
    copies it into output_state, and the path that runs reads it there. The
    single launch runs it where the sequence's units fill the device in a
    family of the Hk 16 fused gating (ratio 8, fp32 or bf16 state, on a device
    of up to 64 Xe-cores); the other ratios (too few units, or no family) run
    the two launches."""
    xe = _xe_cores()
    hk, hv, lens = 16, 16 * kv, [65]
    x = _inputs(lens, hk, hv, seed=5)
    device = x["q"].device
    slot = hv * HEAD * HEAD
    gen = torch.Generator().manual_seed(13)
    base = (torch.randn(slot + 16, generator=gen) * 0.5).to(device, state_dtype)
    padded = base.as_strided((1, hv, HEAD, HEAD), (slot + 16, HEAD * HEAD, HEAD, 1))
    assert padded.is_contiguous() and padded.stride(0) != slot
    start = padded.clone()
    scale = HEAD**-0.5
    # The Hk 16 fused-gating families: ratios 2, 3 and 8 with either state
    # (with a bf16 state, ratio 8 up to a mean of 768 tokens: 65 here). At
    # ratio 2, one sequence of 32 V heads under G = 1 has one unit per V head;
    # _fills_device decides whether that fills this device.
    family = kv in (2, 3, 8)
    single = family and _fills_device(1, hk, hv, xe)
    got = _run(x, scale=scale, initial_state=padded)
    _expect(got, SINGLE if single else TWO)
    _check(got, _reference(x, scale, start))


def test_single_launch_part_filled_last_round():
    """A batch whose units fill the device but leave its last round
    part-filled (an fp32 state, Hk 16, ratio 2, fused gating, an initial
    state): the single launch runs it and matches the reference. With fewer
    units than Xe-cores the adapter runs the two launches instead (ROUTES:
    fewer-units-than-xe-cores)."""
    xe = _xe_cores()
    hk, hv = 16, 32
    n = next(
        (
            n
            for n in range(1, 65)
            if _fills(_units(n, hk, hv), xe) and _units(n, hk, hv) % xe
        ),
        None,
    )
    if n is None:
        pytest.skip(
            f"no batch of up to 64 sequences part-fills a round of {xe} Xe-cores"
        )
    lens = [300] * n
    x = _inputs(lens, hk, hv, seed=27)
    scale = HEAD**-0.5
    args, start = _initial_state("batch", lens, hv, x["q"].device)
    got = _run(x, scale=scale, **args)
    _expect(got, SINGLE)
    _check(got, _reference(x, scale, start))


@pytest.mark.parametrize("case", SP["test_single_launch_falls_through"]["case"])
def test_single_launch_falls_through(case):
    """A problem the adapter sends to the single launch, changed in one way
    the kernel does not take, runs the two launches and matches the
    reference. The problem has an fp32 state at Hk 16, fused gating and an
    initial state: ratio 2 on RAGGED lengths for kv_5 and kv_1 (V/K ratios
    the kernel does not cover) and head_64 (K = V = 64); one sequence at
    ratio 8, with a unit for every Xe-core, for the output_state strides,
    which need a size-1 batch dimension to stay contiguous: state_stride_zero
    (stride(0) 0, slots closer than Hv * V * K) and half_line_stride (stride(0)
    one slot and 8 values, 32 B past a whole number of lines). The unchanged
    problem must take the single launch, so the change alone sends the call
    to the two launches."""
    xe = _xe_cores()
    hk, head = 16, HEAD
    one_sequence = case in ("state_stride_zero", "half_line_stride")
    if one_sequence:
        hv, lens = 128, [65]
        if not _fills(_units(1, hk, hv), xe):
            pytest.skip(f"one sequence at ratio 8 does not fill {xe} Xe-cores")
    else:
        hv = 32
        lens = _filled(RAGGED, hk, hv)

    def problem(hv, head):
        x = _inputs(lens, hk, hv, head=head, seed=7)
        args, start = _initial_state("batch", lens, hv, x["q"].device, head=head)
        return x, args, start

    x, args, _ = problem(hv, head)
    _expect(_run(x, **args), SINGLE, " for the unchanged problem")
    if case == "kv_5":
        hv = 5 * hk
    elif case == "kv_1":
        hv = hk
    elif case == "head_64":
        head = 64
    x, args, start = problem(hv, head)
    if one_sequence:
        slot = hv * head * head
        stride = 0 if case == "state_stride_zero" else slot + 8
        base = torch.empty(slot + 16, dtype=torch.float32, device=x["q"].device)
        state = base.as_strided((1, hv, head, head), (stride, head * head, head, 1))
        assert state.is_contiguous()
        args["output_state"] = state
    scale = head**-0.5
    got = _run(x, scale=scale, **args)
    _expect(got, TWO)
    _check(got, _reference(x, scale, start))


def test_single_launch_ignores_the_environment(monkeypatch):
    """DEEPKLOX_GDN_PREFILL_SINGLE_LAUNCH, set to "0" or "1", changes neither
    the path nor the result bit for bit, on a problem the adapter sends to the
    single launch (the first single-launch row of ROUTES): the adapter alone
    picks the path."""
    unread_env = "DEEPKLOX_GDN_PREFILL_SINGLE_LAUNCH"
    r = next(r for r in ROUTES if r.path == SINGLE)
    lens = r.lens(_xe_cores()) if callable(r.lens) else r.lens
    hv = r.hk * r.kv
    x = _inputs(lens, r.hk, hv, seed=9)
    device = x["q"].device

    def run():
        state = _initial_state(r.initial_state, lens, hv, device, r.state)[0]
        return _run(x, gating=r.gating, state_dtype=r.state, **state)

    monkeypatch.delenv(unread_env, raising=False)
    base = run()
    _expect(base, SINGLE)
    for value in ("0", "1"):
        monkeypatch.setenv(unread_env, value)
        again = run()
        assert again.path == base.path and _same(again, base), (
            f"{unread_env}={value} changed the path or the result"
        )


@pytest.mark.parametrize(
    "hk, hv, lens, state_dtype",
    [
        (16, 32, [2, 1, 1, 2] * 4, torch.float32),
        # without host offsets: many sub-chunk sequences at bf16 ratio 3
        (16, 48, [4] * 16, torch.bfloat16),
    ],
    ids=["fp32-hk16-kv2", "bf16-hk16-kv3"],
)
def test_single_launch_tiny_prefill_takes_the_recurrent_route(
    hk, hv, lens, state_dtype
):
    """With host offsets, a batch of a few tokens per sequence takes the
    recurrent route, ahead of the single launch that the same batch takes
    without them (fused gating, an initial state, a unit for every Xe-core).
    Both match the reference."""
    if os.environ.get("DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T"):
        pytest.skip("the tiny-route cutoff is overridden")
    xe = _xe_cores()
    if not _fills(_units(len(lens), hk, hv), xe):
        pytest.skip(f"the tiny batch does not fill {xe} Xe-cores")
    x = _inputs(lens, hk, hv, seed=37)
    device = x["q"].device
    scale = HEAD**-0.5
    _, start = _initial_state("batch", lens, hv, device, state_dtype)
    ref = _reference(x, scale, start)
    for host_offsets, path in ((True, RECURRENT), (False, SINGLE)):
        args = _initial_state("batch", lens, hv, device, state_dtype)[0]
        got = _run(
            x, scale=scale, state_dtype=state_dtype, host_offsets=host_offsets, **args
        )
        _expect(got, path, f" with host_offsets={host_offsets}")
        _check(got, ref)


@pytest.mark.parametrize(
    "lens, host_offsets",
    [
        ([2], False),
        ([2, 1, 1, 2] * 4, True),
        ([2, 1, 1, 2] * 4, False),
        ([2, 0, 1, 2] * 4, True),
    ],
)
def test_tiny_route_needs_a_known_longest_sequence(lens, host_offsets, xe3p):
    """The recurrent route runs only where the longest sequence is known
    (_known_max_seqlen), and every route matches the reference."""
    if os.environ.get("DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T"):
        pytest.skip("the tiny-route cutoff is overridden")
    hk, hv = 16, 32
    x = _inputs(lens, hk, hv, seed=41)
    device = x["q"].device
    scale = HEAD**-0.5
    args, start = _initial_state("batch", lens, hv, device)
    got = _run(x, scale=scale, host_offsets=host_offsets, **args)
    known = _known_max_seqlen(lens, host_offsets) is not None
    assert (got.path == RECURRENT) == known, got.path
    _check(got, _reference(x, scale, start))


_SP = SP["test_single_launch_repeats_bit_identical"]


@pytest.mark.parametrize("hk, hv, state_dtype", _SP["hk, hv, state_dtype"])
def test_single_launch_repeats_bit_identical(hk, hv, state_dtype):
    """The kernel uses no data atomics and assigns its units statically, so
    three calls agree bit for bit."""
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv, seed=21)
    device = x["q"].device

    def run():
        return _run(x, **_initial_state("batch", lens, hv, device, state_dtype)[0])

    first = run()
    _expect(first, SINGLE)
    for _ in range(2):
        assert _same(run(), first), "a repeat differs from the first call"


@pytest.mark.parametrize(
    "initial_dtype, output_dtype",
    [(torch.bfloat16, torch.float32), (torch.float32, torch.bfloat16)],
)
def test_single_launch_rejects_mixed_state_dtypes(initial_dtype, output_dtype):
    """On a problem the adapter sends to the single launch, an initial_state
    and an output_state of different dtypes are refused before any kernel
    runs (by the interface's dtype check, ahead of the route)."""
    hk, hv = 16, 32
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv, seed=25)
    args, _ = _initial_state("batch", lens, hv, x["q"].device, initial_dtype)
    args["output_state"] = torch.empty(
        args["initial_state"].shape, dtype=output_dtype, device=x["q"].device
    )
    with pytest.raises(TypeError, match="same dtype"):
        _run(x, **args)


def _decay_test_shape(hv: int, base_lens: list[int]) -> tuple[int, list[int]]:
    """Return ``(hk, lens)`` for steep-decay and factored-mask tests:
    ``hv == 12`` runs one chain per work-group (G = 1) on two sequences."""
    if hv == 12:
        hk = 4
        lens = [128, 65]
        xe = _xe_cores()
        if _select_g(len(lens), hk, hv, xe) != 1:
            pytest.skip(
                f"{len(lens)} sequences at Hk {hk}, Hv {hv} do not select G = 1 "
                f"on {xe} Xe-cores"
            )
        return hk, lens
    return 16, _filled(base_lens, 16, hv)


@pytest.mark.parametrize("hv", SP["test_single_launch_steep_decay"]["hv"])
@pytest.mark.parametrize("log_decay", SP["test_single_launch_steep_decay"]["log_decay"])
def test_single_launch_steep_decay(log_decay, hv):
    """Fused gating with a constant log-decay of ``log_decay`` nats a token
    (A_log = dt_bias = 0), as test_prefill_fused_gating_exact_path_matches_reference:
    every decay factor is at most 1, so strong decay underflows to 0. The
    single launch runs the call; held per V head, relative to the reference,
    since the outputs are small."""
    hk, lens = _decay_test_shape(hv, [128, 64, 65])
    x = _inputs(lens, hk, hv, seed=23, prenormalized=True)
    c = torch.full_like(x["a"], log_decay)
    x["a"] = torch.log(torch.expm1(c))
    x["A_log"] = torch.zeros_like(x["A_log"])
    x["dt_bias"] = torch.zeros_like(x["dt_bias"])
    scale = HEAD**-0.5
    args, start = _initial_state("batch", lens, hv, x["q"].device)
    got = _run(x, scale=scale, l2norm=False, **args)
    _expect(got, SINGLE)
    ref_out, ref_state = _reference(x, scale, start, l2norm=False)
    for what, val, ref in (
        ("output", got.out, ref_out),
        ("state", got.state, ref_state),
    ):
        assert torch.isfinite(val).all(), what
        err = _rel_rmse(val.float().cpu(), ref, head_dim=1)
        assert (err < 2e-2).all(), f"{what} relative RMSE per v-head: {err}"


_FORCED_PATH = {"single": SINGLE, "two": TWO}


@pytest.mark.parametrize(
    "launch_mode", SP["test_launch_mode_forces_the_path"]["launch_mode"]
)
@pytest.mark.parametrize("route", SP["test_launch_mode_forces_the_path"]["route"])
@pytest.mark.usefixtures("xe3p")
def test_launch_mode_forces_the_path(route, launch_mode):
    """A ROUTES row under launch_mode "single" or "two": that path runs,
    whichever path auto takes for the row, and matches the reference."""
    r = _ROUTES[route]
    lens = r.lens(_xe_cores()) if callable(r.lens) else r.lens
    hv = r.hk * r.kv
    x = _inputs(lens, r.hk, hv, seed=43)
    scale = HEAD**-0.5
    args, start = _initial_state(r.initial_state, lens, hv, x["q"].device, r.state)
    got = _run(
        x,
        gating=r.gating,
        scale=scale,
        state_dtype=r.state,
        host_offsets=r.host_offsets,
        launch_mode=launch_mode,
        **args,
    )
    _expect(got, _FORCED_PATH[launch_mode], f" under launch_mode={launch_mode!r}")
    _check(got, _reference(x, scale, start))


@pytest.mark.skipif(get_test_scope() == "ci", reason="16k-token reference; full scope only")
@pytest.mark.usefixtures("xe3p")
def test_launch_mode_two_is_two_launches_on_a_long_small_grid():
    """A long sequence on few heads, where auto splits the output launch by
    context-parallel segments: launch_mode="two" runs exactly the two chunk
    kernels and matches the reference."""
    lens = [16384]
    x = _inputs(lens, 4, 8, seed=47, on_device=True)
    scale = HEAD**-0.5
    auto = _run(x, scale=scale)
    if len([n for n in auto.names if any(k in n for k in _TWO_LAUNCH_KERNELS)]) != 3:
        pytest.skip("auto does not split this grid on this card")
    got = _run(x, scale=scale, launch_mode="two")
    _expect(got, TWO, " under launch_mode='two'")
    kernels = [n for n in got.names if any(k in n for k in _TWO_LAUNCH_KERNELS)]
    assert len(kernels) == 2, kernels
    _check(got, _reference(x, scale, None))


@pytest.mark.parametrize("launch_mode", ["single", "two"])
@pytest.mark.usefixtures("xe3p")
def test_launch_mode_skips_the_recurrent_route(launch_mode):
    """A tiny batch with host offsets, which auto sends to the recurrent route
    (test_single_launch_tiny_prefill_takes_the_recurrent_route), runs the
    forced path instead and matches the reference."""
    if os.environ.get("DEEPKLOX_GDN_PREFILL_RECURRENT_MAX_T") == "0":
        pytest.skip("the tiny route is disabled")
    hk, hv = 16, 32
    lens = [4, 3, 1, 4] * 4
    x = _inputs(lens, hk, hv, seed=37)
    device = x["q"].device
    scale = HEAD**-0.5
    args, start = _initial_state("batch", lens, hv, device)
    got = _run(x, scale=scale, host_offsets=True, launch_mode=launch_mode, **args)
    _expect(got, _FORCED_PATH[launch_mode], f" under launch_mode={launch_mode!r}")
    _check(got, _reference(x, scale, start))


@pytest.mark.parametrize(
    "case", SP["test_launch_mode_single_rejects_uncovered"]["case"]
)
@pytest.mark.usefixtures("xe3p")
def test_launch_mode_single_rejects_uncovered(case):
    """launch_mode "single" on a problem the kernel does not cover raises
    before any kernel runs: V/K ratio 5, K = V = 64, or an initial_state
    whose stride(0) differs from output_state's (aligning them is one more
    launch). Ratio 2 on RAGGED lengths with an fp32 state,
    Hk 16, fused gating and an initial state otherwise."""
    hk, hv, head, dtype, lens = 16, 32, HEAD, torch.float32, _filled(RAGGED, 16, 32)
    if case == "kv_5":
        hv = 5 * hk
    elif case == "head_64":
        head = 64
    x = _inputs(lens, hk, hv, head=head, seed=45)
    args, _ = _initial_state("batch", lens, hv, x["q"].device, dtype, head=head)
    match = "does not cover"
    if case == "state_other_stride":
        lens = [65]
        x = _inputs(lens, hk, hv, seed=45)
        slot = hv * head * head
        base = torch.zeros(slot + 16, dtype=dtype, device=x["q"].device)
        args = dict(
            initial_state=base.as_strided(
                (1, hv, head, head), (slot + 16, head * head, head, 1)
            )
        )
        match = "same stride"
    with pytest.raises(RuntimeError, match=match):
        _run(x, scale=head**-0.5, launch_mode="single", **args)


@pytest.mark.usefixtures("xe3p")
def test_launch_mode_rejects_unknown_names():
    """A launch_mode other than "auto", "single" or "two" raises ValueError."""
    lens = [65]
    x = _inputs(lens, 16, 32, seed=47)
    with pytest.raises(ValueError, match="launch_mode"):
        _run(x, launch_mode="one")


@pytest.mark.parametrize("launch_mode", ["auto", "single", "two"])
@pytest.mark.usefixtures("xe3p")
def test_launch_mode_empty_batch_launches_nothing(launch_mode):
    """T = 0 launches no GDN kernel in any mode; output_state is the initial
    state."""
    hk, hv = 16, 32
    lens = [0, 0]
    x = _inputs(lens, hk, hv, seed=49)
    args, start = _initial_state("batch", lens, hv, x["q"].device)
    q, v = x["q"], x["v"]
    out = torch.empty((0, hv, HEAD), dtype=torch.bfloat16, device=q.device)
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        _, state = chunk_gated_delta_rule(
            q,
            x["k"],
            v,
            g=x["a"],
            beta=x["b"],
            initial_state=args["initial_state"],
            output_final_state=True,
            cu_seqlens=x["cu"],
            use_qk_l2norm_in_kernel=True,
            output=out,
            use_fused_gdn_gating=True,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            launch_mode=launch_mode,
        )
        torch.xpu.synchronize()
    names = [e.name for e in prof.events()]
    kernels = (
        (_SINGLE_KERNEL,) + _RECURRENT_KERNELS + _V2_PREFILL_KERNELS + _TWO_LAUNCH_KERNELS
    )
    assert not any(k in n for n in names for k in kernels), sorted(set(names))[:20]
    torch.testing.assert_close(state, start, rtol=0, atol=0)


@pytest.mark.parametrize("hv", SP["test_single_launch_factored_mask_extremes"]["hv"])
@pytest.mark.parametrize(
    "case", SP["test_single_launch_factored_mask_extremes"]["case"]
)
def test_single_launch_factored_mask_extremes(case, hv):
    """Finite inputs at and past the edges of the factored masks (126 nats a
    chunk, as the steep-decay test's 2.0): scale 1e14 on prenormalized q/k
    (``huge_scale``) and on raw q/k that the kernel normalizes
    (``huge_scale_raw``), raw k rows of norm 2^60 (``huge_rows``), one such row
    at the start of a sequence's second chunk only (``one_huge_row``), each
    sequence's first token decaying by 2e38 nats with no decay after it, so a
    chunk's cumsums all sit near the fp32 limit, still exact
    (``huge_first_decay``), a first token decaying by 1.5e9 nats and a second
    by 100, so a chunk's cumsums 128 apart sit where their ulp is 128
    (``pivot_tie``), scan prefixes rounded outside the chunk's ends
    (``prefix_round``) or rising inside them (``prefix_rise``, ``scan_rise``),
    prenormalized scale 2^33.5, just inside the factored form's range
    (``scale_in_range``), and betas of 2^-60 after a v row of 2^60
    (``tiny_beta``). Held per V head and per row, relative to the reference."""
    # scan_rise: every sequence has a second chunk (see below).
    base_lens = [128, 65] if case == "scan_rise" else [128, 64, 65]
    hk, lens = _decay_test_shape(hv, base_lens)
    raw = case in ("huge_scale_raw", "huge_rows", "one_huge_row")
    x = _inputs(lens, hk, hv, seed=29, prenormalized=not raw)
    first = x["cu"][:-1]
    c = torch.full_like(x["a"], 2.0)
    scale, l2norm = HEAD**-0.5, raw
    if case.startswith("huge_scale"):
        # r_q e^63 overflows fp32 also for raw q rows (norm ~11).
        scale = 1e14
    elif case == "scale_in_range":
        scale = 2.0**33.5
    elif case in ("huge_rows", "one_huge_row"):
        # 2^-60 e^-63 is below the smallest fp32 denormal.
        k = torch.nn.functional.normalize(x["k"].float(), dim=-1)
        rows = slice(None) if case == "huge_rows" else slice(64, 65)
        k[rows] *= 2.0**60
        x["k"] = k.to(x["k"])
    elif case == "tiny_beta":
        # Token 1 of each sequence: k = e0, v = 2^60, beta 1, after 126 nats.
        # Then k = (e0 + sqrt(3) e1) / 2, q = e1, beta 2^-60, no decay: each
        # L entry to token 1 is 2^-61, and against v 2^60 it adds 0.5 to U.
        c.zero_()
        c[first + 1] = 126.0
        n = torch.tensor(lens, device=c.device)
        tok = torch.arange(c.size(0), device=c.device)
        later = tok - first.repeat_interleave(n) >= 2
        q, k, v, b = (x[n].clone() for n in ("q", "k", "v", "b"))
        k[first + 1] = 0.0
        k[first + 1, :, 0] = 1.0
        v[first + 1] = 2.0**60
        b[first + 1] = 30.0
        q[first + 1] = 0.0
        q[first + 1, :, 1] = 1.0
        k[later] = 0.0
        k[later, :, 0] = 0.5
        k[later, :, 1] = 0.75**0.5
        q[later] = 0.0
        q[later, :, 1] = 1.0
        b[later] = -41.6  # sigmoid: 2^-60
        x.update(q=q, k=k, v=v, b=b)
    else:
        c.zero_()
        if case == "huge_first_decay":
            c[first] = 2e38
        elif case == "prefix_round":
            # A sub-group scan rounds -2^30 - 40 to -2^30 (ulp 128) but
            # -2^30 - 80 to -2^30 - 128, below the chunk's last cumsum.
            for i, d in enumerate((2.0**30, 40.0, 40.0, 1.0)):
                c[first + i] = d
        elif case == "prefix_rise":
            # A shuffle-up scan rounds the first cumsums (ulp 32) to -2^28,
            # -2^28, -2^28 - 32, -2^28: a rise of 32 nats within the chunk's
            # ends and the pivot's 64.
            for i, d in enumerate((2.0**28, 10.0, 10.0, 0.25)):
                c[first + i] = d
        elif case == "scan_rise":
            # CRI's sub-group scan rounds these cumsums (ulp 32) to a_0,
            # a_0 - 64, a_0 - 128 and a_0 - 96 for every later token: a
            # 32-nat rise after token 2 that the per-element masks clamp to
            # 1. The next chunk's first decay zeroes the carried state, whose
            # factor e^(a_63 - a_2) carries the same rise.
            for i, d in enumerate((1.75 * 2.0**28, 49.0, 54.0)):
                c[first + i] = d
            c[first + 64] = 1.75 * 2.0**28
        else:
            c[first] = 1.5e9
            c[first + 1] = 100.0
    # softplus(a) = c; past 20 nats softplus is the identity in fp32, and
    # softplus(-1e4) is 0.
    x["a"] = torch.where(c > 20.0, c, torch.log(torch.expm1(c)).clamp(min=-1e4))
    x["A_log"] = torch.zeros_like(x["A_log"])
    x["dt_bias"] = torch.zeros_like(x["dt_bias"])
    args, start = _initial_state("batch", lens, hv, x["q"].device)
    got = _run(x, scale=scale, l2norm=l2norm, **args)
    _expect(got, SINGLE)
    ref_out, ref_state = _reference(x, scale, start, l2norm=l2norm)
    for what, val, ref in (
        ("output", got.out, ref_out),
        ("state", got.state, ref_state),
    ):
        assert torch.isfinite(val).all(), what
        err = _rel_rmse(val.float().cpu(), ref, head_dim=1)
        if case in ("prefix_round", "prefix_rise"):
            # Near 2^30 and 2^28 (ulp 128 and 32) the cumsums lose the small
            # decays, also in the per-element form these chunks take: finite,
            # within that form's error; a 32-nat rise in the factored form
            # would be e^32 too large.
            bound = 0.1 if case == "prefix_round" else 0.2
            if case == "prefix_round" and got.path == V2:
                # Another code flow: each v2 lane sums its four tokens before the
                # sub-group scan, so the cumsums round to -2^30, -2^30,
                # -2^30 - 128, -2^30 - 128 with no rise, not as the single
                # launch's scan above. Both lose the small decays; with the
                # other rounding the v2 error reached 0.116 (Hv 32). Still far
                # from the e^32 a rise in the factored form would give.
                bound = 0.15
            assert (err < bound).all(), f"{what} relative RMSE per v-head: {err}"
            continue
        assert (err < 2e-2).all(), f"{what} relative RMSE per v-head: {err}"
        row = _max_row_err(val.float().cpu(), ref, head_dim=1)
        assert (row < 5e-2).all(), (
            f"{what} largest relative row error per v-head: {row}"
        )


def _checkpoint_args(rows, starts, every, device):
    return dict(
        state_checkpoints=rows,
        checkpoint_cu_starts=torch.tensor(starts, dtype=torch.int64, device=device),
        checkpoint_every_n_tokens=every,
    )


def _sentinel_rows(n, hv, device, dtype=torch.float32):
    """n checkpoint rows with a sentinel row on either side, all NaN."""
    return torch.full((n + 2, hv, HEAD, HEAD), float("nan"), dtype=dtype, device=device)


_SP = SP["test_single_launch_checkpoints"]


@pytest.mark.parametrize(
    "hk, hv, gating, lens, state_dtype, every",
    _SP["hk, hv, gating, lens, state_dtype, every"],
)
def test_single_launch_checkpoints(hk, hv, gating, lens, state_dtype, every):
    """Checkpoints in FlashInfer's layout keep the call on the single launch,
    which stores each sequence's state after every ``every`` of its tokens:
    each row matches the fp32 reference of its prefix, a row at a sequence's
    last token is that sequence's final state (rounded once for a bf16 state),
    and the output and final state are the call's without checkpoints, bit for
    bit. The initial state is a pool read through indices with one -1, as
    vLLM passes it."""
    if lens == "g1":
        xe = _xe_cores()
        lens = [384, 400]
        if _select_g(len(lens), hk, hv, xe) != 1:
            pytest.skip(
                f"{len(lens)} sequences at Hk {hk}, Hv {hv} do not select G = 1 "
                f"on {xe} Xe-cores"
            )
    else:
        lens = _filled(_LENS[lens], hk, hv)
    if state_dtype == torch.bfloat16 and not _routed(True, hk, hv, gating, lens):
        pytest.skip("the single launch does not take this bf16-state shape")
    if state_dtype == torch.float32 and not _routed(False, hk, hv, gating, lens):
        pytest.skip("the single launch does not take this fp32-state shape")
    x = _inputs(lens, hk, hv, seed=43)
    device = x["q"].device
    scale = HEAD**-0.5

    def state_args():
        return _initial_state("indices", lens, hv, device, state_dtype)

    plain = _run(x, gating=gating, scale=scale, **state_args()[0])
    _expect(plain, SINGLE, " without checkpoints")
    starts = _checkpoint_cu_starts(lens, every)
    rows = _sentinel_rows(starts[-1], hv, device)
    args, start = state_args()
    got = _run(
        x,
        gating=gating,
        scale=scale,
        checkpoints=_checkpoint_args(rows[1:-1], starts, every, device),
        **args,
    )
    _expect(got, SINGLE)
    if plain.path != got.path:
        # Another kernel ran the call without checkpoints, so the two results
        # differ in summation order: that call is held to the fp32 reference,
        # and the bit-exact check runs on the checkpoint call's kernel with a
        # checkpoint buffer of no rows, which stores no checkpoint.
        _check(plain, _reference(x, scale, start))
        no_rows = _sentinel_rows(0, hv, device)
        plain = _run(
            x,
            gating=gating,
            scale=scale,
            checkpoints=_checkpoint_args(no_rows[1:-1], starts, every, device),
            **state_args()[0],
        )
        _expect(plain, SINGLE, " with a checkpoint buffer of no rows")
        assert no_rows.isnan().all(), "a sentinel was written"
    assert _same(got, plain), "checkpoints changed the output or the final state"
    assert rows[0].isnan().all() and rows[-1].isnan().all(), "a sentinel was written"
    assert not rows[1:-1].isnan().any(), "a checkpoint row was not written"
    ref = _reference_checkpoints(x, scale, start, every)
    for s, n in enumerate(lens):
        for j, expected in enumerate(ref[s]):
            torch.testing.assert_close(
                rows[1 + starts[s] + j].cpu(),
                expected,
                atol=_state_ref_atol(expected),
                rtol=0,
                msg=f"sequence {s}, checkpoint {j}",
            )
        if n and n % every == 0:
            assert torch.equal(rows[starts[s + 1]].to(state_dtype), got.state[s]), (
                f"sequence {s}: the checkpoint at its last token is not its final state"
            )
    if got.path == V2:
        # Also exercise the single launch's own checkpoint instance explicitly
        # on shapes the v2 SmallBatch route now handles under launch_mode="auto".
        sl_rows = _sentinel_rows(starts[-1], hv, device)
        sl_args, _ = state_args()
        sl_got = _run(
            x,
            gating=gating,
            scale=scale,
            launch_mode="single",
            checkpoints=_checkpoint_args(sl_rows[1:-1], starts, every, device),
            **sl_args,
        )
        _expect(sl_got, SINGLE, " under launch_mode='single'")
        assert sl_rows[0].isnan().all() and sl_rows[-1].isnan().all()
        assert not sl_rows[1:-1].isnan().any()
        for s, n in enumerate(lens):
            for j, expected in enumerate(ref[s]):
                torch.testing.assert_close(
                    sl_rows[1 + starts[s] + j].cpu(),
                    expected,
                    atol=_state_ref_atol(expected),
                    rtol=0,
                    msg=f"single launch sequence {s}, checkpoint {j}",
                )
            if n and n % every == 0:
                assert torch.equal(
                    sl_rows[starts[s + 1]].to(state_dtype), sl_got.state[s]
                )


@pytest.mark.parametrize("case", SP["test_single_launch_checkpoint_row_bounds"]["case"])
def test_single_launch_checkpoint_row_bounds(case):
    """The two launches' row rule holds on the single launch: sequence s's
    j-th checkpoint goes to row starts[s] + j only within [0, rows) and below
    starts[s + 1], with the state the full layout's call stores for it; a row
    two sequences reach (decreasing starts) holds some finite state. Every
    other row, and a sentinel row on either side of the buffer, stays NaN.
    With no rows the call still takes the single launch."""
    hk, hv, every = 16, 32, 64
    lens = _filled([256, 32, 128, 192], hk, hv)
    x = _inputs(lens, hk, hv, seed=47)
    device = x["q"].device

    def run(starts, num_rows):
        rows = _sentinel_rows(num_rows, hv, device)
        got = _run(
            x,
            checkpoints=_checkpoint_args(rows[1:-1], starts, every, device),
            **_initial_state("batch", lens, hv, device)[0],
        )
        _expect(got, SINGLE)
        return rows

    counts = [n // every for n in lens]
    full = _checkpoint_cu_starts(lens, every)
    canonical = run(full, full[-1])
    starts, num_rows = list(full), full[-1]
    if case == "negative-start":
        # Row -1 would land just before the buffer.
        starts = [s - 1 for s in full]
    elif case == "fewer-rows":
        starts = exclusive_cumsum([(c + 1) // 2 for c in counts])
        num_rows = starts[-1]
    elif case == "no-rows":
        num_rows = 0
    elif case == "short-buffer":
        num_rows = full[-1] - 3
    else:
        # Sequence 1 has no checkpoint; moving sequence 2's start back two rows
        # gives it rows 2 and 3, which are sequence 0's too.
        assert case == "decreasing-starts" and counts[1] == 0
        starts[2] -= 2
    rows = run(starts, num_rows)
    claims = {}
    for s, c in enumerate(counts):
        for j in range(c):
            r = starts[s] + j
            if 0 <= r < min(starts[s + 1], num_rows):
                claims.setdefault(r, []).append(full[s] + j)
    for r in range(-1, num_rows + 1):
        row = rows[r + 1]
        if r not in claims:
            assert row.isnan().all(), f"row {r} was written"
        elif len(claims[r]) > 1:
            assert row.isfinite().all(), f"row {r} was not written"
        else:
            assert torch.equal(row, canonical[claims[r][0] + 1]), f"row {r}"


def test_single_launch_checkpoints_off_a_line_take_the_two_launches():
    """Checkpoint rows that do not start on a 64 B line keep a call the single
    launch would run on the two launches, whose checkpoints match the fp32
    reference."""
    hk, hv, every = 16, 32, 64
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv, seed=49)
    device = x["q"].device
    scale = HEAD**-0.5
    starts = _checkpoint_cu_starts(lens, every)
    slot = hv * HEAD * HEAD
    base = torch.full((starts[-1] * slot + 4,), float("nan"), device=device)
    rows = base[4:].view(starts[-1], hv, HEAD, HEAD)
    assert rows.data_ptr() % 64 != 0
    args, start = _initial_state("batch", lens, hv, device)
    got = _run(
        x,
        scale=scale,
        checkpoints=_checkpoint_args(rows, starts, every, device),
        **args,
    )
    _expect(got, TWO)
    ref = _reference_checkpoints(x, scale, start, every)
    for s in range(len(lens)):
        for j, expected in enumerate(ref[s]):
            torch.testing.assert_close(
                rows[starts[s] + j].cpu(),
                expected,
                atol=_state_ref_atol(expected),
                rtol=0,
                msg=f"sequence {s}, checkpoint {j}",
            )


@pytest.mark.parametrize(
    "hk, hv, off_line",
    SP["test_single_launch_bf16_checkpoint_rows"]["hk, hv, off_line"],
)
def test_single_launch_bf16_checkpoint_rows(hk, hv, off_line):
    """With a bf16 state, bf16 rows are the fp32 rows of the same path rounded
    once, bit for bit, with the same rows written and the output and final
    state unchanged. The single launch stores them at ratios 2, 4 and 8 on a
    64 B line; ratio 3 or rows off a line take the two launches."""
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv, seed=17)
    device = x["q"].device
    every = 64
    starts = _checkpoint_cu_starts(lens, every)
    slot = hv * HEAD * HEAD

    def rows_of(dtype, shifted):
        pad = 4 if shifted else 0
        base = torch.full(
            ((starts[-1] + 2) * slot + pad,), float("nan"), dtype=dtype, device=device
        )
        rows = base[pad:].view(starts[-1] + 2, hv, HEAD, HEAD)
        assert (rows.data_ptr() % 64 == 0) != shifted
        return rows

    def call(rows):
        args, _ = _initial_state("indices", lens, hv, device, torch.bfloat16)
        return _run(
            x,
            scale=HEAD**-0.5,
            checkpoints=_checkpoint_args(rows[1:-1], starts, every, device),
            **args,
        )

    two = off_line or hv // hk == 3
    bf16_rows = rows_of(torch.bfloat16, off_line)
    got = call(bf16_rows)
    _expect(got, TWO if two else SINGLE)
    fp32_rows = rows_of(torch.float32, two)
    ref = call(fp32_rows)
    _expect(ref, got.path)
    assert _same(got, ref), "bf16 rows changed the output or the final state"
    assert bf16_rows[0].isnan().all() and bf16_rows[-1].isnan().all()
    assert not bf16_rows[1:-1].isnan().any(), "a checkpoint row was not written"
    assert torch.equal(bf16_rows.isnan(), fp32_rows.isnan())
    assert torch.equal(
        bf16_rows.nan_to_num(), fp32_rows.to(torch.bfloat16).nan_to_num()
    ), "bf16 rows are not the fp32 rows rounded once"


def test_single_launch_bf16_checkpoint_rows_need_a_bf16_state():
    """bf16 rows with an fp32 state are rejected."""
    hk, hv = 16, 32
    lens = _filled(RAGGED, hk, hv)
    x = _inputs(lens, hk, hv)
    device = x["q"].device
    starts = _checkpoint_cu_starts(lens, 64)
    rows = _sentinel_rows(starts[-1], hv, device, torch.bfloat16)
    args, _ = _initial_state("batch", lens, hv, device)
    with pytest.raises(
        TypeError, match="bfloat16 state_checkpoints need a bfloat16 state"
    ):
        _run(x, checkpoints=_checkpoint_args(rows[1:-1], starts, 64, device), **args)


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
def test_single_launch_checkpoint_graph_replay():
    """The single launch picks its route and grid from host-known shapes only,
    so a checkpointed call it runs captures in an XPU graph. After q/k/v, the
    gates, the initial states, the offsets and the checkpoint starts are
    rewritten in place (same batch, total and row count, other lengths), a
    replay writes the output, final states and checkpoint rows of an eager
    call bit for bit."""
    hk, hv, every = 16, 32, 64
    capture_block, replay_block = [192, 64, 128], [64, 256, 64]
    lens = _filled(capture_block, hk, hv)
    replay_lens = replay_block * (len(lens) // len(capture_block))
    assert sum(replay_lens) == sum(lens)
    x = _inputs(lens, hk, hv, seed=51)
    device = x["q"].device
    starts = torch.tensor(
        _checkpoint_cu_starts(lens, every), dtype=torch.int64, device=device
    )
    num_rows = int(starts[-1])
    assert _checkpoint_cu_starts(replay_lens, every)[-1] == num_rows
    initial = _initial_state("batch", lens, hv, device)[0]["initial_state"]
    checkpoints = dict(checkpoint_cu_starts=starts, checkpoint_every_n_tokens=every)
    _expect(
        _run(
            x,
            initial_state=initial,
            checkpoints=dict(
                state_checkpoints=_sentinel_rows(num_rows, hv, device)[1:-1],
                **checkpoints,
            ),
        ),
        SINGLE,
    )

    def call(rows):
        return chunk_gated_delta_rule(
            x["q"],
            x["k"],
            x["v"],
            g=x["a"],
            beta=x["b"],
            scale=HEAD**-0.5,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=x["cu"],
            use_qk_l2norm_in_kernel=True,
            use_fused_gdn_gating=True,
            A_log=x["A_log"],
            dt_bias=x["dt_bias"],
            state_checkpoints=rows[1:-1],
            **checkpoints,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        call(_sentinel_rows(num_rows, hv, device))
    torch.xpu.current_stream().wait_stream(side)
    graph_rows = _sentinel_rows(num_rows, hv, device)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        actual = call(graph_rows)

    def replay_matches_eager():
        graph_rows.fill_(float("nan"))
        graph.replay()
        eager_rows = _sentinel_rows(num_rows, hv, device)
        expected = call(eager_rows)
        torch.xpu.synchronize()
        assert not eager_rows[1:-1].isnan().any()
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, atol=0, rtol=0)
        torch.testing.assert_close(
            graph_rows, eager_rows, atol=0, rtol=0, equal_nan=True
        )

    replay_matches_eager()
    fresh = _inputs(replay_lens, hk, hv, seed=53)
    for name in ("q", "k", "v", "a", "b", "cu"):
        x[name].copy_(fresh[name])
    starts.copy_(torch.tensor(_checkpoint_cu_starts(replay_lens, every)))
    initial.copy_(
        _initial_state("batch", replay_lens, hv, device)[0]["initial_state"] * 0.5
    )
    replay_matches_eager()
