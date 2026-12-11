# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The tiles of the GDN recurrent kernels a call launches, read from the profiler's kernel names."""

from __future__ import annotations

import re

import torch

# DecodeTile<GroupSize, VDimPerSG, GrfSize, Prefetch> of decode's four-row tile.
DECODE_TILE_SMALL = (128, 4, 128, 3)


def profiled_kernel_names(fn, *kernels):
    """The names of the kernels ``fn`` launches that contain one of ``kernels`` (empty when
    the profiler records no XPU kernel names in this build), and ``fn``'s result."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.XPU]) as prof:
        result = fn()
        torch.xpu.synchronize()
    names = {e.name for e in prof.events() if any(k in e.name for k in kernels)}
    return names, result


def tiles_in(names, tile_name):
    """The template arguments of every ``tile_name<...>`` in ``names``."""
    return {
        tuple(int(x) for x in m.split(","))
        for n in names
        for m in re.findall(tile_name + r"<(\d+(?:, ?\d+)*)>", n)
    }


def mtp_chunk_shapes(names):
    """The (GroupSize, RowBlocks, GrfSize) of every ``MtpChunkTile`` in ``names`` (its
    StateLoadPolicy argument is not an integer, so ``tiles_in`` cannot read it)."""
    return {
        tuple(int(x) for x in m)
        for n in names
        for m in re.findall(r"MtpChunkTile<(\d+), ?(\d+), ?(\d+),", n)
    }
