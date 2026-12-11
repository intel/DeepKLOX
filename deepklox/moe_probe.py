# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Internal probing API for the Xe3 (CRI) MoE grouped GEMM.

Not a production API: _moe_gemm_probe is for benchmarking and testing the
kernel's internal tile-selection knobs, not for application code (use
deepklox.moe_gemm for that). The knobs are MidTiling and MemoryConfig below,
plain Python enums -- the runner's own deepklox::moe::MoeOptions
(csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner/moe_api.hpp) never crosses
into Python. moe_gemm (csrc/grouped_gemm/xe_3/grouped_gemm_xe3.cpp) is the one
place that maps these enums' int values onto MoeOptions; adding a probe knob
later means a field there, a case in that mapping, and an enum (or enum
value) here.
"""
import enum
from typing import Optional

import torch

from .moe_gemm_interface import _moe_gemm


class MidTiling(enum.IntEnum):
    """Mid-expert tiling override (moe_api.hpp's force_mid / force_no_mid):
    AUTO leaves the kernel's own K-gate in charge; FORCE_ON forces mid tiling
    for every mid-sized expert, ignoring the K-gate; FORCE_OFF forces mid OFF
    for every expert (the clean no-mid baseline)."""
    AUTO = 0
    FORCE_ON = 1
    FORCE_OFF = 2


class MemoryConfig(enum.IntEnum):
    """Memory configuration override (moe_api.hpp's MoeOptions::memory_config):
    AUTO detects the memory configuration from the device; SMALL / LARGE force
    that configuration's host tuning."""
    AUTO = 0
    SMALL = 1
    LARGE = 2


def _moe_gemm_probe(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: Optional[torch.Tensor] = None,
    b_scale: Optional[torch.Tensor] = None,
    *,
    m_counts: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    mid_tiling: MidTiling = MidTiling.AUTO,
    memory_config: MemoryConfig = MemoryConfig.AUTO,
    out: Optional[torch.Tensor] = None,
    out_dtype: Optional[torch.dtype] = None,
    uniform_m: Optional[int] = None,
    num_tokens: Optional[int] = None,
    decode: Optional[bool] = None,
    activation: int = 0,
) -> torch.Tensor:
    """MoE grouped GEMM with explicit tile-selection overrides.

    Internal probing only, not a production API -- use deepklox.moe_gemm for
    application code.

    mid_tiling: a MidTiling value (see its docstring); AUTO by default.
    memory_config: a MemoryConfig value (see its docstring); AUTO by default.
    activation: 1 runs the gate/up GEMM (deepklox.moe_gemm activation="silu").
    Every other argument is exactly deepklox.moe_gemm's; see its docstring.
    """
    return _moe_gemm(
        a, b, a_scale, b_scale,
        m_counts=m_counts, bias=bias,
        mid_tiling=int(mid_tiling), memory_config=int(memory_config),
        out=out, out_dtype=out_dtype, uniform_m=uniform_m,
        num_tokens=num_tokens, decode=decode, activation=activation,
    )
