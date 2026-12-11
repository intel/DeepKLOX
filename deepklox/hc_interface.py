# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from typing import Optional

import torch

from . import _C


def hc_silu(inputs: torch.Tensor, hc_count: int) -> torch.Tensor:
    return _C.hc_silu(inputs, hc_count)


def hc_gate_mix(
    inputs: torch.Tensor,
    gate: torch.Tensor,
    hc_count: int,
) -> torch.Tensor:
    return _C.hc_gate_mix(inputs, gate, hc_count)


def hc_combine(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    hc_count: int,
) -> torch.Tensor:
    return _C.hc_combine(residual, block_output, injection, hc_count)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: torch.Tensor,
    injection: Optional[torch.Tensor],
    weight: torch.Tensor,
    epsilon: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _C.hc_combine_norm(
        residual,
        block_output,
        injection,
        weight,
        epsilon,
        hc_count,
    )
