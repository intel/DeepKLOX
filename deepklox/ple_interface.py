# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import torch

from . import _C


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gate and normalize BF16 inputs on one XPU.

    Key/value may have padded rows but need unit inner strides. Hidden states
    and all three norm weights must be contiguous.
    """
    return _C.ple_gate(
        key,
        value,
        hidden,
        norm_key,
        norm_query,
        norm_conv,
        epsilon,
    )
