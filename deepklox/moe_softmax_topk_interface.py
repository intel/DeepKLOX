# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional

import torch

from . import _C


def moe_softmax_topk(
    topk_weights: torch.Tensor,
    topk_indices: torch.Tensor,
    gating_output: torch.Tensor,
    SoftmaxFunc: int,
    renormalize: bool,
    bias: Optional[torch.Tensor] = None,
) -> None:
    _C.moe_softmax_topk(
        topk_weights,
        topk_indices,
        gating_output,
        SoftmaxFunc,
        renormalize,
        bias,
    )
