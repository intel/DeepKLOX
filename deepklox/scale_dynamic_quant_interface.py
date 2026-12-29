# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import torch



def scale_dynamic_quant_forward(
    input: torch.Tensor,
    smooth_scale: torch.Tensor,
    out: torch.Tensor,
    per_token_scale: torch.Tensor,
) -> None:
    torch.ops.deepklox.scale_dynamic_quant_forward(
        input,
        smooth_scale,
        out,
        per_token_scale,
    )