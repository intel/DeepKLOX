# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional, Tuple

import torch



def ihc_pre(
    x: torch.Tensor,
    w: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_weight: Optional[torch.Tensor] = None,
    post_rms_eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.deepklox.ihc_pre(
        x,
        w,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
        magnitude,
        rms_weight,
        post_rms_eps,
    )


def ihc_post(
    x: torch.Tensor,
    residual: torch.Tensor,
    H_post: torch.Tensor,
) -> torch.Tensor:
    return torch.ops.deepklox.ihc_post(x, residual, H_post)


def ihc_head(
    x: torch.Tensor,
    w: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
) -> torch.Tensor:
    return torch.ops.deepklox.ihc_head(x, w, hc_scale, hc_base, rms_eps, hc_eps)


def ihc_fused_post_pre(
    xa: torch.Tensor,
    residual: torch.Tensor,
    H_post_in: torch.Tensor,
    w: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    rms_eps: float,
    hc_eps: float,
    magnitude: float,
    rms_weight: Optional[torch.Tensor] = None,
    post_rms_eps: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.deepklox.ihc_fused_post_pre(
        xa,
        residual,
        H_post_in,
        w,
        hc_scale,
        hc_base,
        rms_eps,
        hc_eps,
        magnitude,
        rms_weight,
        post_rms_eps,
    )
