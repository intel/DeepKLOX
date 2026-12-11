# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional

import torch

from . import _C


def moe_scatter_dynamic_quant(
    selected_experts: torch.Tensor,
    moe_weights: torch.Tensor,
    token_to_scatter_offset: torch.Tensor,
    experts_token_count: torch.Tensor,
    experts_token_start: torch.Tensor,
    hidden_states: torch.Tensor,
    experts_smooth_scale: torch.Tensor,
    scatter_tokens: torch.Tensor,
    scatter_per_token_scale: torch.Tensor,
    scatter_tokens_offset: torch.Tensor,
    shared_experts_num: int = 0,
    compact_slot_workspace: Optional[torch.Tensor] = None,
    compact_counter_workspace: Optional[torch.Tensor] = None,
) -> None:
    # Pass preallocated workspaces on hot paths to avoid per-call allocation.
    if compact_slot_workspace is None:
        compact_slot_workspace = torch.empty(
            scatter_tokens.shape[0],
            dtype=torch.int32,
            device=scatter_tokens.device,
        )
    if compact_counter_workspace is None:
        compact_counter_workspace = torch.empty(
            1, dtype=torch.int32, device=scatter_tokens.device
        )
    _C.moe_scatter_dynamic_quant(
        selected_experts,
        moe_weights,
        token_to_scatter_offset,
        experts_token_count,
        experts_token_start,
        hidden_states,
        experts_smooth_scale,
        scatter_tokens,
        scatter_per_token_scale,
        scatter_tokens_offset,
        compact_slot_workspace,
        compact_counter_workspace,
        shared_experts_num,
    )