# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Standalone depthwise causal conv1d (+ SiLU) for linear-attention front ends.

Xe3P (CRI) only. The kernels are the sycl-tla causal conv1d application
(``applications/causal_conv1d``) and work on token-major activations, so the
projection output feeds them without a transpose:

    y[t, c] = act(bias[c] + sum_k w[c, k] * x[t - (W - 1) + k, c])

The taps before a sequence's first token come from its conv state when
``has_initial_state`` says so, and are zero otherwise.

The channel dimension may be split over up to three tensors ("segments"),
which is how KDA's separate q/k/v projections are passed without
concatenating them; segment ``i`` covers the next ``x[i].size(1)`` channels of
the weight, bias and conv state. Segments that are adjacent slices of one
buffer are merged.

Weights are converted once to a tap-major bf16 ``[W, dim]`` tensor with
:func:`causal_conv1d_prepare_weight`; keep that tensor with the layer.

Conv-state pools use vLLM's SD layout ``[slots, W - 1, dim]`` (channels
stride-1, tap 0 the oldest input). The DS layout ``[slots, dim, W - 1]`` is not
supported.

Constraints: bf16 activations, bf16 or float32 state; each segment has a multiple of 32
channels, a 64 B-aligned base and a row stride that is a multiple of 8
elements (32 for the streaming output store); width 2 to 8.

This module does not replace :mod:`deepklox.gdn_interface`'s
``causal_conv1d_fn``/``causal_conv1d_update``, which are the GDN-fused
(QKV split + L2 norm) variants.
"""

from typing import List, Optional, Sequence, Union

import torch


__all__ = [
    "causal_conv1d_prepare_weight",
    "causal_conv1d_varlen",
    "causal_conv1d_varlen_update",
    "kda_causal_conv1d",
]

PAD_SLOT_ID = -1

TensorOrSegments = Union[torch.Tensor, Sequence[torch.Tensor]]


def _require_built(op: str) -> None:
    if not hasattr(torch.ops.deepklox, op):
        raise RuntimeError(
            f"deepklox was built without {op}: the causal_conv1d kernel group "
            "needs DEEPKLOX_ENABLED_KERNELS to include causal_conv1d "
            "(or be 'all')"
        )


def _silu(activation) -> bool:
    if activation in (None, "", False, "none"):
        return False
    if activation in ("silu", "swish", True):
        return True
    raise ValueError(
        f"activation must be 'silu', 'swish', 'none', '' or None, got {activation!r}"
    )


def _as_segments(x: TensorOrSegments, name: str) -> List[torch.Tensor]:
    segs = [x] if isinstance(x, torch.Tensor) else list(x)
    if not 1 <= len(segs) <= 3:
        raise ValueError(f"{name} must be a tensor or 1 to 3 segments, got {len(segs)}")
    return segs


def _alloc_like(segs: List[torch.Tensor], rows: int) -> List[torch.Tensor]:
    return [
        torch.empty(rows, s.size(1), dtype=s.dtype, device=s.device) for s in segs
    ]


def _check_out(out: List[torch.Tensor], segs: List[torch.Tensor], name: str) -> None:
    if [o.size(1) for o in out] != [s.size(1) for s in segs]:
        raise ValueError(
            f"{name}: out segment widths {[o.size(1) for o in out]} must match "
            f"x {[s.size(1) for s in segs]}"
        )


def causal_conv1d_prepare_weight(
    weight: TensorOrSegments,
) -> torch.Tensor:
    """Convert conv weights to the tap-major bf16 layout the kernels read.

    Args:
        weight: ``[dim, W]`` float32 or bfloat16, or a sequence of ``[c_i, W]``
            tensors (one per segment, e.g. KDA's q/k/v conv weights), which are
            concatenated along channels. float32 is rounded to bf16 here, once.

    Returns:
        ``[W, dim]`` bfloat16, contiguous.
    """
    _require_built("causal_conv1d_prepare_weight")
    if not isinstance(weight, torch.Tensor):
        weight = torch.cat(list(weight), dim=0)
    if weight.dim() == 3 and weight.size(1) == 1:  # nn.Conv1d depthwise [dim, 1, W]
        weight = weight.squeeze(1)
    weight = weight.contiguous()
    dim, width = weight.shape
    out = torch.empty(width, dim, dtype=torch.bfloat16, device=weight.device)
    torch.ops.deepklox.causal_conv1d_prepare_weight(weight, out)
    return out


def causal_conv1d_varlen(
    x: TensorOrSegments,
    weight_tap_major: torch.Tensor,
    query_start_loc: torch.Tensor,
    conv_states: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    num_tokens: Optional[int] = None,
    out: Optional[TensorOrSegments] = None,
) -> TensorOrSegments:
    """Prefill / varlen causal conv1d over a packed batch.

    Args:
        x: ``[T, dim]`` bfloat16, or up to three ``[T, c_i]`` segments. Rows may
            be strided (e.g. slices of a fused projection).
        weight_tap_major: ``[W, dim]`` from :func:`causal_conv1d_prepare_weight`.
        query_start_loc: ``[batch + 1]`` int32 cumulative token offsets:
            non-decreasing, starting at 0, ending at most at ``num_tokens``.
            The values are not checked on the host. In the kernel, a sequence
            ``b`` with ``query_start_loc[b] < 0``, ``query_start_loc[b + 1] <
            query_start_loc[b]`` or ``query_start_loc[b] > num_tokens`` is
            skipped: no output rows, its slot is neither read nor written. A
            sequence ending past ``num_tokens`` has its rows below
            ``num_tokens`` written and leaves its slot as it was. Rows before
            ``query_start_loc[0]`` are not written. When the offsets are not
            non-decreasing, the outputs and states of the other sequences are
            unspecified, but only rows in ``[0, num_tokens)`` are written and
            a sequence writes only its own slot.
        conv_states: optional ``[slots, W - 1, dim]`` bfloat16 or float32 pool. When given,
            each sequence's last ``W - 1`` inputs are written back to its slot.
        cache_indices: ``[batch]`` int32 slot per sequence (default: slot ``b``).
            A sequence whose slot is ``pad_slot_id`` writes zero rows and no
            state; with ``conv_states``, so does one whose slot is outside
            ``[0, slots)`` (treated as padding). Live sequences need distinct
            slots: a sequence's new state is written in the same launch that
            reads the old one.
        has_initial_state: ``[batch]`` bool; True reads the slot's history.
            Requires ``conv_states``. Default: every sequence starts fresh.
        bias: optional ``[dim]`` bfloat16.
        activation: ``'silu'``/``'swish'`` or ``None``/``'none'``.
        num_tokens: rows of ``x`` and the output that the launch covers
            (default ``x.size(0)``). Pass the exact count when ``x`` is padded,
            so no empty tiles are launched. A sequence that ends past
            ``num_tokens`` has its rows below it written and leaves its
            ``conv_states`` slot as it was.
        out: optional output with the same segmentation as ``x``.

    Caller contract (values are not checked on the host, no device sync):
    ``query_start_loc`` is non-decreasing from 0 and ends at most at
    ``num_tokens``; each ``cache_indices`` entry is ``pad_slot_id`` or a slot
    in ``[0, slots)``. Without ``cache_indices`` the pool needs ``batch`` slots.

    Returns:
        ``out``, or new contiguous tensor(s) shaped like ``x`` with
        ``num_tokens`` rows. Rows from ``query_start_loc[-1]`` to
        ``num_tokens`` belong to no sequence and are written as zeros when
        the offsets are non-decreasing.
    """
    _require_built("causal_conv1d_varlen_fwd")
    single = isinstance(x, torch.Tensor)
    xs = _as_segments(x, "x")
    rows = xs[0].size(0) if num_tokens is None else int(num_tokens)
    if rows < 0:
        raise ValueError(f"causal_conv1d_varlen: num_tokens must be >= 0, got {rows}")
    ys = _alloc_like(xs, rows) if out is None else _as_segments(out, "out")
    _check_out(ys, xs, "causal_conv1d_varlen")
    if rows > 0:
        torch.ops.deepklox.causal_conv1d_varlen_fwd(
            xs,
            ys,
            weight_tap_major,
            bias,
            conv_states,
            query_start_loc,
            cache_indices,
            has_initial_state,
            rows,
            _silu(activation),
            pad_slot_id,
        )
    return ys[0] if single else ys


def causal_conv1d_varlen_update(
    x: TensorOrSegments,
    conv_state: torch.Tensor,
    weight_tap_major: torch.Tensor,
    conv_state_indices: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    out: Optional[TensorOrSegments] = None,
) -> TensorOrSegments:
    """Single-token decode step; ``conv_state`` is rolled in place.

    Every sequence reads its slot's history, so this is the fast path for a
    pure-decode batch whose sequences all have state. Use
    :func:`causal_conv1d_varlen` when some may not.

    Args:
        x: ``[batch, dim]`` bfloat16, or up to three ``[batch, c_i]`` segments.
        conv_state: ``[slots, W - 1, dim]`` bfloat16 or float32 pool.
        weight_tap_major: ``[W, dim]`` from :func:`causal_conv1d_prepare_weight`.
        conv_state_indices: ``[batch]`` int32 slot per sequence (default: ``b``).
            A pad slot writes neither output nor state; a sequence whose slot
            is outside ``[0, slots)`` writes a zero output row and no state.
        bias, activation, pad_slot_id, out: as in :func:`causal_conv1d_varlen`.

    Caller contract (values are not checked on the host): each
    ``conv_state_indices`` entry is ``pad_slot_id`` or a slot in
    ``[0, slots)``; live sequences need distinct slots.
    """
    _require_built("causal_conv1d_varlen_update")
    single = isinstance(x, torch.Tensor)
    xs = _as_segments(x, "x")
    ys = _alloc_like(xs, xs[0].size(0)) if out is None else _as_segments(out, "out")
    _check_out(ys, xs, "causal_conv1d_varlen_update")
    torch.ops.deepklox.causal_conv1d_varlen_update(
        xs,
        ys,
        weight_tap_major,
        bias,
        conv_state,
        conv_state_indices,
        _silu(activation),
        pad_slot_id,
    )
    return ys[0] if single else ys


def kda_causal_conv1d(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    conv_state: torch.Tensor,
    q_conv_weight: torch.Tensor,
    k_conv_weight: torch.Tensor,
    v_conv_weight: torch.Tensor,
    num_prefills: int,
    num_decodes: int,
    num_spec_decodes: int,
    has_initial_state: Optional[torch.Tensor],
    non_spec_query_start_loc: Optional[torch.Tensor],
    non_spec_token_indx: Optional[torch.Tensor],
    non_spec_state_indices: Optional[torch.Tensor],
    spec_query_start_loc: Optional[torch.Tensor],
    spec_token_indx: Optional[torch.Tensor],
    spec_state_indices: Optional[torch.Tensor],
    num_accepted_tokens: Optional[torch.Tensor],
    num_actual_tokens: int,
    *,
    conv_weight_tap_major: Optional[torch.Tensor] = None,
) -> List[torch.Tensor]:
    """KDA short convolution, call-compatible with vllm-xpu-kernels'
    ``kda_causal_conv1d`` for non-speculative batches.

    q/k/v are convolved as three channel segments of one ``3 * hidden`` conv
    with SiLU, sharing ``conv_state`` ``[slots, W - 1, 3 * hidden]`` (SD
    layout, bfloat16). Decodes and prefills go through one varlen launch, as
    in vLLM: each non-spec sequence reads history iff ``has_initial_state``.
    Rows from the last offset, ``non_spec_query_start_loc[num_prefills +
    num_decodes]``, to ``num_actual_tokens`` are returned as zeros. If that
    offset is beyond ``num_actual_tokens``, rows past ``num_actual_tokens``
    are not processed and the sequence that crosses it does not commit its
    state.

    Pass ``conv_weight_tap_major`` (from :func:`causal_conv1d_prepare_weight`
    on ``(q_conv_weight, k_conv_weight, v_conv_weight)``) to skip the per-call
    weight conversion; the ``*_conv_weight`` tensors are then unused.

    Not supported (raises ``NotImplementedError``): speculative decodes and a
    ``non_spec_token_indx`` gather.

    Raises ``ValueError`` on negative counts, on ``num_actual_tokens > 0``
    without a non-spec sequence, and on a ``non_spec_query_start_loc`` with
    fewer than ``num_prefills + num_decodes + 1`` entries.

    Returns:
        ``[q, k, v]``, each ``[num_actual_tokens, hidden]`` contiguous.
    """
    if num_spec_decodes > 0 or spec_query_start_loc is not None:
        raise NotImplementedError("kda_causal_conv1d: speculative decodes are not supported")
    if non_spec_token_indx is not None:
        raise NotImplementedError("kda_causal_conv1d: non_spec_token_indx is not supported")
    if num_prefills < 0 or num_decodes < 0 or num_spec_decodes < 0 or num_actual_tokens < 0:
        raise ValueError(
            "kda_causal_conv1d: num_prefills, num_decodes, num_spec_decodes and "
            "num_actual_tokens must be >= 0, got "
            f"{num_prefills}, {num_decodes}, {num_spec_decodes}, {num_actual_tokens}"
        )
    batch = num_prefills + num_decodes
    if num_actual_tokens > 0 and batch == 0:
        # The outputs would be returned without ever being written.
        raise ValueError(
            f"kda_causal_conv1d: num_actual_tokens = {num_actual_tokens} but "
            "num_prefills + num_decodes = 0"
        )
    hidden = q_proj.size(1)
    outs = [
        torch.empty(num_actual_tokens, hidden, dtype=q_proj.dtype, device=q_proj.device)
        for _ in range(3)
    ]
    if num_actual_tokens == 0:
        return outs
    if non_spec_query_start_loc is None or non_spec_state_indices is None:
        raise ValueError(
            "kda_causal_conv1d: non-spec batches need non_spec_query_start_loc "
            "and non_spec_state_indices"
        )
    if non_spec_query_start_loc.numel() < batch + 1:
        raise ValueError(
            f"kda_causal_conv1d: non_spec_query_start_loc needs at least {batch + 1} "
            f"entries (num_prefills + num_decodes + 1), got {non_spec_query_start_loc.numel()}"
        )
    if conv_weight_tap_major is None:
        conv_weight_tap_major = causal_conv1d_prepare_weight(
            (q_conv_weight, k_conv_weight, v_conv_weight)
        )
    causal_conv1d_varlen(
        [q_proj, k_proj, v_proj],
        conv_weight_tap_major,
        non_spec_query_start_loc[: batch + 1],
        conv_states=conv_state,
        cache_indices=non_spec_state_indices,
        has_initial_state=has_initial_state,
        activation="silu",
        num_tokens=num_actual_tokens,
        out=outs,
    )
    return outs
