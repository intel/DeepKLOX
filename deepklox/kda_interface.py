# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional, Tuple

import torch



def _require_kda() -> None:
    if not hasattr(torch.ops.deepklox, "kda_prefill") or not hasattr(torch.ops.deepklox, "kda_decode"):
        raise RuntimeError(
            "KDA kernels are unavailable; rebuild with "
            "DEEPKLOX_ENABLED_KERNELS including 'kda'"
        )


def kda_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: Optional[float] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    state_indices: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = True,
    out: Optional[torch.Tensor] = None,
    checkpoint_state: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_indices: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``out`` (contiguous, shaped and typed like ``v``) receives the
    attention output in place of a freshly allocated tensor.

    Prefix-cache checkpoints (SGLang / FlashInfer layout): with
    ``checkpoint_state``, ``checkpoint_cu_starts`` and ``checkpoint_indices``
    (passed together, device tensors on ``q.device``), the kernel writes
    periodic checkpoints in the same pass. For every ``j >= 1`` with
    ``j * checkpoint_every_n_tokens <= len_b`` (a positive multiple of 16),
    the state after the first ``j * checkpoint_every_n_tokens`` tokens of
    sequence ``b`` goes to ``checkpoint_state[checkpoint_indices[
    checkpoint_cu_starts[b] + j - 1]]`` (``[N, H, V, K]``, typed like the
    state) when that entry lies before ``checkpoint_cu_starts[b + 1]`` and
    in ``[0, N)``; ``-1`` skips it. Both grid tensors must be int32.
    Checkpoints always run on FlashKDA (CRI), so they need its config
    (bfloat16 inputs, head dim 128, Q/K L2 normalization,
    ``-5 <= lower_bound < 0`` and the default scale). A small fp32-state
    batch then runs on FlashKDA instead of the exact fp32 prefill, so its
    outputs and final state may differ from a call without checkpoints
    within the fast path's tolerance. Destination rows must be distinct
    (sequences store them concurrently) and must not overlap the state slot
    of any sequence in the batch: the final-state store would overwrite
    them. ``out`` and the inputs must lie outside the memory span of
    ``checkpoint_state``.

    Caller contract (values are not checked on the host, no device sync):
    ``cu_seqlens`` is non-decreasing with ``cu_seqlens[0] == 0`` and
    ``cu_seqlens[-1] <= T``; ``state_indices`` entries are distinct slots for
    live sequences in ``[0, pool)`` (out-of-range slots are skipped on the
    generic path only). int64 ``cu_seqlens`` / ``state_indices`` are converted
    to int32; their values must be within int32 range (caller guarantees, not
    validated).
    """
    _require_kda()
    return torch.ops.deepklox.kda_prefill(
        q,
        k,
        v,
        g,
        beta,
        cu_seqlens,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        initial_state,
        state_indices,
        use_qk_l2norm,
        out,
        checkpoint_state,
        checkpoint_cu_starts,
        checkpoint_indices,
        checkpoint_every_n_tokens,
    )


def kda_prefill_with_conv(
    qkv: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_weight_tap_major: torch.Tensor,
    conv_state: torch.Tensor,
    has_initial_state: Optional[torch.Tensor],
    initial_state: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    lower_bound: float,
    v_conv_weight_tap_major: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    checkpoint_state: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_indices: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
) -> torch.Tensor:
    """KDA short conv (q/k/v, SiLU) + KDA prefill (Xe3P).

    Equivalent to ``kda_causal_conv1d`` followed by ``kda_prefill`` with
    ``use_qk_l2norm=True`` and the default scale. Depending on the shape it
    either runs the q/k conv inside FlashKDA's K1, so the convolved q/k never
    reach memory (the fused route), or runs the conv and then ``kda_prefill``
    (the unfused route). The conv results are identical; the recurrence
    matches ``kda_prefill`` under the same backend except that the fused
    route always runs FlashKDA (bfloat16 GEMM operands): with the backend
    unset, a small fp32-state prefill (``T * H <= 4096``), which
    ``kda_prefill`` runs on its exact fp32 recurrence, differs on the fused
    route by FlashKDA's rounding.
    ``flashkda_fused`` / ``flashkda_decomp`` always take the fused route and
    ``default`` never does. With ``DEEPKLOX_KDA_PREFILL_BACKEND`` unset, calls
    FlashKDA declines (e.g. D != 128 or a build without the FlashKDA kernels)
    take the unfused route; with a ``flashkda*`` backend they raise.

    ``qkv`` is the fused ``[T, 3 * H * D]`` q|k|v projection; rows may be
    strided (e.g. a slice of a larger buffer) with ``stride(0)`` a multiple
    of 8, columns dense (``stride(1) == 1``); ``conv_weight_tap_major`` is
    ``[4, >= 3 * H * D]`` from
    ``causal_conv1d_prepare_weight((q_w, k_w, v_w))``; ``conv_state`` is
    bfloat16 ``[slots, 3, >= 3 * H * D]`` (padded rows allowed) indexed by
    ``state_indices`` like ``initial_state``. Both states are updated in
    place, so live sequences need distinct slots: a sequence's new state is
    written in the same launch that reads the old one. Pass
    ``v_conv_weight_tap_major``
    (``conv_weight_tap_major[:, 2 * H * D:3 * H * D]`` made contiguous) to
    skip the per-call slice on the fused route.

    ``has_initial_state`` (``[B]`` bool, ``None``: all False) gates only the
    conv history. The recurrent state is always read from the sequence's
    ``initial_state`` slot, so zero the slots of new sequences first (as
    vLLM does). Sequences whose slot is negative or outside either pool are
    skipped, and empty sequences leave both states untouched.

    ``cu_seqlens`` (int32) is trusted like in
    ``kda_prefill``: it must start at 0, be non-decreasing and end at ``T``.
    Its values are not checked on device (that would need a host sync), so
    a violating ``cu_seqlens`` makes the kernels access rows outside
    ``[0, T)``.

    ``lower_bound`` must be in ``[-5, 0)`` after rounding to fp32.

    Everything is validated before conv_state or initial_state is written:
    invalid arguments raise ``ValueError`` and leave both pools intact.

    Returns the attention output ``[T, H, D]``, written into ``out`` (a
    contiguous bfloat16 ``[T, H, D]`` tensor not overlapping ``qkv``,
    ``conv_state`` or ``initial_state``) when given.

    Prefix-cache checkpoints follow the same FlashInfer/SGLang grid as
    ``kda_prefill``: with ``checkpoint_state``, ``checkpoint_cu_starts``
    and ``checkpoint_indices`` (int32, passed together), the kernel writes
    the state after the first ``j * checkpoint_every_n_tokens`` tokens of
    each sequence (a positive multiple of 16) into
    ``checkpoint_state[checkpoint_indices[checkpoint_cu_starts[b] + j -
    1]]`` in the same pass, for both the fused and unfused routes.
    ``checkpoint_state`` is ``[M, H, D, D]`` with ``initial_state``'s dtype
    and may be the recurrent-state pool itself, as vLLM's prefix cache uses
    it: the destination rows must then be slots other than the batch's
    ``state_indices``. The destination rows must be distinct and must not
    overlap the batch's live slots, ``conv_state``, ``out`` or any input.
    Checkpoints hold the recurrent state only. The conv window to resume
    from checkpoint ``j`` is the last ``W - 1`` raw ``qkv`` rows before it,
    which this op does not modify. When the checkpoint is less than
    ``W - 1`` tokens into the sequence's chunk, the older rows come from
    ``conv_state``, which this op updates in place, so the caller must save
    them before the call (vLLM's ``MambaPrefillCheckpointExporter`` runs
    before it).
    """
    _require_kda()
    if not hasattr(torch.ops.deepklox, "kda_prefill_with_conv"):
        raise RuntimeError(
            "kda_prefill_with_conv is unavailable; rebuild with "
            "DEEPKLOX_ENABLED_KERNELS including 'kda' and 'causal_conv1d'")
    return torch.ops.deepklox.kda_prefill_with_conv(
        qkv,
        g,
        beta,
        cu_seqlens,
        A_log,
        dt_bias,
        conv_weight_tap_major,
        conv_state,
        has_initial_state,
        initial_state,
        state_indices,
        lower_bound,
        v_conv_weight_tap_major,
        out,
        checkpoint_state,
        checkpoint_cu_starts,
        checkpoint_indices,
        checkpoint_every_n_tokens,
    )


def kda_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    lower_bound: Optional[float] = None,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-token KDA decode with in-place ``state`` update.

    Caller contract (values are not checked on the host): ``state_indices``
    entries are slots in ``[0, pool)``; distinct live sequences need distinct
    slots.
    """
    _require_kda()
    return torch.ops.deepklox.kda_decode(
        q,
        k,
        v,
        g,
        beta,
        state,
        state_indices,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        use_qk_l2norm,
        out,
    )


def kda_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    state_indices: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    cu_seqlens: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    lower_bound: Optional[float] = None,
    scale: Optional[float] = None,
    use_qk_l2norm: bool = True,
    null_block_id: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """KDA recurrent step for speculative decoding (MTP verify).

    Matches vLLM ``fused_recurrent_kda`` with spec decoding. Sequence ``n``
    reads its initial state from slot
    ``state_indices[n, num_accepted_tokens[n] - 1]`` (column 0 when
    ``num_accepted_tokens`` is None), runs its tokens with an fp32 state, and
    stores the state after its ``i``-th token to ``state_indices[n, i]``.

    Layouts:
        q/k/v/g: bf16 ``[total, H, D]`` (packed with ``cu_seqlens``, or one
            token per sequence without it) or ``[B, T, H, D]`` (uniform T
            without ``cu_seqlens``; B must be 1 with it). ``[H, D]`` must be
            contiguous; the token stride is free (e.g. slices of a fused qkv).
        beta: raw logits (sigmoid applied in-kernel), bf16 or fp32, same
            leading shape as q without ``D``; the token stride is free.
        state: ``[pool, H, D, D]`` fp32 or bf16, updated in place.
        state_indices: ``[N, num_spec + 1]`` int32/int64.
        A_log: fp32 with ``H`` elements; dt_bias: fp32 with ``H * D``.

    Slots outside ``[0, pool)`` or equal to ``null_block_id`` are invalid: an
    invalid read slot zeroes the sequence output and skips all its stores; an
    invalid write slot only skips that token's store.
    """
    if not hasattr(torch.ops.deepklox, "kda_mtp"):
        raise RuntimeError(
            "kda_mtp is unavailable; rebuild with "
            "DEEPKLOX_ENABLED_KERNELS including 'kda'"
        )
    return torch.ops.deepklox.kda_mtp(
        q,
        k,
        v,
        g,
        beta,
        state,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        A_log,
        dt_bias,
        lower_bound,
        scale,
        use_qk_l2norm,
        null_block_id,
        out,
    )
