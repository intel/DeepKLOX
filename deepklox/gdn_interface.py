# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
#
# GDN (Gated Delta Network) Attention - Python Interface for XPU
#
# This module provides Python-level APIs wrapping GDN kernels in torch.ops.deepklox.
# API names and parameter conventions follow FlashInfer's gdn_prefill.py and
# gdn_decode.py exactly.
#
# Data flow. The mixed-QKV projection feeds the causal convolution
# (``causal_conv1d_fn`` for prefill, ``causal_conv1d_update`` for decode/MTP),
# which emits per-head q/k/v. In parallel, a separate projection produces the
# raw a/b gates, which ``fused_gdn_gating`` turns into g/beta. The convolved
# q/k/v and the g/beta gates then drive the gated-delta-rule core
# (``chunk_gated_delta_rule`` / ``gated_delta_rule_decode`` /
# ``gated_delta_rule_mtp``). Consequently the conv ``dim`` axis carries only
# q/k/v channels; the gates never pass through the conv APIs.

from typing import Optional, Tuple, Union

import math
import torch



_GDN_SYMBOLS = (
    "chunk_gated_delta_rule",
    "gated_delta_rule_decode",
    "gated_delta_rule_decode_with_conv",
    "gated_delta_rule_mtp",
    "fused_gdn_gating",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "chunk_gated_delta_rule_with_conv",
    "gated_delta_rule_verify",
    "gated_delta_rule_verify_state_size",
)

# Dtypes accepted for any `*_indices` / `cu_seqlens`-style index tensor.
_INDEX_DTYPES = (torch.int32, torch.int64)
# Recurrent-state dtypes accepted by `chunk_gated_delta_rule`.
_PREFILL_STATE_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
# Recurrent-state dtypes accepted by the decode/MTP kernels. This is a strict
# subset of _PREFILL_STATE_DTYPES -- float16 state is NOT usable end-to-end
# because the decode/MTP kernels do not implement it.
_RECURRENT_STATE_DTYPES = (torch.float32, torch.bfloat16)
# State dtypes the Xe3p prefill kernels instantiate (csrc/gdn/xe_3/gdn_prefill_xe3.cpp);
# kept apart from the decode/MTP list above so either can change alone.
_XE3P_PREFILL_STATE_DTYPES = (torch.float32, torch.bfloat16)

# Chunk length of the prefill kernels. Xe3p takes any length; head dims must be
# whole multiples.
_PREFILL_CHUNK_SIZE = 64
# chunk_gated_delta_rule stores state checkpoints at chunk ends, so
# checkpoint_every_n_tokens must be a multiple of this.
GDN_PREFILL_CHECKPOINT_ALIGNMENT = _PREFILL_CHUNK_SIZE
# The kernels that store checkpoints are compiled at this head_size only.
_PREFILL_CHECKPOINT_HEAD_SIZE = 2 * _PREFILL_CHUNK_SIZE
# Largest Xe3p prefill head_size (K): three resident 64-wide state tiles.
_PREFILL_MAX_HEAD_SIZE = 3 * _PREFILL_CHUNK_SIZE


def _prefill_backend(device: Optional[torch.device] = None) -> Optional[str]:
    """Return "xe3p", or None when the device is not a supported one.

    ``torch.ops.deepklox.is_xe3p`` binds the ``is_xe3p_arch`` helper in ``csrc/utils.h``, the one
    the C++ dispatch itself calls, so this always names the backend the call
    will reach. ``is_xe3p_arch`` is false in a build without the Xe3p kernels.
    A device without an index (or none at all) means the current XPU device, as
    it does for tensor allocation and for the C++ dispatch.
    """
    if not torch.xpu.is_available():
        return None
    args = () if device is None or device.index is None else (device.index,)
    if torch.ops.deepklox.is_xe3p(*args):
        return "xe3p"
    return None


_GDN_AVAILABLE = False


def _check_available():
    # Once the symbols are found they stay found; skip the per-call lookups.
    global _GDN_AVAILABLE
    if _GDN_AVAILABLE:
        return
    missing = [s for s in _GDN_SYMBOLS if not hasattr(torch.ops.deepklox, s)]
    if missing:
        raise RuntimeError(
            "GDN kernels are not available in torch.ops.deepklox (missing: "
            f"{', '.join(missing)}). Build with DEEPKLOX_ENABLED_KERNELS "
            "including 'gdn'."
        )
    _GDN_AVAILABLE = True


def _fmt_dtypes(dtypes) -> str:
    return "/".join(str(d).replace("torch.", "") for d in dtypes)


def _check_dtype(name: str, tensor: torch.Tensor, allowed) -> None:
    if tensor.dtype not in allowed:
        raise TypeError(
            f"{name} must be {_fmt_dtypes(allowed)}, got {tensor.dtype}"
        )


def _resolve_scale(scale: Optional[float], head_size: int, op: str) -> float:
    """Resolve the attention scale, rejecting the ambiguous ``0.0``.

    The C++ layer treats ``scale == 0.0`` as a "use the default" sentinel, so
    silently accepting it would give the caller ``1/sqrt(head_size)`` instead of
    the zero scale they asked for. Reject it explicitly instead.
    """
    if scale is None:
        return 1.0 / math.sqrt(head_size)
    scale = float(scale)
    if scale == 0.0:
        raise ValueError(
            f"{op}: scale=0.0 is not supported -- the kernel interprets 0.0 as "
            "the 'use default' sentinel. Pass scale=None to get "
            "1/sqrt(head_size), or a non-zero value."
        )
    return scale


def _check_state_slot_layout(
    name: str,
    state: torch.Tensor,
    value_size: int,
    head_size: int,
) -> None:
    """Assert each pool slot is a row-major ``[HV, V, K]`` block.

    The recurrent kernels index the pool axis (dim 0) through ``stride(0)``, so
    the pool itself may be strided/paged, but they address elements *within* a
    slot with hard-coded row-major arithmetic. A slot-internal layout that is
    merely "K-contiguous" would read and write the wrong addresses without any
    error, so validate the full stride triple here.
    """
    expected = (value_size * head_size, head_size, 1)
    if tuple(state.stride()[1:]) != expected:
        raise ValueError(
            f"{name} must be row-major contiguous within each pool slot: "
            f"expected strides[1:] == {expected} for [HV, V={value_size}, "
            f"K={head_size}], got {tuple(state.stride())}. The pool axis "
            "(dim 0) may be strided, the slot interior may not."
        )


def _check_recurrent_gates(
    op: str,
    use_fused_gdn_gating: bool,
    q: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: Optional[torch.Tensor],
    dt_bias: Optional[torch.Tensor],
) -> None:
    """Validate the gate arguments of the decode and MTP ops.

    Fused gating (default): ``a``/``b`` are the raw projections in ``q``'s dtype
    and ``A_log``/``dt_bias`` are required. Precomputed gates
    (``use_fused_gdn_gating=False``): ``a`` is the decay ``g`` in exp space and
    ``b`` the post-sigmoid ``beta``, both float32, and ``A_log``/``dt_bias``
    must be None.
    """
    if use_fused_gdn_gating:
        if A_log is None or dt_bias is None:
            raise ValueError(
                f"{op}: A_log and dt_bias are required with fused gating; pass "
                "use_fused_gdn_gating=False to give precomputed g/beta in a/b"
            )
        for name, t in (("a", a), ("b", b)):
            if t.dtype is not q.dtype:
                raise TypeError(
                    f"{name} must have the same dtype as q ({q.dtype}), got "
                    f"{t.dtype}. This op consumes the raw gate projections, not "
                    "the float32 output of fused_gdn_gating (pass "
                    "use_fused_gdn_gating=False for those)."
                )
        return
    if A_log is not None or dt_bias is not None:
        raise ValueError(
            f"{op}: use_fused_gdn_gating=False takes precomputed g and beta in "
            "a and b; A_log and dt_bias must be None"
        )
    for name, t in (("a (the decay g)", a), ("b (beta)", b)):
        if t.dtype is not torch.float32:
            raise TypeError(
                f"{op}: with use_fused_gdn_gating=False, {name} must be "
                f"float32, got {t.dtype}"
            )


# Output-gate activations accepted by the fused gated RMSNorm path.
_GATED_NORM_ACTIVATIONS = ("silu", "sigmoid")


def _check_fused_norm_args(
    op: str,
    use_fused_gated_rmsnorm: bool,
    output_gate: Optional[torch.Tensor],
    norm_weight: Optional[torch.Tensor],
    norm_activation: str,
    q: torch.Tensor,
    value_size: int,
) -> None:
    """Validate the optional fused gated-RMSNorm output arguments.

    ``use_fused_gated_rmsnorm`` is the single switch: when ``False`` (default)
    the kernel returns the raw delta-rule output and the caller applies
    ``RMSNormGated`` externally, and the fusion tensors must be left unset. When
    ``True`` the kernel applies, per output token, an RMS norm over the last
    ``V`` (``value_size``) axis scaled by ``norm_weight`` followed by the
    ``norm_activation`` output gate ``act(output_gate)`` -- matching vLLM's
    ``fused_gdn_decode_post_conv_mtp`` (``norm_before_gate=True``) -- and both
    ``output_gate`` and ``norm_weight`` are required.

    Args:
        op: Caller name for error messages.
        use_fused_gated_rmsnorm: Master switch for the fused output stage.
        output_gate: The ``z`` output gate, same shape/dtype as the op output
            (``[..., HV, V]``).
        norm_weight: RMSNorm weight ``[V]``, float32/bfloat16.
        norm_activation: Output-gate activation, ``"silu"`` or ``"sigmoid"``.
        q: Query tensor, used to match ``output_gate`` dtype.
        value_size: Value head dim ``V`` the norm reduces over.
    """
    if not use_fused_gated_rmsnorm:
        if output_gate is not None or norm_weight is not None:
            raise ValueError(
                f"{op}: output_gate/norm_weight are only used when "
                "use_fused_gated_rmsnorm=True; pass use_fused_gated_rmsnorm=True "
                "to enable the fused gated RMSNorm, or drop these tensors"
            )
        return
    if output_gate is None or norm_weight is None:
        raise ValueError(
            f"{op}: use_fused_gated_rmsnorm=True requires both output_gate and "
            f"norm_weight; got "
            f"output_gate={'set' if output_gate is not None else 'None'}, "
            f"norm_weight={'set' if norm_weight is not None else 'None'}"
        )
    if norm_activation not in _GATED_NORM_ACTIVATIONS:
        raise ValueError(
            f"{op}: norm_activation must be one of {_GATED_NORM_ACTIVATIONS}, "
            f"got {norm_activation!r}"
        )
    if output_gate.dtype is not q.dtype:
        raise TypeError(
            f"{op}: output_gate must have the same dtype as q ({q.dtype}), got "
            f"{output_gate.dtype}"
        )
    _check_dtype(f"{op} norm_weight", norm_weight, _RECURRENT_STATE_DTYPES)
    if norm_weight.dim() != 1 or norm_weight.size(0) != value_size:
        raise ValueError(
            f"{op}: norm_weight must be 1D [V={value_size}], got "
            f"{tuple(norm_weight.shape)}"
        )


def _check_qkv_split_args(
    apply_qkv_split: bool,
    num_q_heads: int,
    num_k_heads: int,
    num_v_heads: int,
    head_q_dim: int,
    head_k_dim: int,
    head_v_dim: int,
    dim: int,
    op: str,
) -> None:
    """Validate the Q/K/V split geometry (also needed when not splitting)."""
    sizes = {
        "num_q_heads": num_q_heads,
        "num_k_heads": num_k_heads,
        "num_v_heads": num_v_heads,
        "head_q_dim": head_q_dim,
        "head_k_dim": head_k_dim,
        "head_v_dim": head_v_dim,
    }
    unset = [n for n, val in sizes.items() if val <= 0]
    if unset:
        raise ValueError(
            f"{op}: the Q/K/V geometry is always required (it defines the "
            f"channel split of `dim`), but {', '.join(unset)} <= 0. "
            "apply_qkv_split only selects the output layout."
        )
    expected = (
        num_q_heads * head_q_dim
        + num_k_heads * head_k_dim
        + num_v_heads * head_v_dim
    )
    if expected != dim:
        raise ValueError(
            f"{op}: q/k/v channel sizes must sum to dim={dim}, but "
            f"{num_q_heads}*{head_q_dim} + {num_k_heads}*{head_k_dim} + "
            f"{num_v_heads}*{head_v_dim} == {expected}. Note that `dim` carries "
            "only q/k/v -- the a/b gates never pass through the conv APIs."
        )


def _chunk_prefill_unsupported_reason(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor],
    beta: Optional[torch.Tensor],
    cu_seqlens: torch.Tensor,
    use_qk_l2norm_in_kernel: bool,
    initial_state: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
) -> Optional[str]:
    """Return why ``chunk_gated_delta_rule`` cannot run, or None if it can.

    Mirrors the ``can_run_chunk_gated_delta_rule`` of whichever backend the
    device dispatches to. Everything except the architecture probe is checkable
    from Python, so report it here with an actionable message instead of letting
    the caller hit a generic C++ "unsupported configuration" error.
    """
    if q.dim() != 3 or k.dim() != 3 or v.dim() != 3:
        return (
            "q/k/v must be 3D [total_seq_len, heads, dim], got "
            f"{tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}"
        )
    head_size = q.size(2)
    value_size = v.size(2)
    num_k_heads = k.size(1)
    num_v_heads = v.size(1)
    if g is None or beta is None:
        return (
            "g and beta are required. The all-ones fallbacks (DeltaNet / GLA "
            "degenerate modes) are not implemented; build them with "
            "fused_gdn_gating or pass explicit tensors"
        )
    if q.size(1) != num_k_heads:
        return (
            f"GQA is not implemented for prefill: num_q_heads ({q.size(1)}) "
            f"must equal num_k_heads ({num_k_heads})"
        )
    if num_v_heads % num_k_heads != 0:
        return (
            f"num_v_heads ({num_v_heads}) must be divisible by num_k_heads "
            f"({num_k_heads})"
        )

    backend = _prefill_backend(q.device)
    if backend == "xe3p":
        if q.dtype is not torch.bfloat16:
            return (
                f"only bfloat16 q/k/v is implemented, got {q.dtype}; cast "
                "q/k/v to bfloat16"
            )
        chunk = _PREFILL_CHUNK_SIZE
        if head_size % chunk != 0 or value_size % chunk != 0:
            return (
                f"head_size and value_size must be multiples of {chunk}, got "
                f"head_size={head_size}, value_size={value_size}"
            )
        # The kernels keep a k row's state tiles resident: kMaxDkTiles in
        # xe35_chunk_gated_delta_rule_kernels.hpp.
        if head_size > _PREFILL_MAX_HEAD_SIZE:
            return (
                f"head_size must be <= {_PREFILL_MAX_HEAD_SIZE}, got "
                f"head_size={head_size}"
            )
        # cu_seqlens must be non-decreasing and span exactly [0, q.size(0)]:
        # a nonzero start leaves output rows unwritten, and a decreasing entry
        # overlaps sequences or runs one past the end. Reading it back stalls
        # the host, so it is checked only from a caller's cu_seqlens_cpu; a
        # single sequence is taken to span all of q, and the C++ adapter
        # passes the kernels [0, q.size(0)] in place of its values.
        if cu_seqlens.size(0) < 2:
            return "cu_seqlens must have at least one sequence"
        if cu_seqlens.size(0) > 2 and cu_seqlens_cpu is not None:
            bounds = cu_seqlens_cpu.tolist()
            if bounds[0] != 0 or bounds[-1] != q.size(0):
                return (
                    "cu_seqlens must start at 0 and end at q.size(0) "
                    f"({q.size(0)}), got {bounds[0]} and {bounds[-1]}"
                )
            seq_lens = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
            if any(n < 0 for n in seq_lens):
                return f"cu_seqlens must be non-decreasing, got lengths {seq_lens}"
        # Only dtypes the op accepts at all: anything else is a TypeError from
        # _check_dtype below, and must not look like a fallback-able gap.
        state = output_state if output_state is not None else initial_state
        if (
            state is not None
            and state.dtype in _PREFILL_STATE_DTYPES
            and state.dtype not in _XE3P_PREFILL_STATE_DTYPES
        ):
            return (
                f"only float32 and bfloat16 state are implemented, got "
                f"{state.dtype}; the Xe3p kernels instantiate those two"
            )
    return None


def fused_gdn_gating(
    A_log: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Fuse the raw GDN gate projections into the prefill gate tensors.

    Computes, elementwise over ``[total_tokens, num_heads]``::

        g    = exp(-exp(A_log) * softplus(a + dt_bias, softplus_beta,
                                          softplus_threshold))
        beta = sigmoid(b)

    Prefill-only: ``chunk_gated_delta_rule`` consumes the ``(g, beta)`` produced
    here, while the decode/MTP ops take the raw ``a``/``b``/``A_log``/``dt_bias``
    and gate in-kernel. Callers who only want to feed the result straight into
    prefill should pass ``use_fused_gdn_gating=True`` there instead, which folds
    this same math into the prefill call and, on Xe3p, skips the gate tensors
    entirely.

    ``g`` is in **exp (decay) space**, values in ``(0, 1]``. FLA/vLLM use
    log-space ``g``; such callers must pass ``torch.exp(g)`` downstream.

    Args:
        A_log: Per-head log decay ``[num_heads]``, float32/float16/bfloat16
            (upcast internally), contiguous.
        a: Raw decay projection ``[total_tokens, num_heads]``,
            float32/float16/bfloat16, contiguous, same dtype as ``b``.
        b: Raw update-gate projection, same shape and dtype as ``a``.
        dt_bias: Per-head softplus bias ``[num_heads]``, dtype rules as
            ``A_log``, contiguous.
        softplus_beta: Softplus ``beta``, must be ``> 0``. Default: 1.0.
        softplus_threshold: Above ``beta * x > threshold`` the softplus
            degenerates to the identity (overflow guard). Default: 20.0.

    Returns:
        ``(g, beta)``, newly allocated, **float32**, contiguous,
        ``[total_tokens, num_heads]``.
    """
    _check_available()

    if softplus_beta <= 0.0:
        raise ValueError(f"softplus_beta must be > 0, got {softplus_beta}")
    if a.dim() != 2:
        raise ValueError(f"a must be 2D [total_tokens, num_heads], got {tuple(a.shape)}")
    if b.shape != a.shape:
        raise ValueError(
            f"b must have the same shape as a ({tuple(a.shape)}), got {tuple(b.shape)}"
        )
    if b.dtype is not a.dtype:
        raise TypeError(
            f"a and b must have the same dtype, got {a.dtype} and {b.dtype}"
        )
    num_heads = a.size(1)
    for name, t in (("A_log", A_log), ("dt_bias", dt_bias)):
        if t.dim() != 1 or t.size(0) != num_heads:
            raise ValueError(
                f"{name} must be 1D [num_heads={num_heads}], got {tuple(t.shape)}"
            )

    return tuple(torch.ops.deepklox.fused_gdn_gating(
        A_log,
        a,
        b,
        dt_bias,
        softplus_beta,
        softplus_threshold,
    ))


def prepack_causal_conv1d_weight(weight: torch.Tensor) -> torch.Tensor:
    r"""Prepack a conv weight once, at load time, for the conv ops.

    The Xe3p conv kernels read the weight tap-major, ``[W, dim]``, while the
    model keeps vLLM's ``[dim, W]``. Pass the result as ``weight_tap_major`` to
    :func:`causal_conv1d_fn` and :func:`causal_conv1d_update`, next to the
    original ``weight``, so they skip the per-call transpose. Recompute it
    whenever ``weight`` changes.

    Args:
        weight: ``[dim, W]`` conv weight.

    Returns:
        ``weight.t().contiguous()``, ``[W, dim]``.
    """
    if weight.dim() != 2:
        raise ValueError(f"weight must be 2D [dim, W], got {tuple(weight.shape)}")
    return weight.t().contiguous()


def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    conv_states: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    apply_qkv_split: bool = False,
    num_q_heads: int = 0,
    num_k_heads: int = 0,
    num_v_heads: int = 0,
    head_q_dim: int = 0,
    head_k_dim: int = 0,
    head_v_dim: int = 0,
    apply_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    query_start_loc_cpu: Optional[torch.Tensor] = None,
    weight_tap_major: Optional[torch.Tensor] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    r"""Prefill causal conv1d over a packed variable-length batch.

    Depthwise causal conv1d of width ``W = weight.size(1)`` (``taps = W - 1``),
    optional SiLU, optional q/k L2 norm, optional per-head q/k/v split.

    Sequence ``s`` owns tokens ``[query_start_loc[s], query_start_loc[s+1])``.
    Output token ``t`` reads the ``taps`` preceding inputs of the **same**
    sequence; the start is zero-padded unless ``has_initial_state[s]``, in which
    case history comes from ``conv_states[cache_indices[s]]``. Afterwards each
    sequence's last ``taps`` **inputs** are written back to its slot so a
    subsequent ``causal_conv1d_update`` can continue the stream.

    Channels: ``dim = num_q_heads*head_q_dim + num_k_heads*head_k_dim +
    num_v_heads*head_v_dim``, laid out ``[q | k | v]``. The a/b gates are not
    part of ``dim``.

    Neither ``x`` nor ``conv_states`` need be contiguous -- both are addressed
    through their real strides, so channel-major ``x`` (strides
    ``[total_tokens, 1]``), channel-last ``x`` (strides ``[1, dim]``) and a
    paged ``as_strided`` state pool are all accepted without a copy.

    Args:
        x: Packed conv input, logical ``[dim, total_tokens]``,
            float16/bfloat16, any stride layout.
        weight: Depthwise weights ``[dim, W]``, dtype of ``x``,
            ``2 <= W <= 16``.
        bias: Per-channel bias ``[dim]``, dtype of ``x``, or None.
            Default: None.
        activation: ``"silu"``/``"swish"`` to apply SiLU; None or ``""`` for
            none. Anything else is rejected. Default: ``"silu"``.
        conv_states: Conv-state pool ``[pool_size, dim, taps]``, dtype of ``x``;
            Xe3p also accepts a float32 pool for bfloat16 ``x`` (the history
            is read rounded to bfloat16, as :func:`causal_conv1d_update` reads
            it, and the inputs are written back exactly). **Mutated in place**
            even when the return value is discarded. Required whenever
            ``has_initial_state`` or ``cache_indices`` is used. Default: None.
        cache_indices: Per-sequence pool slot ids ``[num_seqs]``, **int32**,
            contiguous. If None, sequence ``s`` uses row ``s``. Live sequences
            need distinct slots: a sequence's new state is written in the same
            launch that reads the old one. Default: None.
        has_initial_state: ``[num_seqs]`` bool. True means prepend the slot's
            ``taps`` history columns; otherwise zero-pad. Default: None (with
            ``conv_states``, every sequence reads its slot's history; without,
            all sequences start from zero).
        query_start_loc: Cumulative token counts ``[num_seqs + 1]``, **int32**,
            contiguous. **Required** -- no rectangular mode. Default: None
            (rejected).
        apply_qkv_split: Selects the **output layout only**; does NOT gate the
            L2 norm. Default: False.
        num_q_heads: Query head count. Required (> 0) regardless of
            ``apply_qkv_split`` -- it defines the channel split of ``dim``.
        num_k_heads: Key head count. Required (> 0).
        num_v_heads: Value head count. Required (> 0).
        head_q_dim: Per-head query width in ``[1, 256]``. Required (> 0).
        head_k_dim: Per-head key width in ``[1, 256]``. Required (> 0).
        head_v_dim: Per-head value width. Required (> 0).
        apply_l2norm: L2-normalize each q and k head (v untouched). Orthogonal
            to ``apply_qkv_split``. Default: False.
        l2norm_eps: Epsilon before the reciprocal square root, ``> 0``.
            Default: 1e-6.
        query_start_loc_cpu: Host copy of ``query_start_loc``, same shape. On
            Xe3p the offsets of a multi-sequence batch are checked from it.
            Without it they are trusted and never read back to the host, so
            the call does not sync and can be captured in an XPU graph; set
            ``DEEPKLOX_GDN_VALIDATE=1`` to check them from a host copy of the
            device tensor (one sync per call). Default: None.
        weight_tap_major: ``weight`` prepacked once by
            :func:`prepack_causal_conv1d_weight`, ``[W, dim]``. The Xe3p
            kernels read the weight in that layout, so without it they
            transpose ``weight`` on every call. ``weight`` is still required.
            Default: None.

    Returns:
        ``apply_qkv_split=True``: token-major ``(q, k, v)`` of shapes
        ``[total_tokens, num_*_heads, head_*_dim]``, dtype of ``x``. Otherwise a
        single tensor with the same shape **and stride layout** as ``x``.

    Raises:
        RuntimeError: On Xe3p, a configuration outside the adapter's support
            (including no split, non-bf16 input, an incompatible input/state
            layout, ``query_start_loc`` that does not run from 0 to
            ``total_tokens`` without decreasing (checked only from
            ``query_start_loc_cpu`` or under ``DEEPKLOX_GDN_VALIDATE=1``), or
            width 8 with fused L2 norm). Sequence lengths need not be multiples of 64. The error
            describes the supported configuration and the input.

    Caller contract:
        values of cache_indices/query_start_loc are not validated on the host (no device sync);
        slot ids and offsets must lie within the corresponding pool or token
        range, otherwise the kernel reads or writes out of bounds.
    """
    _check_available()

    if query_start_loc is None:
        raise ValueError(
            "causal_conv1d_fn: query_start_loc is required -- this op only "
            "supports the packed variable-length layout."
        )
    if activation not in (None, "", "silu", "swish"):
        raise ValueError(
            f"causal_conv1d_fn: activation must be 'silu', 'swish', '' or None,"
            f" got {activation!r}"
        )
    if l2norm_eps <= 0.0:
        raise ValueError(f"l2norm_eps must be > 0, got {l2norm_eps}")
    if x.dim() != 2:
        raise ValueError(
            f"x must be 2D [dim, total_tokens], got {tuple(x.shape)}"
        )
    _check_qkv_split_args(
        apply_qkv_split, num_q_heads, num_k_heads, num_v_heads,
        head_q_dim, head_k_dim, head_v_dim, x.size(0), "causal_conv1d_fn",
    )
    if weight.dim() != 2 or not (2 <= weight.size(1) <= 16):
        raise ValueError(
            "weight must be 2D [dim, W] with 2 <= W <= 16, got "
            f"{tuple(weight.shape)}"
        )
    if query_start_loc.dtype is not torch.int32:
        raise TypeError(
            f"query_start_loc must be int32, got {query_start_loc.dtype}"
        )
    if cache_indices is not None:
        if cache_indices.dtype is not torch.int32:
            raise TypeError(
                f"cache_indices must be int32, got {cache_indices.dtype}"
            )
        if conv_states is None:
            raise ValueError(
                "cache_indices requires conv_states (it selects rows of the pool)"
            )
    if has_initial_state is not None and conv_states is None:
        raise ValueError(
            "has_initial_state requires conv_states (there is no history to read)"
        )
    if query_start_loc_cpu is not None and (
        query_start_loc_cpu.device.type != "cpu"
        or query_start_loc_cpu.shape != query_start_loc.shape
    ):
        raise ValueError(
            "causal_conv1d_fn: query_start_loc_cpu must be a host tensor shaped "
            f"like query_start_loc {tuple(query_start_loc.shape)}"
        )

    results = torch.ops.deepklox.causal_conv1d_fn(
        x, weight, bias, activation or "", conv_states, cache_indices,
        has_initial_state, query_start_loc, apply_qkv_split, num_q_heads,
        num_k_heads, num_v_heads, head_q_dim, head_k_dim, head_v_dim,
        apply_l2norm, l2norm_eps, query_start_loc_cpu, weight_tap_major,
    )
    if apply_qkv_split:
        return tuple(results)
    return results[0]


_CONV_PLACEMENTS = ("chunk_kernels", "separate_kernel")
_LAUNCH_MODES = ("auto", "single", "two")


def _check_launch_mode(op: str, launch_mode: str) -> None:
    if launch_mode not in _LAUNCH_MODES:
        raise ValueError(
            f"{op}: launch_mode must be one of {_LAUNCH_MODES}, got {launch_mode!r}"
        )


def chunk_gated_delta_rule_with_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    mixed_ba: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    initial_state: Optional[torch.Tensor] = None,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    conv_placement: str = "chunk_kernels",
    round_v: bool = True,
    query_start_loc_cpu: Optional[torch.Tensor] = None,
    weight_tap_major: Optional[torch.Tensor] = None,
    launch_mode: str = "auto",
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""GDN prefill from the conv input: causal conv1d, then the chunked delta rule.

    Computes what :func:`causal_conv1d_fn` (``apply_qkv_split=True``, no L2
    norm) followed by :func:`chunk_gated_delta_rule`
    (``use_qk_l2norm_in_kernel=True``, ``use_fused_gdn_gating=True``) compute,
    in one call. Xe3p only.

    With ``conv_placement="chunk_kernels"`` the conv runs inside the two chunk
    kernels: launch 1 convolves q/k and launch 2 convolves v straight from
    ``x``, so there are two launches in all and v is never written to memory.
    The kernels run the conv as its own kernel instead, with the same results,
    wherever that cannot run or would be slower: conv width above 4,
    ``head_k_dim`` above 128, an ``x`` row pitch that is not a multiple of 64
    bytes, fewer ``chunks x num_k_heads`` than launch 1's work-groups, half
    or more of the chunk rows padding (known with ``query_start_loc_cpu`` or
    one sequence), or too few sequences x heads (counted by the longest
    sequence when ``query_start_loc_cpu`` is given).
    ``"separate_kernel"`` always runs the conv as its own kernel.

    With ``"chunk_kernels"``, ``launch_mode="auto"`` and ``round_v=True`` the
    op may instead run the conv as its own kernel, followed by the one-launch
    prefill, or by the recurrent kernel for prefills of a few tokens. It does
    so only with ``head_k_dim == head_v_dim == 128``,
    16 k-heads at V/K ratio 2, 3, 4 or 8 or 8 k-heads at ratio 3 (a bfloat16
    state at ratios 2 and 3 only), and sequences of similar length that are
    short for their batch, and the one-launch prefill only with an
    ``initial_state``; long sequences and large batches keep the chunk
    kernels. At V/K ratio 2 with 4 or 8 k-heads, or 16 with a bfloat16 state, and
    a bfloat16 ``conv_states``, short sequences (the longest known from
    ``query_start_loc_cpu`` or one sequence) may run the conv inside the
    one-launch prefill instead, one launch in all, also without an
    ``initial_state``; that matches the conv kernel followed by the one-launch
    prefill bit for bit. The choice uses only shapes, dtypes and
    ``query_start_loc_cpu``, so a captured XPU graph keeps it. The result matches the chunk kernels'
    within bfloat16 tolerance; the conv state is identical.

    Args:
        x: Packed conv input, logical ``[dim, total_tokens]`` with channels
            stride-1, vLLM's ``mixed_qkv.transpose(0, 1)``, bfloat16. ``dim =
            2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim``, laid out
            ``[q | k | v]``. Row pitch a multiple of 16 bytes, base 64-byte
            aligned.
        weight: Depthwise weights ``[dim, W]``, bfloat16, ``2 <= W <= 8``.
        mixed_ba: Raw gate projections ``[total_tokens, 2 * num_v_heads]``,
            bfloat16, contiguous: ``b`` for every v-head, then ``a`` (vLLM's
            ``in_proj_ba`` output). Gating is always computed in the kernels.
        A_log: Per-head log decay ``[num_v_heads]``.
        dt_bias: Per-head softplus bias ``[num_v_heads]``.
        conv_states: Conv-state pool ``[pool_size, dim, W - 1]``, bfloat16 or
            float32, channel stride 1, **rolled in place**, as in
            :func:`causal_conv1d_fn`.
        query_start_loc: Cumulative token counts ``[num_seqs + 1]``, **int32**,
            contiguous, from 0 to ``total_tokens``.
        num_k_heads, num_v_heads, head_k_dim, head_v_dim: Head layout;
            ``num_q_heads == num_k_heads``, ``head_q_dim == head_k_dim``.
            ``head_k_dim`` and ``head_v_dim`` are multiples of 64,
            ``head_k_dim <= 192``.
        bias: Per-channel conv bias ``[dim]``, bfloat16, or None.
        activation: ``"silu"``/``"swish"`` or None/``""``. Default: ``"silu"``.
        cache_indices: ``conv_states`` slot per sequence ``[num_seqs]``,
            int32. None means slot ``s``. Must not hold ``PAD_SLOT_ID``: the
            chunk kernels take no padded sequences. Live sequences need
            distinct slots: a sequence's new state is written in the same
            launch that reads the old one.
        has_initial_state: ``[num_seqs]`` bool. False starts the sequence from
            zeros for both the conv history and the recurrent state. None
            means every sequence continues both.
        initial_state: Recurrent state ``[num_seqs, num_v_heads, head_v_dim,
            head_k_dim]``, float32 or bfloat16, contiguous, read only. None starts every
            sequence from zeros.
        output: Pre-allocated ``[total_tokens, num_v_heads, head_v_dim]``,
            bfloat16, contiguous. Allocated if None.
        output_state: Pre-allocated end-of-sequence state, shaped like
            ``initial_state``, same dtype as ``initial_state`` (float32 or bfloat16),
            contiguous. Allocated if None, in ``initial_state``'s dtype (float32 without it).
        scale: Query scale. None selects ``1 / sqrt(head_k_dim)``.
        softplus_beta, softplus_threshold: As in
            :func:`chunk_gated_delta_rule`.
        conv_placement: ``"chunk_kernels"`` (default) or
            ``"separate_kernel"``; see above.
        round_v: ``"chunk_kernels"`` only. True (default) rounds the in-kernel
            v to bfloat16 as the separate conv stores it, so q, k, v and the
            conv state match ``"separate_kernel"`` bit for bit. False keeps v
            in fp32: one rounding fewer, still
            within bfloat16 tolerance.
        query_start_loc_cpu: Host copy of ``query_start_loc``. The offsets of a
            multi-sequence batch are checked from it (without it they are
            trusted and not read back unless ``DEEPKLOX_GDN_VALIDATE=1``, as in
            :func:`causal_conv1d_fn`), and the chunk-padded total is taken from it
            exactly, which the in-kernel conv's size rule reads. Without it a
            batch of several sequences is sized by an upper bound (up to one
            chunk more per sequence) and keeps the chunk kernels; a single
            sequence routes as with it. Default: None.
        weight_tap_major: ``weight`` prepacked by
            :func:`prepack_causal_conv1d_weight`; otherwise it is transposed on
            every call.
        launch_mode: ``"auto"`` (default) runs the placement and route above.
            ``"two"`` needs ``conv_placement="chunk_kernels"`` and runs the
            conv in the two chunk kernels; it raises where they would hand the
            conv to its own kernel (the cases listed above), and first copies
            an ``initial_state`` of another ``stride(0)`` into
            ``output_state``. ``"single"``
            needs ``conv_placement="chunk_kernels"`` and ``round_v=True`` and
            runs the conv as its own kernel, then the one-launch prefill,
            wherever that covers the problem (``head_k_dim = head_v_dim =
            128``, a V/K ratio of 2, 3, 4 or 8, ``initial_state`` and
            ``output_state`` with the same ``stride(0)``); it raises
            elsewhere. An empty batch launches no GDN or conv kernel in any
            mode.

    Returns:
        ``(output, output_state)``.

    Caller contract:
        values of cache_indices/query_start_loc are not validated on the host (no device sync);
        slot ids and offsets must lie within the corresponding pool or token
        range, otherwise the kernel reads or writes out of bounds.
    """
    _check_available()

    _check_launch_mode("chunk_gated_delta_rule_with_conv", launch_mode)
    if conv_placement not in _CONV_PLACEMENTS:
        raise ValueError(
            "chunk_gated_delta_rule_with_conv: conv_placement must be one of "
            f"{_CONV_PLACEMENTS}, got {conv_placement!r}"
        )
    if launch_mode != "auto" and conv_placement != "chunk_kernels":
        raise ValueError(
            f"chunk_gated_delta_rule_with_conv: launch_mode={launch_mode!r} "
            "needs conv_placement='chunk_kernels'"
        )
    if activation not in (None, "", "silu", "swish"):
        raise ValueError(
            "chunk_gated_delta_rule_with_conv: activation must be 'silu', "
            f"'swish', '' or None, got {activation!r}"
        )
    if x.dim() != 2:
        raise ValueError(f"x must be 2D [dim, total_tokens], got {tuple(x.shape)}")
    if query_start_loc.dtype is not torch.int32:
        raise TypeError(
            f"query_start_loc must be int32, got {query_start_loc.dtype}"
        )
    if cache_indices is not None and cache_indices.dtype is not torch.int32:
        raise TypeError(f"cache_indices must be int32, got {cache_indices.dtype}")
    if query_start_loc_cpu is not None and (
        query_start_loc_cpu.device.type != "cpu"
        or query_start_loc_cpu.shape != query_start_loc.shape
    ):
        raise ValueError(
            "chunk_gated_delta_rule_with_conv: query_start_loc_cpu must be a "
            f"host tensor shaped like query_start_loc {tuple(query_start_loc.shape)}"
        )
    _scale = _resolve_scale(scale, head_k_dim, "chunk_gated_delta_rule_with_conv")

    output, output_state = torch.ops.deepklox.chunk_gated_delta_rule_with_conv(
        x, weight, bias, activation or "", conv_states, cache_indices,
        has_initial_state, query_start_loc, mixed_ba, A_log, dt_bias,
        initial_state, output, output_state, num_k_heads, num_v_heads,
        head_k_dim, head_v_dim, _scale, softplus_beta, softplus_threshold,
        conv_placement == "chunk_kernels", round_v, query_start_loc_cpu,
        weight_tap_major, launch_mode,
    )
    return output, output_state


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    conv_state_indices: Optional[torch.Tensor] = None,
    num_accepted_tokens: Optional[torch.Tensor] = None,
    query_start_loc: Optional[torch.Tensor] = None,
    max_seq_len: Optional[int] = None,
    apply_qkv_split: bool = False,
    num_q_heads: int = 0,
    num_k_heads: int = 0,
    num_v_heads: int = 0,
    head_q_dim: int = 0,
    head_k_dim: int = 0,
    head_v_dim: int = 0,
    apply_l2norm: bool = False,
    l2norm_eps: float = 1e-6,
    weight_tap_major: Optional[torch.Tensor] = None,
) -> Union[Tuple[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    r"""Decode / speculative causal conv1d resuming from a cached conv state.

    Same depthwise conv as ``causal_conv1d_fn`` (width ``W = weight.size(1)``,
    ``taps = W - 1``) but resuming from a cached state. Two **orthogonal**
    switches select the mode; all four combinations are valid:

    ===========================  ==========================================
    ``num_accepted_tokens``      None -> decode; given -> speculative / MTP
    ``query_start_loc``          None -> rectangular; given -> packed varlen
    ===========================  ==========================================

    Decode mode:
        ``conv_state`` is a rolling window of the last ``taps`` inputs, width
        exactly ``taps``, read from column 0. Per token the kernel convolves
        ``[history] + [current input]``, then shifts left and appends. Every
        token is committed immediately; there is no rollback.

    Speculative / MTP mode:
        Drafts may be rejected, so the state must be rewindable. ``conv_state``
        is widened to ``taps + (seq_len - 1)`` columns and holds
        ``[taps - 1 committed history] + [this step's inputs]``. The read start
        rolls back to ``num_accepted_tokens[s] - 1`` (the last accepted position
        of the previous step), discarding rejected drafts; after the token loop
        the slot is rewritten rolled back to column 0. This step's inputs are
        ``[1 accepted bonus token] + [fresh drafts]``.

    Channels: ``dim = num_q_heads*head_q_dim + num_k_heads*head_k_dim +
    num_v_heads*head_v_dim``, laid out ``[q | k | v]``; the a/b gates are not
    part of ``dim``.

    ``x`` must be contiguous. ``conv_state`` need not be -- it is addressed
    through its real strides and by the slot ids in ``conv_state_indices``, so a
    paged ``as_strided`` cache passes straight through.

    Args:
        x: Contiguous conv input, float16/bfloat16. Rectangular
            ``[batch, dim]`` or ``[batch, num_tokens, dim]``; varlen packed
            ``[total_tokens, dim]``.
        conv_state: Conv-state pool, dtype of ``x``; Xe3p also accepts float32
            state for BF16 input. Generic backends accept any stride layout.
            Xe3p requires channel stride 1, 16-byte tap pitch, 64-byte slot
            alignment and nonoverlapping slots. Convolution rounds FP32
            history to BF16; state updates preserve surviving raw history.
            **mutated in place** even when the return value is discarded. Width
            exactly ``taps`` in decode mode, ``>= taps + (seq_len - 1)`` in
            speculative mode.
        weight: Depthwise weights ``[dim, W]``, dtype of ``x``,
            ``2 <= W <= 16``.
        bias: Per-channel bias ``[dim]``, dtype of ``x``, or None.
            Default: None.
        activation: ``"silu"``/``"swish"`` to apply SiLU; None or ``""`` for
            none. Default: ``"silu"``.
        conv_state_indices: Per-sequence pool slot ids ``[batch]``, **int32**,
            contiguous, with unique active slots. ``-1`` skips state and
            output writes for that sequence. If None, sequence ``s`` uses
            row ``s``. Default: None.
        num_accepted_tokens: Accepted token count from the **previous** step,
            ``[batch]``, **int32**, contiguous. Presence switches on speculative
            mode. Each value must satisfy ``accepted >= 1`` and
            ``accepted - 1 + taps <= conv_state.size(2)``. This bounds the
            previous history, independently of the current length.
            Callers must provide valid metadata. Xe3p diagnoses invalid
            bounds and skips the sequence.
            Default: None.
        query_start_loc: Cumulative token counts ``[batch + 1]``, **int32**,
            contiguous. Presence switches on packed varlen mode. Default: None.
        max_seq_len: Longest per-sequence token count, as a **host-side** int.
            Used only to validate the ``conv_state`` width in varlen speculative
            mode; not forwarded to the kernel. Default: None, which falls back
            to the sync-free lower bound ``ceil(total_tokens / batch)`` -- that
            never rejects a valid cache but can let a too-narrow one through.
        apply_qkv_split: Selects the **output layout only**; does NOT gate the
            L2 norm. Default: False.
        num_q_heads: Query head count. Required (> 0) regardless of
            ``apply_qkv_split`` -- it defines the channel split of ``dim``.
        num_k_heads: Key head count. Required (> 0).
        num_v_heads: Value head count. Required (> 0).
        head_q_dim: Per-head query width in ``[1, 256]``. Required (> 0).
        head_k_dim: Per-head key width in ``[1, 256]``. Required (> 0).
        head_v_dim: Per-head value width. Required (> 0).
        apply_l2norm: L2-normalize each q and k head (v untouched). Orthogonal
            to ``apply_qkv_split``. Default: False.
        l2norm_eps: Epsilon for the L2 norm, ``> 0``. Default: 1e-6.
        weight_tap_major: ``weight`` prepacked once by
            :func:`prepack_causal_conv1d_weight`, as for
            :func:`causal_conv1d_fn`. Default: None.

    Returns:
        ``apply_qkv_split=True``: ``(q, k, v)``, rectangular
        ``[batch, num_tokens, num_*_heads, head_*_dim]`` (``num_tokens == 1``
        for 2D ``x``) or varlen ``[total_tokens, num_*_heads, head_*_dim]``.
        Otherwise a single tensor shaped and laid out like ``x``.

    Raises:
        RuntimeError: On a non-Xe3p device, or for an unsupported activation
            dtype, state layout, width or head geometry. Supported updates
            include BF16/FP32 state, single-token decode and speculative
            rectangular/packed varlen calls, with optional split outputs and
            Q/K normalization.
            Width is 2--8; MTP, FP32-state, split and normalization paths
            support head widths 32/64/128/256. Speculative calls outside that
            whose state matches x's dtype run the native kernel instead.

    Caller contract:
        values of conv_state_indices/num_accepted_tokens/query_start_loc are not validated on the host (no device sync);
        slot ids and offsets must lie within the corresponding pool or token
        range, otherwise the kernel reads or writes out of bounds.
    """
    _check_available()

    if activation not in (None, "", "silu", "swish"):
        raise ValueError(
            "causal_conv1d_update: activation must be 'silu', 'swish', '' or "
            f"None, got {activation!r}"
        )
    if l2norm_eps <= 0.0:
        raise ValueError(f"l2norm_eps must be > 0, got {l2norm_eps}")
    if weight.dim() != 2 or not (2 <= weight.size(1) <= 16):
        raise ValueError(
            "weight must be 2D [dim, W] with 2 <= W <= 16, got "
            f"{tuple(weight.shape)}"
        )
    if x.dim() not in (2, 3):
        raise ValueError(
            "x must be [batch, dim], [batch, num_tokens, dim] or packed "
            f"[total_tokens, dim], got {tuple(x.shape)}"
        )
    _check_qkv_split_args(
        apply_qkv_split, num_q_heads, num_k_heads, num_v_heads,
        head_q_dim, head_k_dim, head_v_dim, x.size(-1),
        "causal_conv1d_update",
    )
    for name, t in (
        ("conv_state_indices", conv_state_indices),
        ("num_accepted_tokens", num_accepted_tokens),
        ("query_start_loc", query_start_loc),
    ):
        if t is not None and t.dtype is not torch.int32:
            raise TypeError(f"{name} must be int32, got {t.dtype}")

    is_varlen = query_start_loc is not None
    is_spec = num_accepted_tokens is not None
    taps = weight.size(1) - 1

    if max_seq_len is not None:
        if max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be > 0, got {max_seq_len}")
        if is_varlen and max_seq_len > x.size(0):
            raise ValueError(
                f"max_seq_len ({max_seq_len}) exceeds total_tokens "
                f"({x.size(0)}); it is the longest single sequence, not the "
                "packed length"
            )

    if is_varlen and x.dim() != 2:
        raise ValueError(
            "varlen x must be packed 2D [total_tokens, dim], got "
            f"{tuple(x.shape)}"
        )

    if conv_state.dim() != 3:
        raise ValueError(
            "conv_state must be 3D [pool_size, dim, width], got "
            f"{tuple(conv_state.shape)}"
        )

    if is_spec:
        # The kernel rolls each slot back to column 0 and rewrites
        # taps - 1 + seq_len columns, but the C++ layer only asserts `>= taps`
        # in varlen mode, which would let a too-narrow cache be written out of
        # bounds. The exact requirement needs the longest sequence of the batch;
        # in varlen mode that lives in a device tensor, so fall back to the
        # sync-free lower bound ceil(total / batch) unless the caller hands us
        # the host-side value.
        exact = True
        if not is_varlen:
            longest = x.size(1) if x.dim() == 3 else 1
            bound_desc = "num_tokens"
        elif max_seq_len is not None:
            longest = max_seq_len
            bound_desc = "max_seq_len"
        else:
            batch_size = query_start_loc.numel() - 1
            longest = -(-x.size(0) // batch_size)  # ceil(total / batch)
            bound_desc = "ceil(total_tokens / batch)"
            exact = False
        required = taps + longest - 1
        if conv_state.size(2) < required:
            detail = (
                ""
                if exact
                else " (a lower bound on max_seq_len; the true requirement may "
                "be larger -- pass max_seq_len for an exact check)"
            )
            raise ValueError(
                "causal_conv1d_update: speculative mode needs conv_state of "
                f"width >= taps + (max_seq_len - 1) = {taps} + ({longest} - 1) "
                f"= {required} with {bound_desc} = {longest}{detail}, got "
                f"{conv_state.size(2)}. A narrower cache would be written out "
                "of bounds during the rollback rewrite."
            )
    elif conv_state.size(2) != taps:
        raise ValueError(
            f"causal_conv1d_update: decode mode needs conv_state of width "
            f"exactly taps = {taps}, got {conv_state.size(2)}. If this is a "
            "speculation-widened cache, slice it to [..., :taps] or pass "
            "num_accepted_tokens to select speculative mode."
        )

    results = torch.ops.deepklox.causal_conv1d_update(
        x, conv_state, weight, bias, activation or "", conv_state_indices,
        num_accepted_tokens, query_start_loc, apply_qkv_split, num_q_heads,
        num_k_heads, num_v_heads, head_q_dim, head_k_dim, head_v_dim,
        apply_l2norm, l2norm_eps, weight_tap_major,
    )
    if apply_qkv_split:
        return tuple(results)
    return results[0]


# ============================================================================
# Prefill: chunk_gated_delta_rule
# ============================================================================

def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: Optional[torch.Tensor] = None,
    beta: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    output: Optional[torch.Tensor] = None,
    output_state: Optional[torch.Tensor] = None,
    state_checkpoints: Optional[torch.Tensor] = None,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    checkpoint_every_n_tokens: int = 0,
    # ---- fused GDN gating: compute g/beta in-kernel from raw projections ----
    use_fused_gdn_gating: bool = False,
    A_log: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    # ---- fused gated RMSNorm: apply RMSNormGated to the output in-kernel ----
    use_fused_gated_rmsnorm: bool = False,
    output_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    norm_activation: str = "silu",
    cu_seqlens_cpu: Optional[torch.Tensor] = None,
    launch_mode: str = "auto",
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Chunked Gated Delta Rule (GDN) linear attention for prefill on XPU.

    Runs the chunked gated-delta-rule recurrence over a packed variable-length
    batch. Sequence ``s`` owns tokens ``[cu_seqlens[s], cu_seqlens[s + 1])`` and
    is processed independently: it starts from its initial recurrent state
    (zeros unless supplied), streams its tokens chunk by chunk, writes the
    per-token output, and emits its end-of-sequence state.

    Head grouping: ``num_o_heads = num_sab_heads = max(num_q_heads,
    num_v_heads)``, an exact multiple of each of ``num_q_heads``,
    ``num_k_heads`` and ``num_v_heads``.

    ``g`` is expected in **exp (decay) space**, values in ``(0, 1]``, as
    produced by :func:`fused_gdn_gating`. FLA/vLLM use log-space ``g``; those
    callers must pass ``torch.exp(g)``. Unlike the decode/MTP ops this one does
    not take the raw ``a``/``b``/``A_log``/``dt_bias`` -- unless
    ``use_fused_gdn_gating`` is True, in which case ``g``/``beta`` instead carry
    the raw ``a``/``b`` projections and the gating is computed in-kernel from
    ``A_log``/``dt_bias``.

    Args:
        q: Queries ``[total_seq_len, num_q_heads, head_size]``,
            float16/bfloat16, contiguous.
        k: Keys ``[total_seq_len, num_k_heads, head_size]``, dtype of ``q``,
            contiguous.
        v: Values ``[total_seq_len, num_v_heads, value_size]``, dtype of ``q``,
            contiguous. ``value_size`` must be a multiple of 32.
        g: Forget gate (decay) ``[total_seq_len, num_sab_heads]``, **float32**,
            contiguous, exp space. **Required** despite the Optional annotation.
            When ``use_fused_gdn_gating`` is True this slot instead carries the
            raw decay projection ``a`` (same shape).
        beta: Update gate, same shape/dtype as ``g``. **Required** despite the
            Optional annotation. When ``use_fused_gdn_gating`` is True this slot
            instead carries the raw update-gate projection ``b``.
        scale: Query scale. None selects ``1 / sqrt(head_size)``; ``0.0`` is
            rejected (kernel sentinel). Default: None.
        initial_state: Starting recurrent state
            ``[num_seqs, num_sab_heads, value_size, head_size]``, or
            ``[pool_size, ...]`` with ``initial_state_indices``.
            float32/float16/bfloat16, **contiguous** -- a paged ``as_strided``
            pool must be gathered by the caller first. **Read only.** float16
            is accepted here but not by the decode/MTP ops, so a float16 pool
            cannot be carried end to end. Default: None (zeros).
        initial_state_indices: Pool slot to read per sequence, ``[num_seqs]``,
            int32/int64, contiguous. Requires ``initial_state``. A **negative**
            entry means "no history" -- start from zeros. Default: None.
        output_final_state: Selects the **return arity only**; the states are
            written to ``output_state`` either way. Default: False.
        cu_seqlens: Cumulative token counts ``[num_seqs + 1]``, **int64**,
            contiguous. **Required** -- no rectangular mode. Must start at 0
            and end at ``q.size(0)``, with no padding tokens past the last
            sequence. On Xe3p this is checked for packed batches, while a
            single sequence is taken to span all of ``q``: its values are not
            read back, which would stall the host on every call, and are not
            used. Default: None (rejected).
        use_qk_l2norm_in_kernel: L2-normalize q and k per head inside the
            kernel. The kernel writes the normalized rows to its own buffers,
            so the caller's q/k are left untouched. Default: False.
        output: Pre-allocated output ``[total_seq_len, num_o_heads,
            value_size]``, dtype of ``q``, contiguous, written in place.
            Allocated internally if None. Default: None.
        output_state: Pre-allocated end-of-sequence state ``[num_seqs,
            num_sab_heads, value_size, head_size]``, float32/float16/bfloat16
            matching ``initial_state``'s dtype when that is given, contiguous.
            **Always written.** Indexed by sequence position, not pool slot --
            a paged pool must be scattered by the caller. Allocated internally
            if None. Default: None.
        state_checkpoints: Mid-sequence states ``[total_checkpoints,
            num_sab_heads, value_size, head_size]``, **float32**, or bfloat16
            when the state is bfloat16, contiguous, on ``q``'s device,
            written in FlashInfer's layout: the state of sequence ``s`` after
            each ``checkpoint_every_n_tokens`` of its tokens, the ``j``-th
            (from 0) at row ``checkpoint_cu_starts[s] + j``. Only rows in
            ``[0, total_checkpoints)`` below ``checkpoint_cu_starts[s + 1]`` are
            written; the caller normally gives sequence ``s`` ``len_s //
            checkpoint_every_n_tokens`` of them. Tokens count from the start
            of the sequence in this call, after ``initial_state``. A
            checkpointed call takes the tiny-prefill route, which stores
            none, only when it holds fewer tokens than the interval. The
            SmallBatch v2 prefill (``G = 3``, ``3 * B * HK <= X``, ``L >= 256``,
            single sequence or eager ``cu_seqlens_cpu``) and the single launch
            store checkpoints only when ``state_checkpoints`` starts on a
            64-byte boundary; otherwise the
            two chunked launches run where they would. Must not
            share memory with the call's other tensors. Requires
            ``checkpoint_cu_starts`` and ``checkpoint_every_n_tokens``.
            Default: None.
        checkpoint_cu_starts: Each sequence's first ``state_checkpoints`` row,
            ``[num_seqs + 1]``, int64, contiguous, on ``q``'s device,
            non-decreasing. Like ``cu_seqlens`` it is never read back to the
            host: where decreasing starts give two sequences the same row,
            that row is unspecified, and rows outside ``[0,
            total_checkpoints)`` are still never written. Default: None.
        checkpoint_every_n_tokens: Tokens between checkpoints, a multiple of
            64, the kernel's chunk size; a positive interval needs
            ``head_size`` 128. 0 writes no checkpoints and then requires the
            two tensors above to be None. Default: 0.
        use_fused_gdn_gating: When True, derive ``g``/``beta`` from the raw
            projections (passed via ``g``/``beta``) and ``A_log``/``dt_bias``
            instead of requiring ``g``/``beta`` to be pre-computed in exp
            (decay) space by the caller. The delta-rule kernels form the gates
            where they consume them, so no gate tensor is written to memory
            and no gating kernel is launched. Default: False.
        A_log: Per-head log decay ``[num_sab_heads]``,
            float32/float16/bfloat16, contiguous. Only used (and required) when
            ``use_fused_gdn_gating`` is True. Default: None.
        dt_bias: Per-head softplus bias ``[num_sab_heads]``, dtype rules as
            ``A_log``, contiguous. Only used (and required) when
            ``use_fused_gdn_gating`` is True. Default: None.
        softplus_beta: Softplus ``beta`` for fused gating, must be ``> 0``. Only
            used when ``use_fused_gdn_gating`` is True. Default: 1.0.
        softplus_threshold: Softplus overflow-guard threshold for fused gating.
            Only used when ``use_fused_gdn_gating`` is True. Default: 20.0.

    Fused gated RMSNorm (optional, aligns with vLLM
    ``fused_gdn_decode_post_conv_mtp``). Set ``use_fused_gated_rmsnorm=True`` and
    supply both ``output_gate`` and ``norm_weight`` to fold the ``RMSNormGated``
    output stage into the kernel; the returned ``output`` is then already
    normalized and gated, so the caller skips the external
    ``self.norm(core_attn_out, z)`` step. When ``False`` (default) the fusion
    tensors must be left unset and the kernel returns the raw delta-rule output.

        use_fused_gated_rmsnorm: Master switch for the fused output stage. When
            False (default), the remaining fusion args must be unset.
        output_gate: The ``z`` output gate ``[total_seq_len, num_o_heads,
            value_size]``, dtype of ``q``, contiguous. Required iff
            ``use_fused_gated_rmsnorm``. Default: None.
        norm_weight: RMSNorm weight ``[value_size]``, float32/bfloat16,
            contiguous. Required iff ``use_fused_gated_rmsnorm``. Default: None.
        norm_eps: RMSNorm epsilon. Only used when the fused path is enabled.
            Default: 1e-5.
        norm_activation: Output-gate activation applied as ``norm(x) *
            act(output_gate)``; ``"silu"`` or ``"sigmoid"``. Only used when the
            fused path is enabled. Default: "silu".
        cu_seqlens_cpu: Host copy of ``cu_seqlens``, same shape and values.
            When given, the bounds and lengths are checked from it, and it
            also routes the batch (a ragged batch may run its longest
            sequence apart from the rest), so a copy that differs from
            ``cu_seqlens`` gives wrong results; ``cu_seqlens`` itself is never
            read back to the host, so without it they are the caller's
            contract. A split batch rounds differently from the same batch
            run without ``cu_seqlens_cpu`` or under graph capture.
            Default: None.
        launch_mode: Xe3p only. ``"auto"`` (default) picks the route per
            problem: a recurrent kernel for prefills of a few tokens, the
            single-launch kernel on a fixed set of shapes, and two chunk
            launches otherwise. ``"single"`` always runs the single-launch
            kernel and raises where it does not cover the problem: it needs
            ``head_size == value_size == 128``, ``num_v_heads / num_k_heads``
            of 2, 3, 4 or 8, and ``initial_state`` and ``output_state`` with the same
            ``stride(0)``. ``"two"`` always runs exactly the two chunk launches
            (no context-parallel split of a long sequence), first copying an
            ``initial_state`` of another ``stride(0)`` into ``output_state``.
            Both forced modes skip the ragged-batch split.
            An empty batch launches no GDN or conv kernel in any mode.
            Default: "auto".

    Returns:
        ``output``, or ``(output, output_state)`` if ``output_final_state``.

    Caller contract:
        values of initial_state_indices/cu_seqlens are not validated on the host (no device sync);
        non-negative slot ids must be < the pool size. A negative initial slot starts from a zero state.
        cu_seqlens must be nondecreasing and within the token range.
    """
    _check_available()
    _check_launch_mode("chunk_gated_delta_rule", launch_mode)

    if use_fused_gdn_gating:
        if A_log is None or dt_bias is None:
            raise ValueError(
                "chunk_gated_delta_rule: use_fused_gdn_gating=True requires "
                "A_log and dt_bias (the raw a/b projections are passed via "
                "g/beta)."
            )
        if g is None or beta is None:
            raise ValueError(
                "chunk_gated_delta_rule: use_fused_gdn_gating=True requires the "
                "raw a/b projections in the g/beta arguments."
            )
        if softplus_beta <= 0.0:
            raise ValueError(
                "chunk_gated_delta_rule: softplus_beta must be positive, got "
                f"{softplus_beta}."
            )

    if checkpoint_every_n_tokens < 0:
        raise ValueError(
            "chunk_gated_delta_rule: checkpoint_every_n_tokens must be "
            f"non-negative, got {checkpoint_every_n_tokens}"
        )
    if checkpoint_every_n_tokens == 0:
        if state_checkpoints is not None or checkpoint_cu_starts is not None:
            raise ValueError(
                "chunk_gated_delta_rule: state_checkpoints and "
                "checkpoint_cu_starts require checkpoint_every_n_tokens > 0"
            )
    else:
        if checkpoint_every_n_tokens % _PREFILL_CHUNK_SIZE != 0:
            raise ValueError(
                "chunk_gated_delta_rule: checkpoint_every_n_tokens must be a "
                f"multiple of {_PREFILL_CHUNK_SIZE} (the kernel stores "
                f"checkpoints at chunk ends), got {checkpoint_every_n_tokens}"
            )
        if state_checkpoints is None or checkpoint_cu_starts is None:
            raise ValueError(
                "chunk_gated_delta_rule: checkpoint_every_n_tokens > 0 "
                "requires state_checkpoints and checkpoint_cu_starts"
            )
        if q.shape[-1] != _PREFILL_CHECKPOINT_HEAD_SIZE:
            raise ValueError(
                "chunk_gated_delta_rule: state checkpoints need head_size "
                f"{_PREFILL_CHECKPOINT_HEAD_SIZE}, got {q.shape[-1]}"
            )
        _check_dtype(
            "state_checkpoints", state_checkpoints, (torch.float32, torch.bfloat16)
        )
        state = output_state if output_state is not None else initial_state
        state_dtype = state.dtype if state is not None else torch.float32
        if state_checkpoints.dtype == torch.bfloat16 and state_dtype != torch.bfloat16:
            raise TypeError(
                "chunk_gated_delta_rule: bfloat16 state_checkpoints need a "
                f"bfloat16 state, got {state_dtype}"
            )
        _check_dtype("checkpoint_cu_starts", checkpoint_cu_starts, (torch.int64,))
        if cu_seqlens is not None and checkpoint_cu_starts.shape != cu_seqlens.shape:
            raise ValueError(
                "chunk_gated_delta_rule: checkpoint_cu_starts must be shaped "
                f"like cu_seqlens {tuple(cu_seqlens.shape)}, got "
                f"{tuple(checkpoint_cu_starts.shape)}"
            )

    if cu_seqlens is None:
        raise ValueError(
            "chunk_gated_delta_rule: cu_seqlens is required -- this op only "
            "supports the packed variable-length layout."
        )
    if cu_seqlens.dtype is not torch.int64:
        raise TypeError(
            f"cu_seqlens must be int64, got {cu_seqlens.dtype}. Note this "
            "differs from the conv APIs, which take int32."
        )

    # cu_seqlens is never read back to the host: only a caller's host copy
    # is checked.
    if cu_seqlens_cpu is not None:
        if cu_seqlens_cpu.device.type != "cpu" or cu_seqlens_cpu.shape != cu_seqlens.shape:
            raise ValueError(
                "chunk_gated_delta_rule: cu_seqlens_cpu must be a host tensor "
                f"shaped like cu_seqlens {tuple(cu_seqlens.shape)}, got "
                f"{cu_seqlens_cpu.device} {tuple(cu_seqlens_cpu.shape)}"
            )

    reason = _chunk_prefill_unsupported_reason(
        q, k, v, g, beta, cu_seqlens, use_qk_l2norm_in_kernel,
        initial_state, output_state, cu_seqlens_cpu,
    )
    if reason is not None:
        raise NotImplementedError(f"chunk_gated_delta_rule: {reason}")

    if initial_state is not None:
        _check_dtype("initial_state", initial_state, _PREFILL_STATE_DTYPES)
        if not initial_state.is_contiguous():
            raise NotImplementedError(
                "chunk_gated_delta_rule: initial_state must be contiguous. "
                "Unlike the decode/MTP kernels, the prefill kernel cannot read "
                "a strided/paged state pool; gather the needed slots into a "
                "contiguous tensor first."
            )
        if initial_state_indices is not None:
            _check_dtype("initial_state_indices", initial_state_indices, _INDEX_DTYPES)
    elif initial_state_indices is not None:
        raise ValueError(
            "initial_state_indices requires initial_state (it selects rows of "
            "the pool)"
        )

    if output_state is not None and initial_state is not None:
        if output_state.dtype is not initial_state.dtype:
            raise TypeError(
                "output_state and initial_state must have the same dtype, got "
                f"{output_state.dtype} and {initial_state.dtype}"
            )

    head_size = q.size(-1)
    _scale = _resolve_scale(scale, head_size, "chunk_gated_delta_rule")

    _check_fused_norm_args(
        "chunk_gated_delta_rule", use_fused_gated_rmsnorm, output_gate,
        norm_weight, norm_activation, q, v.size(-1),
    )

    results = torch.ops.deepklox.chunk_gated_delta_rule(
        q, k, v, cu_seqlens,
        g, beta, initial_state, initial_state_indices,
        output, output_state, state_checkpoints, checkpoint_cu_starts,
        _scale, output_final_state, checkpoint_every_n_tokens,
        use_qk_l2norm_in_kernel,
        use_fused_gdn_gating, A_log, dt_bias, softplus_beta, softplus_threshold,
        use_fused_gated_rmsnorm, output_gate, norm_weight,
        norm_eps, norm_activation,
        cu_seqlens_cpu, launch_mode,
    )

    if output_final_state:
        return results[0], results[1]
    else:
        return results[0]


# ============================================================================
# Decode (V-major / K-last): gated_delta_rule_decode
# ============================================================================

def gated_delta_rule_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: Optional[torch.Tensor],
    A_log: Optional[torch.Tensor],
    a: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = False,
    initial_state: Optional[torch.Tensor] = None,
    initial_state_indices: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
    use_fused_gated_rmsnorm: bool = False,
    output_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    norm_activation: str = "silu",
    use_fused_gdn_gating: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Single-token gated delta rule decode on XPU.

    Advances the recurrent state of each of ``B`` sequences by exactly one token
    and emits that token's output. Gating is **fused** by default: pass the raw
    ``a``/``b`` projections plus ``A_log``/``dt_bias``, not the output of
    :func:`fused_gdn_gating`. The kernel computes
    ``g = exp(-exp(A_log) * softplus(a + dt_bias))`` and ``beta = sigmoid(b)``
    internally. With ``use_fused_gdn_gating=False`` (Xe3p only) the gates are
    precomputed instead: ``a`` carries ``g`` and ``b`` carries ``beta``, both
    float32, and the kernel runs the recurrence alone.

    State modes (exactly one of ``state`` / ``initial_state``):
        * **Direct** (``state``): dense ``[B, HV, V, K]``, one slot per
          sequence, contiguous, updated in place.
        * **Pool** (``initial_state`` + ``initial_state_indices``):
          ``[pool_size, HV, V, K]``. The pool axis may be strided (paged
          ``as_strided`` works) but each slot must be row-major inside.
          Sequence ``s`` reads slot ``initial_state_indices[s]`` and writes
          ``output_state_indices[s]``, defaulting to the slot it read.

    Args:
        q: Query ``[B, 1, H, K]``, float16/bfloat16, contiguous. ``K`` must be
            32, 64, 128 or 256. The token axis must be exactly 1 -- use
            :func:`gated_delta_rule_mtp` for multi-token steps.
        k: Key ``[B, 1, H, K]``, dtype of ``q``, contiguous.
        v: Value ``[B, 1, HV, V]``, dtype of ``q``, contiguous. ``HV`` must be a
            multiple of ``H``, ``V`` a multiple of 32.
        state: Direct-mode state ``[B, HV, V, K]``, float32/bfloat16,
            contiguous, **updated in place**. None selects pool mode.
        A_log: Per-head log decay ``[HV]``, float32/float16/bfloat16 (upcast
            internally), contiguous. None with ``use_fused_gdn_gating=False``.
        a: Raw decay projection ``[B, 1, HV]``, **dtype of ``q``**, contiguous.
            With ``use_fused_gdn_gating=False``: the decay ``g`` in exp space,
            values in ``(0, 1]``, float32.
        dt_bias: Per-head softplus bias ``[HV]``, dtype rules as ``A_log``,
            contiguous. None with ``use_fused_gdn_gating=False``.
        b: Raw update-gate projection ``[B, 1, HV]``, dtype of ``q``,
            contiguous. With ``use_fused_gdn_gating=False``: the post-sigmoid
            ``beta``, float32.
        scale: Query scale. None selects ``1 / sqrt(K)``; ``0.0`` is rejected
            (kernel sentinel). Default: None.
        output: Pre-allocated output ``[B, 1, HV, V]``, dtype of ``q``,
            contiguous, written in place. Allocated internally if None.
            Default: None.
        use_qk_l2norm: L2-normalize each q and k head in-kernel before the
            update. Default: False.
        initial_state: Pool-mode cache ``[pool_size, HV, V, K]``,
            float32/bfloat16/float16, **updated in place**. Requires
            ``initial_state_indices``. Default: None.
        initial_state_indices: Slot to read per sequence, ``[B]``, int32/int64,
            contiguous. A **negative** entry means "no history" -- start from a
            zero state. Default: None.
        output_state_indices: Slot to write per sequence, ``[B]``, int32/int64,
            contiguous. Pool mode only; negative entries discard that update.
            Duplicate slots race and the surviving value is undefined. On
            Xe3p the pool is read and written in place, so a write slot must
            not also be another sequence's read slot in the same call.
            Default: None (write back to the slot that was read).

    Fused gated RMSNorm (optional, aligns with vLLM
    ``fused_gdn_decode_post_conv_mtp``). Set ``use_fused_gated_rmsnorm=True`` and
    supply both ``output_gate`` and ``norm_weight`` to fold the ``RMSNormGated``
    output stage into the kernel; the returned ``output`` is then already
    normalized and gated, so the caller skips the external
    ``self.norm(core_attn_out, z)`` step. When ``False`` (default) the fusion
    tensors must be left unset and the kernel returns the raw delta-rule output.

        use_fused_gated_rmsnorm: Master switch for the fused output stage. When
            False (default), the remaining fusion args must be unset.
        output_gate: The ``z`` output gate ``[B, 1, HV, V]``, dtype of ``q``,
            contiguous. Required iff ``use_fused_gated_rmsnorm``. Default: None.
        norm_weight: RMSNorm weight ``[V]``, float32/bfloat16, contiguous.
            Required iff ``use_fused_gated_rmsnorm``. Default: None.
        norm_eps: RMSNorm epsilon. Only used when the fused path is enabled.
            Default: 1e-5.
        norm_activation: Output-gate activation applied as ``norm(x) *
            act(output_gate)``; ``"silu"`` or ``"sigmoid"``. Only used when the
            fused path is enabled. Default: "silu".
        use_fused_gdn_gating: True (default): ``a``/``b`` are the raw
            projections and the kernel forms ``g``/``beta`` from ``A_log`` and
            ``dt_bias``. False: ``a``/``b`` are the precomputed float32 ``g``
            (exp space) and ``beta``, ``A_log``/``dt_bias`` must be None, and
            the kernel computes no gates (Xe3p only). Default: True.

    Returns:
        ``(output, updated_state)``, where ``updated_state`` is the same
        ``initial_state`` / ``state`` object, mutated in place.

    Caller contract:
        values of initial_state_indices/output_state_indices are not validated on the host (no device sync);
        non-negative slot ids must be < the pool size. A negative read slot starts from zeros; a negative write slot discards the update.
    """
    _check_available()

    if (state is None) == (initial_state is None):
        raise ValueError(
            "gated_delta_rule_decode: provide exactly one of state (direct "
            "mode) or initial_state (pool mode)"
        )
    if (initial_state is None) != (initial_state_indices is None):
        raise ValueError(
            "gated_delta_rule_decode: initial_state and initial_state_indices "
            "must be provided together"
        )
    if output_state_indices is not None and initial_state is None:
        raise ValueError(
            "gated_delta_rule_decode: output_state_indices is only valid in "
            "initial_state pool mode"
        )

    if q.dim() != 4 or q.size(1) != 1:
        raise ValueError(
            "gated_delta_rule_decode: q must be [B, 1, H, K] (single token). "
            f"got {tuple(q.shape)}. Use gated_delta_rule_mtp for T > 1."
        )
    _check_recurrent_gates(
        "gated_delta_rule_decode", use_fused_gdn_gating, q, a, b, A_log, dt_bias
    )

    if state is not None:
        _check_dtype("state", state, _RECURRENT_STATE_DTYPES)
        if not state.is_contiguous():
            raise ValueError(
                "gated_delta_rule_decode: direct-mode state must be contiguous"
            )
    else:
        if initial_state is None:
            raise ValueError(
                "gated_delta_rule_decode: initial_state is required when "
                "state is not provided"
            )
        _check_dtype("initial_state", initial_state, _RECURRENT_STATE_DTYPES)
        if initial_state.dim() != 4:
            raise ValueError(
                "initial_state must be 4D [pool_size, HV, V, K], got "
                f"{tuple(initial_state.shape)}"
            )
        # The kernel addresses a slot with hard-coded row-major arithmetic but
        # the C++ layer only checks stride(-1) == 1, which would silently read
        # and write the wrong addresses for any other slot-internal layout.
        _check_state_slot_layout(
            "initial_state", initial_state, v.size(-1), q.size(-1)
        )
        for name, t in (
            ("initial_state_indices", initial_state_indices),
            ("output_state_indices", output_state_indices),
        ):
            if t is not None:
                _check_dtype(name, t, _INDEX_DTYPES)

    K = q.size(-1)
    _scale = _resolve_scale(scale, K, "gated_delta_rule_decode")

    _check_fused_norm_args(
        "gated_delta_rule_decode", use_fused_gated_rmsnorm, output_gate,
        norm_weight, norm_activation, q, v.size(-1),
    )

    results = torch.ops.deepklox.gated_delta_rule_decode(
        q, k, v, state,
        A_log, a, dt_bias, b,
        output, initial_state, initial_state_indices, output_state_indices,
        _scale, use_qk_l2norm,
        use_fused_gated_rmsnorm, output_gate, norm_weight,
        norm_eps, norm_activation,
    )

    return results[0], results[1]


def gated_delta_rule_decode_with_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    conv_state: torch.Tensor,
    initial_state: torch.Tensor,
    cache_indices: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    output: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    weight_tap_major: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    r"""GDN decode step from the conv input: causal conv1d, then the delta rule.

    Computes what :func:`causal_conv1d_update` (``apply_qkv_split=True``, no
    L2 norm) followed by :func:`gated_delta_rule_decode`
    (``use_qk_l2norm=True``, fused gating, pool mode) compute, bit for bit, in
    one call. Xe3p only.

    Args:
        x: Raw conv input of one token per sequence, ``[B, dim]`` or
            ``[B, 1, dim]``, channels ``[q | k | v]`` with
            ``dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim``.
        weight: Depthwise conv weights ``[dim, W]``, dtype of ``x``.
        a, b: Raw gate projections ``[B, 1, num_v_heads]``, dtype of ``x``.
        A_log, dt_bias: ``[num_v_heads]``, float32 / float16 / bfloat16.
        conv_state: Conv-state pool ``[pool, dim, W - 1]`` with channel
            stride 1, dtype of ``x`` or float32. **Rolled in place.**
        initial_state: GDN state pool ``[pool, num_v_heads, head_v_dim,
            head_k_dim]``, float32 or bfloat16, with as many slots as
            ``conv_state``. **Updated in place.**
        cache_indices: ``[B]`` int32 slot of both pools per sequence; slot
            -1 zeroes that sequence's output and writes no state. Other
            slots must be in ``[0, pool)`` and distinct (not checked: values
            are read on the device; out of range or repeated slots give
            undefined results).
        bias: Conv bias ``[dim]`` or None.
        activation: ``"silu"`` / ``"swish"``, or None / ``""`` for none.
        output: Optional ``[B, 1, num_v_heads, head_v_dim]`` output buffer.
        scale: q scale after the L2 norm; None selects ``1/sqrt(head_k_dim)``.
        weight_tap_major: ``weight`` prepacked once by
            :func:`prepack_causal_conv1d_weight`; without it every call
            transposes ``weight``.

    Returns:
        The output ``[B, 1, num_v_heads, head_v_dim]``.
    """
    _check_available()
    if activation not in (None, "", "silu", "swish"):
        raise ValueError(
            "gated_delta_rule_decode_with_conv: activation must be 'silu', "
            f"'swish', '' or None, got {activation!r}"
        )
    if cache_indices.dtype is not torch.int32:
        raise TypeError(f"cache_indices must be int32, got {cache_indices.dtype}")
    _scale = _resolve_scale(scale, head_k_dim, "gated_delta_rule_decode_with_conv")
    return torch.ops.deepklox.gated_delta_rule_decode_with_conv(
        x,
        weight,
        bias,
        activation or "",
        conv_state,
        A_log,
        a,
        dt_bias,
        b,
        initial_state,
        cache_indices,
        output,
        num_k_heads,
        num_v_heads,
        head_k_dim,
        head_v_dim,
        _scale,
        weight_tap_major,
    )[0]


# ============================================================================
# MTP Decode: gated_delta_rule_mtp
# ============================================================================

def gated_delta_rule_mtp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    initial_state: torch.Tensor,
    initial_state_indices: torch.Tensor,
    A_log: Optional[torch.Tensor],
    a: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    intermediate_states_buffer: Optional[torch.Tensor] = None,
    ssm_state_indices: Optional[torch.Tensor] = None,
    output_state_indices: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    disable_state_update: bool = True,
    use_qk_l2norm: bool = False,
    use_fused_gated_rmsnorm: bool = False,
    output_gate: Optional[torch.Tensor] = None,
    norm_weight: Optional[torch.Tensor] = None,
    norm_eps: float = 1e-5,
    norm_activation: str = "silu",
    use_fused_gdn_gating: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    r"""Multi-token gated delta rule step on XPU (speculative-decode verify).

    Advances the recurrent state of each sequence by ``T > 1`` tokens and emits
    every token's output. Gating is **fused** by default, as in
    :func:`gated_delta_rule_decode`: pass the raw ``a``/``b`` projections plus
    ``A_log``/``dt_bias``, not the output of :func:`fused_gdn_gating`. With
    ``use_fused_gdn_gating=False`` (Xe3p only), ``a`` and ``b`` carry the
    precomputed float32 ``g`` and ``beta`` instead.

    Because a speculative step may have drafts rejected, the per-token
    intermediate states can be captured so the caller can rewind to the last
    accepted position. Capture is optional and has two mutually exclusive forms:
    ``intermediate_states_buffer`` (dense) and ``ssm_state_indices``
    (zero-copy into the pool).

    Layouts:
        * **Rectangular** (``cu_seqlens is None``): uniform ``T``; ``q``/``k``
          are ``[B, T, H, K]``, ``v`` is ``[B, T, HV, V]``, ``a``/``b`` are
          ``[B, T, HV]``.
        * **Packed varlen** (``cu_seqlens`` given): tokens concatenated under a
          leading batch axis of 1, sequence ``s`` owning
          ``[cu_seqlens[s], cu_seqlens[s + 1])``; ``q``/``k`` are
          ``[1, total, H, K]``, ``v`` is ``[1, total, HV, V]``, ``a``/``b`` are
          ``[1, total, HV]``.

    Args:
        q: Query ``[B, T, H, K]`` (varlen ``[1, total, H, K]``),
            float16/bfloat16, contiguous. ``K`` must be 32, 64, 128 or 256.
        k: Key, same shape/dtype rules as ``q``.
        v: Value ``[B, T, HV, V]`` (varlen ``[1, total, HV, V]``), dtype of
            ``q``, contiguous. ``HV`` must be a multiple of ``H``, ``V`` a
            multiple of 32.
        initial_state: State pool ``[pool_size, HV, V, K]``, float32/bfloat16/float16,
            **updated in place**. The pool axis may be strided (paged
            ``as_strided`` works) but each slot must be row-major inside.
            Required.
        initial_state_indices: Slot to read per sequence, ``[B]``, int32/int64,
            contiguous. A **negative** entry means "no history" -- start from a
            zero state. Required.
        A_log: Per-head log decay ``[HV]``, float32/float16/bfloat16 (upcast
            internally), contiguous. None with ``use_fused_gdn_gating=False``.
        a: Raw decay projection ``[B, T, HV]`` (varlen ``[1, total, HV]``),
            **dtype of ``q``**, contiguous. With ``use_fused_gdn_gating=False``:
            the decay ``g`` in exp space, values in ``(0, 1]``, float32.
        dt_bias: Per-head softplus bias ``[HV]``, dtype rules as ``A_log``,
            contiguous. None with ``use_fused_gdn_gating=False``.
        b: Raw update-gate projection, same shape and dtype as ``a``. With
            ``use_fused_gdn_gating=False``: the post-sigmoid ``beta``, float32.
        scale: Query scale. None selects ``1 / sqrt(K)``; ``0.0`` is rejected
            (kernel sentinel). Default: None.
        output: Pre-allocated output ``[B, T, HV, V]`` (varlen
            ``[1, total, HV, V]``), dtype of ``q``, contiguous, written in
            place. Allocated internally if None. Default: None.
        intermediate_states_buffer: Dense per-token capture
            ``[B or pool_size, cache_steps, HV, V, K]`` with
            ``cache_steps >= T``, dtype of ``initial_state``, contiguous,
            written in place. Rectangular mode only; mutually exclusive with
            ``ssm_state_indices``. Addressed by sequence index when the first
            dimension equals ``B``, by pool slot only when it differs -- so
            when ``B == pool_size`` the sequence-indexed reading wins.
            Default: None.
        ssm_state_indices: Zero-copy per-token capture -- the state after token
            ``t`` of sequence ``s`` goes to pool slot ``ssm_state_indices[s,
            t]``. ``[B, T]`` rectangular, or ``[B, T_max]`` in varlen mode where
            only the first ``seq_len`` columns of each row are used.
            int32/int64, contiguous; negative entries skip that write. Duplicate
            destinations -- within this tensor or shared with
            ``output_state_indices`` -- race and the surviving value is
            undefined. Mutually exclusive with ``intermediate_states_buffer``.
            Default: None.
        output_state_indices: Slot to commit the end-of-step state to per
            sequence, ``[B]``, int32/int64, contiguous; negative entries discard
            that commit. Only consulted when ``disable_state_update=False``.
            Default: None.
        cu_seqlens: Cumulative token counts ``[B + 1]``, int32/int64,
            contiguous. Presence switches on packed varlen mode. Default: None.
        disable_state_update: Gates the **final commit only**. True (default)
            skips the write-back, which is what a verify pass wants -- the
            caller rewinds via the captured intermediate states. Per-token
            capture happens either way. Default: True.
        use_qk_l2norm: L2-normalize each q and k head in-kernel before the
            update. Default: False.

    Fused gated RMSNorm (optional, aligns with vLLM
    ``fused_gdn_decode_post_conv_mtp``). Set ``use_fused_gated_rmsnorm=True`` and
    supply both ``output_gate`` and ``norm_weight`` to fold the ``RMSNormGated``
    output stage into the kernel; every emitted token is then already normalized
    and gated, so the caller skips the external ``self.norm(core_attn_out, z)``
    step. When ``False`` (default) the fusion tensors must be left unset and the
    kernel returns the raw delta-rule output.

        use_fused_gated_rmsnorm: Master switch for the fused output stage. When
            False (default), the remaining fusion args must be unset.
        output_gate: The ``z`` output gate, same shape as ``output``
            (``[B, T, HV, V]`` rectangular, varlen ``[1, total, HV, V]``),
            dtype of ``q``, contiguous. Required iff ``use_fused_gated_rmsnorm``.
            Default: None.
        norm_weight: RMSNorm weight ``[V]``, float32/bfloat16, contiguous.
            Required iff ``use_fused_gated_rmsnorm``. Default: None.
        norm_eps: RMSNorm epsilon. Only used when the fused path is enabled.
            Default: 1e-5.
        norm_activation: Output-gate activation applied as ``norm(x) *
            act(output_gate)``; ``"silu"`` or ``"sigmoid"``. Only used when the
            fused path is enabled. Default: "silu".
        use_fused_gdn_gating: True (default): ``a``/``b`` are the raw
            projections and the kernel forms ``g``/``beta`` from ``A_log`` and
            ``dt_bias``. False: ``a``/``b`` are the precomputed float32 ``g``
            (exp space) and ``beta``, ``A_log``/``dt_bias`` must be None, and
            the kernel computes no gates (Xe3p only). Default: True.

    Returns:
        ``(output, initial_state)``, where ``initial_state`` is the same object
        that was passed in, mutated in place.

    Caller contract:
        values of initial_state_indices/ssm_state_indices/output_state_indices/cu_seqlens are not validated on the host (no device sync);
        non-negative slot ids must be < the pool size. A negative read slot starts from zeros; a negative write slot discards the update.
        cu_seqlens must be nondecreasing and within the token range.
    """
    _check_available()

    if intermediate_states_buffer is not None and ssm_state_indices is not None:
        raise ValueError(
            "gated_delta_rule_mtp: intermediate_states_buffer and "
            "ssm_state_indices are mutually exclusive capture modes"
        )
    if cu_seqlens is not None and intermediate_states_buffer is not None:
        raise ValueError(
            "gated_delta_rule_mtp: intermediate_states_buffer is not supported "
            "in varlen (cu_seqlens) mode; use ssm_state_indices instead"
        )
    if output_state_indices is not None and disable_state_update:
        raise ValueError(
            "gated_delta_rule_mtp: output_state_indices is ignored when "
            "disable_state_update=True (it only selects the final commit "
            "destination). Pass disable_state_update=False to commit, or drop "
            "output_state_indices."
        )

    _check_recurrent_gates(
        "gated_delta_rule_mtp", use_fused_gdn_gating, q, a, b, A_log, dt_bias
    )

    _check_dtype("initial_state", initial_state, _RECURRENT_STATE_DTYPES)
    if initial_state.dim() != 4:
        raise ValueError(
            "initial_state must be 4D [pool_size, HV, V, K], got "
            f"{tuple(initial_state.shape)}"
        )
    _check_state_slot_layout(
        "initial_state", initial_state, v.size(-1), q.size(-1)
    )
    for name, t in (
        ("initial_state_indices", initial_state_indices),
        ("ssm_state_indices", ssm_state_indices),
        ("output_state_indices", output_state_indices),
        ("cu_seqlens", cu_seqlens),
    ):
        if t is not None:
            _check_dtype(name, t, _INDEX_DTYPES)

    if cu_seqlens is not None and (q.dim() != 4 or q.size(0) != 1):
        raise ValueError(
            "gated_delta_rule_mtp: varlen q must be [1, total_tokens, H, K], "
            f"got {tuple(q.shape)}"
        )

    K = q.size(-1)
    _scale = _resolve_scale(scale, K, "gated_delta_rule_mtp")

    _check_fused_norm_args(
        "gated_delta_rule_mtp", use_fused_gated_rmsnorm, output_gate,
        norm_weight, norm_activation, q, v.size(-1),
    )

    results = torch.ops.deepklox.gated_delta_rule_mtp(
        q, k, v,
        initial_state, initial_state_indices,
        A_log, a, dt_bias, b,
        output, intermediate_states_buffer,
        ssm_state_indices, output_state_indices,
        cu_seqlens,
        _scale, use_qk_l2norm, disable_state_update,
        use_fused_gated_rmsnorm, output_gate, norm_weight,
        norm_eps, norm_activation,
    )

    return results[0], results[1]


# ============================================================================
# Speculative verify with compact verification state: gated_delta_rule_verify
# ============================================================================


def gated_delta_rule_verify_state_size(num_v_heads: int, head_v_dim: int) -> int:
    """Return the float32 storage elements required for one verification entry.

    Each entry stores, per value head, one decay, ``head_v_dim`` update
    values, and 128 BF16 key elements packed into 64 float32 storage elements.
    This function returns a size; it does not allocate or update any tensor.
    """
    if num_v_heads <= 0 or head_v_dim not in (64, 128, 256):
        raise ValueError(
            "verify state requires positive num_v_heads and head_v_dim 64, 128 or 256"
        )
    _check_available()
    return torch.ops.deepklox.gated_delta_rule_verify_state_size(num_v_heads, head_v_dim)


def gated_delta_rule_prepare_verify_tensor(
    num_slots: int,
    num_v_heads: int,
    head_v_dim: int,
    *,
    device: Union[str, torch.device],
) -> torch.Tensor:
    """Allocate compact verification state for :func:`gated_delta_rule_verify`.

    Args:
        num_slots: Number of entries in the pool, normally
            ``batch_size * (width - 1)``. Slots may be assigned in any order.
        num_v_heads: Number of value heads.
        head_v_dim: Value-head dimension, one of 64, 128 or 256.
        device: XPU device used by the verification kernel.

    Returns:
        An uninitialized contiguous float32 tensor shaped
        ``[num_slots, gated_delta_rule_verify_state_size(num_v_heads, head_v_dim)]``.
        Allocate once outside graph capture and keep its address stable. Start
        a new sequence with ``num_replay=0``: the kernel writes entries for its
        speculative tokens before a later call restores accepted updates.
        This tensor holds update records, not recurrent-state checkpoints or
        an XPU graph. The separate ``state`` tensor owns recurrent states.
    """
    if num_slots < 0:
        raise ValueError("num_slots must be non-negative")
    if isinstance(device, str):
        device = torch.device(device)
    if device.type != "xpu":
        raise ValueError("verification state must be allocated on an XPU device")
    return torch.empty(
        (num_slots, gated_delta_rule_verify_state_size(num_v_heads, head_v_dim)),
        dtype=torch.float32,
        device=device,
    )


def gated_delta_rule_verify(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    state: torch.Tensor,
    state_slots: torch.Tensor,
    A_log: Optional[torch.Tensor],
    a: torch.Tensor,
    dt_bias: Optional[torch.Tensor],
    b: torch.Tensor,
    scale: Optional[float] = None,
    output: Optional[torch.Tensor] = None,
    verify_state: Optional[torch.Tensor] = None,
    log_slots: Optional[torch.Tensor] = None,
    num_replay: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm: bool = False,
    use_fused_gdn_gating: bool = True,
) -> torch.Tensor:
    r"""Speculative-decode verify using compact verification state.

    **Caller contract:** token 0 is the already committed input token; only
    tokens 1 onward are speculative. Every non-empty active sequence must
    accept token 0, so its accepted length is at least one. The kernel does
    not perform acceptance/rejection sampling and cannot roll back token 0.
    Use :func:`gated_delta_rule_mtp` when all input tokens may be rejected.

    A verify pass must leave, for every sequence, the state after each possible
    accepted prefix. :func:`gated_delta_rule_mtp` does that by writing one fp32
    state checkpoint per token. This op keeps one state per sequence and a small
    update record instead: it writes the state after the first token, which is always
    accepted, and records each later token (decay, per-row update, raw key) in
    a log slot of the sequence. The next verify passes ``num_replay = accepted - 1``
    and the kernel re-applies those entries to the stored state before its own
    tokens, reproducing the state after the accepted prefix bit for bit. Per
    step this reads and writes one state instead of reading one and writing one
    per token.

    For sequence ``s``:

    1. ``S = state[state_slots[s, 0]]``.
    2. ``S`` advances by the entries ``verify_state[log_slots[s, e]]``,
       ``e < num_replay[s]``; the records end at the first negative log slot.
    3. Its tokens run the gated delta rule (see
       :func:`gated_delta_rule_decode`) and write every output. The state after
       token 0 is written to ``state_slots[s, 0]``; for ``t >= 1`` it is also
       written to ``state_slots[s, t]`` when that slot is non-negative
       (optional checkpoints); token ``t >= 1`` is recorded in
       ``verify_state[log_slots[s, t - 1]]``, replacing the restored entry.

    A negative ``state_slots[s, 0]`` marks an inactive sequence: zero outputs,
    no state or log access. Index values are not checked: slots and log slots
    must be in range and distinct (no checkpoint slot equals the base slot, no
    slot is shared between sequences), and ``cu_seqlens`` must delimit at most
    ``width`` tokens per sequence inside the token tensors. Xe3p only.

    Args:
        q, k: ``[B, T, H, K]`` bfloat16, contiguous, ``K == 128``; packed
            ``[1, total, H, K]`` when ``cu_seqlens`` is given.
        v: ``[B, T, HV, V]`` bfloat16 (packed ``[1, total, HV, V]``), ``V`` in
            {64, 128, 256}, ``HV`` a multiple of ``H``.
        state: ``[pool, HV, V, K]`` float32 or bfloat16, updated in place; the
            pool axis may be strided, each slot must be row-major. The
            recurrence runs in float32 either way; a bfloat16 pool rounds the
            state on every store, so a replay no longer reproduces the previous
            call's state bit for bit.
        state_slots: ``[B, width]`` int32 or int64, ``1 <= width <= 8``;
            column 0 is the read and write slot, columns ``>= 1`` optional
            checkpoint slots.
        A_log, dt_bias: ``[HV]`` float32, float16 or bfloat16, contiguous;
            upcast to float32 in the wrapper, as in
            :func:`gated_delta_rule_mtp`. None with
            ``use_fused_gdn_gating=False``.
        a, b: raw decay and update-gate logits ``[B, T, HV]`` (packed
            ``[1, total, HV]``), bfloat16. With
            ``use_fused_gdn_gating=False``: the decay ``g`` in exp space,
            values in ``(0, 1]``, and the post-sigmoid ``beta``, float32.
        scale: query scale; None selects ``1 / sqrt(K)``.
        output: optional preallocated contiguous bfloat16 output shaped like
            ``v``, on the same device. The caller is responsible for ensuring
            it does not overlap ``q``, ``k``, ``v``, ``a``, or ``b``; overlap
            is not checked.
        verify_state: ``[pool, n]`` float32 with unit inner stride and
            ``n >= gated_delta_rule_verify_state_size(HV, V)``; one compact
            update record per slot. Allocate with
            :func:`gated_delta_rule_prepare_verify_tensor`, or provide a
            non-overlapping pool with a larger row/pool stride.
        log_slots: ``[B, width - 1]`` int32 or int64, the log slot of each
            entry; the log ends at the first negative slot (no replay or
            record past it).
        num_replay: ``[B]`` int32 or int64 entries to replay; None restores
            nothing.
            These are accepted recurrent updates from the previous
            verification, not graph replays. Set it to the accepted length
            of the sequence's last call that ran its tokens, minus one; only
            restore entries written for that sequence by that call. An
            inactive sequence, or one with no tokens in a call (varlen
            length 0), returns before the replay: its entries stay pending,
            and its next call must pass the same ``num_replay`` again (0
            drops the accepted tail). The count is clamped to this call's
            leading non-negative ``log_slots[s]`` (at most ``width - 1``),
            so a call whose ``width`` is less than the previous accepted
            length also drops the tail.
        cu_seqlens: ``[B + 1]`` int32 or int64 token offsets of packed
            inputs; each sequence has at most ``width`` tokens.
        use_qk_l2norm: L2-normalize q and k in-kernel.
        use_fused_gdn_gating: True (default): the kernel forms ``g``/``beta``
            from the raw ``a``/``b``, ``A_log`` and ``dt_bias``. False: ``a``
            and ``b`` are the precomputed float32 ``g`` and ``beta``, and
            ``A_log``/``dt_bias`` must be None.

    Index tensors may have any layout; like :func:`gated_delta_rule_mtp`, the
    wrapper converts them to contiguous int32. Contiguous int32 index tensors
    and float32 ``A_log`` / ``dt_bias`` reach the kernel without a copy; any
    other accepted dtype or layout costs one conversion kernel per tensor and
    call.

    Returns:
        The output tensor ``[B, T, HV, V]`` (packed ``[1, total, HV, V]``).

    Caller contract:
        values of state_slots/log_slots/num_replay/cu_seqlens are not validated on the host (no device sync);
        non-negative slot ids must be < the pool size. A negative state_slots[s, 0] marks an inactive sequence (zero output, no state write); a negative log slot ends that sequence's log.
        cu_seqlens must be nondecreasing and within the token range.
    """
    _check_available()
    _check_recurrent_gates(
        "gated_delta_rule_verify", use_fused_gdn_gating, q, a, b, A_log, dt_bias
    )
    _check_dtype("state", state, _RECURRENT_STATE_DTYPES)
    _check_state_slot_layout("state", state, v.size(-1), q.size(-1))
    _scale = _resolve_scale(scale, q.size(-1), "gated_delta_rule_verify")
    return torch.ops.deepklox.gated_delta_rule_verify(
        q,
        k,
        v,
        state,
        state_slots,
        A_log,
        a,
        dt_bias,
        b,
        output,
        verify_state,
        log_slots,
        num_replay,
        cu_seqlens,
        _scale,
        use_qk_l2norm,
    )
