# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sparge attention (SpargeAttn, ICML 2025) for CRI/Xe3P.

Two separable layers:

* **Router** - the Sparge policy. :func:`sparge_route` pools Q and K per block,
  measures each block's self-similarity, scores pooled Q against pooled K and
  keeps the top-k (or top-CDF) K blocks of every query block. Blocks that are
  not self-similar are always kept, as in the reference. The result is
  backend-independent block-sparse metadata.
* **Block-sparse execution** - :func:`block_sparse_attn` runs an existing
  attention kernel whose mainloop walks the metadata instead of the full K
  range (``SparseKV``):

  - ``"sage_v3_hybrid"``: SageAttention V3 Hybrid (MXFP4 QK, MXFP8 PV);
    BF16, ``B=1``, ``Hq == Hkv``, ``D`` in {128, 256}, non-causal.
  - ``"sage_v3_pure"``: SageAttention V3 pure-MXFP4 (MXFP4 QK and PV); BF16,
    ``B=1``, ``Hq == Hkv``, ``D=128``, non-causal, ``Sq`` may differ from ``Skv``.
  - ``"fa"``: XE3 MHA prefill (BF16/FP16); any batch, GQA, ``D`` in {64, 128},
    causal or not.

Metadata contract (shared with BSA): ``index`` int32 ``[B, Hq, Nq, max_blocks]``
holds, per query block, the ids of the attended K route blocks ascending in its
first ``count`` entries; ``count`` int32 ``[B, Hq, Nq]`` is in ``[1, max_blocks]``.
``Nq = ceil(Sq / BLK_Q)`` where ``BLK_Q`` is the backend's work-group query
tile (:func:`block_shape`); a route K block spans ``k_block_size`` tokens, a
multiple of the backend's ``BLK_K``.
"""

import math
from typing import Optional, Tuple, Union

import torch

from .sageattn_interface import (
    _attention_shape,
    _check_v3_hybrid_available,
    _check_v3_pure_available,
    _normalize_layout,
    _validate_v3_hybrid_qkv,
    _validate_v3_pure_qkv,
)

_HAS_POOL_SIM = hasattr(torch.ops.deepklox, "sparge_pool_sim")
_HAS_HYBRID_SPARSE = hasattr(torch.ops.deepklox, "sageattn_v3_hybrid_block_sparse")
_HAS_PURE_SPARSE = hasattr(torch.ops.deepklox, "sageattn_v3_block_sparse")
_HAS_FA_SPARSE = hasattr(torch.ops.deepklox, "mha_xe3_prefill_block_sparse")

BACKENDS = ("sage_v3_hybrid", "sage_v3_pure", "fa")
DEFAULT_K_BLOCK_SIZE = 128

HyperParam = Union[float, torch.Tensor]


# ---------------------------------------------------------------------------
# Backend geometry
# ---------------------------------------------------------------------------
def block_shape(backend: str, head_dim: int, is_causal: bool = False) -> Tuple[int, int]:
    """``(BLK_Q, BLK_K)`` of ``backend``: one metadata row per ``BLK_Q`` query
    rows; route K blocks must be ``BLK_K`` times a power of two."""
    if backend == "sage_v3_hybrid":
        if not _HAS_HYBRID_SPARSE:
            raise RuntimeError(
                "This extension was built without the block-sparse SageAttention "
                "V3 Hybrid. Rebuild on CRI with XPU_BUILD_WITH_XE3P=1 and "
                "DEEPKLOX_SAGEATTN_V3_HYBRID=1."
            )
        if is_causal:
            raise ValueError("the sage_v3_hybrid backend is non-causal")
        blk_q, blk_k = torch.ops.deepklox.sageattn_v3_hybrid_block_shape(head_dim)
    elif backend == "sage_v3_pure":
        if not _HAS_PURE_SPARSE:
            raise RuntimeError(
                "This extension was built without the block-sparse SageAttention "
                "V3 pure-MXFP4. Rebuild on CRI with XPU_BUILD_WITH_XE3P=1 and "
                "DEEPKLOX_SAGEATTN_V3=1."
            )
        if is_causal:
            raise ValueError("the sage_v3_pure backend is non-causal")
        blk_q, blk_k = torch.ops.deepklox.sageattn_v3_block_shape(head_dim)
    elif backend == "fa":
        if not _HAS_FA_SPARSE:
            raise RuntimeError(
                "This extension was built without the block-sparse XE3 MHA "
                "prefill. Rebuild on CRI with XPU_BUILD_WITH_XE3P=1, the "
                "mha_prefill kernel group and DEEPKLOX_SPARGE=1."
            )
        blk_q, blk_k = torch.ops.deepklox.mha_xe3_prefill_block_shape(head_dim, is_causal)
    else:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    return int(blk_q), int(blk_k)


def _check_k_block(k_block_size: int, blk_k: int) -> None:
    tiles = k_block_size // blk_k if blk_k > 0 else 0
    if k_block_size <= 0 or k_block_size % blk_k != 0 or tiles & (tiles - 1):
        raise ValueError(f"k_block_size must be {blk_k} times a power of two, got {k_block_size}")


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------
def _per_head(value: HyperParam, heads: int, device: torch.device, name: str) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        if value.dim() > 1 or (value.dim() == 1 and value.numel() != heads):
            raise ValueError(f"{name} tensor must be a scalar or have {heads} elements")
        return value.to(device=device, dtype=torch.float32).expand(heads).contiguous()
    return torch.full((heads,), float(value), device=device, dtype=torch.float32)


def _pool_sim_reference(
    x: torch.Tensor, tensor_layout: str, block_size: int, mean: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Torch fallback of ``torch.ops.deepklox.sparge_pool_sim``, used off-device and for the
    dtypes / head dims the kernel does not cover: per-block mean of ``x``
    (``[B,H,N,D]``) and mean pairwise cosine of the block's tokens after
    subtracting ``mean`` (``[B,H,N]``), float32."""
    layout = _normalize_layout(tensor_layout)
    if layout == "NHD":
        x = x.transpose(1, 2)
    B, H, S, D = x.shape
    n = -(-S // block_size)
    valid = torch.full((n,), float(block_size), device=x.device)
    valid[-1] = S - (n - 1) * block_size

    def blocks_of(t):
        return torch.nn.functional.pad(t, (0, 0, 0, n * block_size - S)).view(B, H, n, block_size, D)

    x = x.float()
    pooled = blocks_of(x).sum(3) / valid.view(1, 1, n, 1)
    centered = blocks_of(x - mean.view(B, H, 1, D) if mean is not None else x)
    norm = centered.norm(dim=-1, keepdim=True)
    unit = torch.where(norm > 0, centered / norm.clamp_min(1e-30), torch.zeros_like(centered))
    sim = unit.sum(3).square().sum(-1) / valid.square().view(1, 1, n)
    return pooled, sim


def _pool_sim(x, layout, block_size, mean=None, with_sim=True):
    if (_HAS_POOL_SIM and x.is_xpu and x.dtype in (torch.bfloat16, torch.float16)
            and x.shape[-1] in (64, 128, 256) and x.stride(-1) == 1):
        empty = torch.empty(0, dtype=torch.float32, device=x.device)
        pooled, sim = torch.ops.deepklox.sparge_pool_sim(
            x, layout == "NHD", block_size,
            empty if mean is None else mean.contiguous(), with_sim)
        return pooled, (sim if with_sim else None)
    pooled, sim = _pool_sim_reference(x, layout, block_size, mean)
    return pooled, (sim if with_sim else None)


def _sequence_mean(pooled: torch.Tensor, seq_len: int, block_size: int) -> torch.Tensor:
    """Sequence mean ``[B,H,D]`` from block means ``[B,H,N,D]`` (tail block
    weighted by its length), so smooth_k needs no extra pass over K."""
    n = pooled.shape[2]
    weight = torch.full((n,), float(block_size), device=pooled.device)
    weight[-1] = seq_len - (n - 1) * block_size
    return (pooled * weight.view(1, 1, n, 1)).sum(2) / seq_len


def _can_force(simthreshd1: HyperParam) -> bool:
    # The mean pairwise cosine is never negative, so a negative threshold
    # never forces a block and the similarity pass can be skipped.
    if isinstance(simthreshd1, torch.Tensor):
        return bool((simthreshd1 >= 0).any())
    return float(simthreshd1) >= 0


def _cdf_block_count(cdf: torch.Tensor, thr: torch.Tensor) -> torch.Tensor:
    """Blocks to keep so the retained mass reaches ``thr``.

    ``cdf`` is the descending-sorted running sum ``[..., nk]`` and ``thr`` an
    optionally-broadcast threshold that must be expandable over ``cdf``'s leader
    dimensions (``searchsorted`` itself does not broadcast, so it is expanded
    here). ``searchsorted`` returns a zero-based insertion index while the
    result is used as a block COUNT, so the left insertion point plus one is
    needed: with probabilities ``[0.6, 0.3, 0.1]`` (``cdf = [0.6, 0.9, 1.0]``)
    and ``thr = 0.8`` the answer is two blocks, not one -- index 1 alone would
    keep only the 0.6-mass block.
    """
    values = thr.expand(tuple(cdf.shape[:-1]) + (1,)).contiguous()
    return torch.searchsorted(cdf, values, right=False) + 1


def _causal_block_mask(nq, nk, q_block, k_block, sq, sk, device) -> torch.Tensor:
    # Bottom-right aligned, the XE3 prefill convention (row i sees keys <= i + Sk - Sq).
    last_row = torch.clamp(torch.arange(1, nq + 1, device=device) * q_block, max=sq) - 1 + (sk - sq)
    first_key = torch.arange(nk, device=device) * k_block
    return first_key.view(1, nk) <= last_row.view(nq, 1)


def block_map_to_metadata(block_map: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bool ``[B, H, Nq, Nk]`` block map -> ``(index, count)`` metadata."""
    nk = block_map.shape[-1]
    count = block_map.sum(-1, dtype=torch.int32)
    ids = torch.arange(nk, device=block_map.device, dtype=torch.int32).expand_as(block_map)
    keyed = torch.where(block_map, ids, nk)
    index = keyed.sort(-1).values.clamp_max_(nk - 1).to(torch.int32)
    return index.contiguous(), count.contiguous()


def sparge_route(
    q: torch.Tensor,
    k: torch.Tensor,
    *,
    q_block: int,
    k_block: int,
    tensor_layout: str = "HND",
    topk: Optional[HyperParam] = 0.5,
    cdfthreshd: Optional[HyperParam] = None,
    simthreshd1: HyperParam = -0.1,
    is_causal: bool = False,
    attention_sink: bool = False,
    smooth_k: bool = True,
    scale: Optional[float] = None,
    return_block_map: bool = False,
):
    """Sparge block selection; returns ``(index, count)`` (plus the bool block
    map with ``return_block_map=True``).

    ``topk`` is the fraction of K blocks KEPT per query block (SpargeAttn
    semantics; BSA/PR-style ``sparsity`` is ``1 - topk``); exactly one of
    ``topk`` and ``cdfthreshd`` must be set. Each may be a float or a per-head
    ``[H]`` tensor. ``simthreshd1``: blocks whose mean pairwise cosine is not
    above it are always attended (Q: whole row, K: whole column); the default
    ``-0.1`` disables this, since the mean cosine is never negative.
    ``is_causal`` drops K blocks entirely past each query block's diagonal and
    always keeps K block 0, so no row's first visited tile is fully masked.
    """
    if (topk is None) == (cdfthreshd is None):
        raise ValueError("exactly one of topk and cdfthreshd must be set")
    layout = _normalize_layout(tensor_layout)
    B, H, Sq, D = _attention_shape(q, layout)
    Bk, Hk, Sk, Dk = _attention_shape(k, layout)
    if B != Bk or D != Dk or Hk <= 0 or H % Hk != 0:
        raise ValueError("q and k must share batch and head_dim, with Hq divisible by Hkv")
    if q_block <= 0 or k_block <= 0:
        raise ValueError("q_block and k_block must be positive")
    device = q.device

    need_sim = _can_force(simthreshd1)
    pooled_q, sim_q = _pool_sim(q, layout, q_block, with_sim=need_sim)
    pooled_k, sim_k = _pool_sim(k, layout, k_block, with_sim=False)
    if smooth_k:
        mean = _sequence_mean(pooled_k, Sk, k_block)  # [B, Hk, D]
        if need_sim:
            _, sim_k = _pool_sim(k, layout, k_block, mean, with_sim=True)
        # A per-row constant shift of the scores: softmax / top-k unchanged.
        pooled_k = pooled_k - mean.unsqueeze(2)
    elif need_sim:
        _, sim_k = _pool_sim(k, layout, k_block, with_sim=True)
    if Hk != H:
        group = H // Hk
        pooled_k = pooled_k.repeat_interleave(group, dim=1)
        if need_sim:
            sim_k = sim_k.repeat_interleave(group, dim=1)
    nq, nk = pooled_q.shape[2], pooled_k.shape[2]

    if need_sim:
        sim_thr = _per_head(simthreshd1, H, device, "simthreshd1").view(1, H, 1)
        q_force = ~(sim_q > sim_thr)
        k_force = ~(sim_k > sim_thr)
    causal = _causal_block_mask(nq, nk, q_block, k_block, Sq, Sk, device) if is_causal else None

    if scale is None:
        scale = D ** -0.5
    score = torch.matmul(pooled_q, pooled_k.transpose(-1, -2)) * scale
    if need_sim:
        score = score.masked_fill(k_force[:, :, None, :], float("-inf"))
    if causal is not None:
        score = score.masked_fill(~causal, float("-inf"))
    prob = torch.softmax(score, dim=-1).nan_to_num_(0.0)
    if cdfthreshd is None and not isinstance(topk, torch.Tensor):
        # One ratio for every head: a partial top-k instead of a full sort.
        num = max(1, min(nk, int(float(topk) * nk)))
        order = prob.topk(num, dim=-1).indices
        block_map = torch.zeros_like(prob, dtype=torch.bool).scatter_(-1, order, True)
    else:
        sorted_prob, order = prob.sort(dim=-1, descending=True)
        if cdfthreshd is not None:
            cdf = sorted_prob.cumsum(dim=-1).contiguous()
            thr = _per_head(cdfthreshd, H, device, "cdfthreshd").view(1, H, 1, 1)
            # Keep every block up to and including the first one whose running
            # mass reaches the threshold.
            num = _cdf_block_count(cdf, thr).squeeze(-1)
        else:
            keep = _per_head(topk, H, device, "topk")
            num = (keep * nk).to(torch.int64).view(1, H, 1).expand(B, H, nq)
        num = num.clamp(1, nk)
        ranked = torch.arange(nk, device=device).view(1, 1, 1, nk) < num.unsqueeze(-1)
        block_map = torch.zeros_like(ranked).scatter_(-1, order, ranked)
    if need_sim:
        block_map |= k_force[:, :, None, :]
        block_map |= q_force[..., None]
    if causal is not None:
        block_map &= causal
        block_map[..., 0] = True
    if attention_sink:
        block_map[..., 0] = True

    index, count = block_map_to_metadata(block_map)
    if return_block_map:
        return index, count, block_map
    return index, count


# ---------------------------------------------------------------------------
# Block-sparse execution
# ---------------------------------------------------------------------------
def validate_metadata(index: torch.Tensor, count: torch.Tensor, shape: Tuple[int, int, int], num_k_blocks: int) -> None:
    """Check the metadata contract; synchronizes the device once."""
    B, H, nq = shape
    if index.dtype != torch.int32 or count.dtype != torch.int32:
        raise ValueError("index and count must be int32")
    if index.dim() != 4 or tuple(index.shape[:3]) != (B, H, nq) or index.shape[3] <= 0:
        raise ValueError(f"index must be [{B}, {H}, {nq}, max_blocks>0], got {tuple(index.shape)}")
    if tuple(count.shape) != (B, H, nq):
        raise ValueError(f"count must be [{B}, {H}, {nq}], got {tuple(count.shape)}")
    max_blocks = index.shape[3]
    active = torch.arange(max_blocks, device=index.device).view(1, 1, 1, -1) < count.unsqueeze(-1)
    ok = (index >= 0) & (index < num_k_blocks)
    ascending = torch.ones_like(ok)
    ascending[..., 1:] = index[..., 1:] > index[..., :-1]
    bad = ((count < 1) | (count > max_blocks)).any() | (active & ~(ok & ascending)).any()
    if bool(bad):
        raise ValueError(
            "invalid block-sparse metadata: every count must be in [1, max_blocks] and "
            f"each active prefix strictly ascending ids in [0, {num_k_blocks})"
        )


def _reduce_mask_rows(block_mask: torch.Tensor, factor: int, nq: int) -> torch.Tensor:
    """Pad the logical tail and OR-reduce to one row per backend tile."""
    B, H, rows, nk = block_mask.shape
    padded = nq * factor
    if rows > padded:
        raise ValueError(f"block_mask has {rows} query rows, more than {padded}")
    mask = torch.nn.functional.pad(block_mask.bool(), (0, 0, 0, padded - rows))
    return mask.reshape(B, H, nq, factor, nk).any(dim=3)


def _run_sage_v3_hybrid(q, k, v, index, count, layout, k_block_size, sm_scale, return_lse, hmt):
    _check_v3_hybrid_available(q.device)
    _validate_v3_hybrid_qkv(q, k, v, layout)
    D = q.shape[-1]
    if sm_scale is not None and abs(sm_scale - D ** -0.5) > 1e-12:
        raise ValueError("the sage_v3_hybrid backend uses the fixed scale 1/sqrt(D)")
    B, H, S, _ = _attention_shape(q, layout)
    out = torch.empty(tuple(q.shape), dtype=torch.bfloat16, device=q.device)
    lse = (torch.empty((B, H, S), dtype=torch.float32, device=q.device) if return_lse
           else torch.empty(0, dtype=torch.float32, device=q.device))
    torch.ops.deepklox.sageattn_v3_hybrid_block_sparse(q, k, v, out, layout == "NHD", lse, index, count, k_block_size, hmt)
    return (out, lse) if return_lse else out


def _run_sage_v3_pure(q, k, v, index, count, layout, k_block_size, sm_scale, return_lse):
    _check_v3_pure_available(q.device)
    _validate_v3_pure_qkv(q, k, v, layout)
    D = q.shape[-1]
    if sm_scale is not None and abs(sm_scale - D ** -0.5) > 1e-12:
        raise ValueError("the sage_v3_pure backend uses the fixed scale 1/sqrt(D)")
    B, H, S, _ = _attention_shape(q, layout)
    out = torch.empty(tuple(q.shape), dtype=torch.bfloat16, device=q.device)
    lse = (torch.empty((B, H, S), dtype=torch.float32, device=q.device) if return_lse
           else torch.empty(0, dtype=torch.float32, device=q.device))
    torch.ops.deepklox.sageattn_v3_block_sparse(q, k, v, out, layout == "NHD", lse, index, count, k_block_size)
    return (out, lse) if return_lse else out


def _to_varlen(x: torch.Tensor, layout: str) -> torch.Tensor:
    """Flatten ``[B, H, S, D]`` / ``[B, S, H, D]`` to packed varlen ``[B*S, H, D]``.

    The result must be contiguous: the kernel derives a sequence's offset as
    ``cu_seqlens[b] * stride(0)``, so any leftover stride from a strided view
    (e.g. an NHD input sliced as ``x[:, ::2]``) would corrupt every batch after
    the first.
    """
    if layout == "NHD":
        B, S, H, D = x.shape
        return x.reshape(B * S, H, D).contiguous()
    B, H, S, D = x.shape
    if B == 1:
        return x[0].transpose(0, 1)  # [S, H, D] view, one sequence: no batch offset
    return x.transpose(1, 2).reshape(B * S, H, D).contiguous()


def _fa_scale(sm_scale: Optional[float]) -> float:
    """Validated ``sm_scale`` for the FA backend, with ``-1.0`` as the "use
    1/sqrt(D)" sentinel. The native wrapper reads *every* nonpositive value as
    that sentinel, so a nonpositive scale here would route with one scale and
    execute with the default one."""
    if sm_scale is None:
        return -1.0
    scale = float(sm_scale)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"the fa backend needs a positive finite sm_scale, got {sm_scale}")
    return scale


def _run_fa(q, k, v, index, count, layout, k_block_size, is_causal, sm_scale, return_lse):
    if q.device.type != "xpu" or q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("the fa backend requires bf16/fp16 XPU tensors")
    scale = _fa_scale(sm_scale)
    B, Hq, Sq, D = _attention_shape(q, layout)
    _, _, Sk, _ = _attention_shape(k, layout)
    qv, kv, vv = (_to_varlen(t, layout) for t in (q, k, v))
    # `out_v` is the packed [B*Sq, Hq, D] view the kernel writes; `out` is returned.
    if layout == "HND" and B == 1:
        out = torch.empty((Hq, Sq, D), dtype=q.dtype, device=q.device)
        out_v = out.transpose(0, 1)
    else:
        out = torch.empty((B * Sq, Hq, D), dtype=q.dtype, device=q.device)
        out_v = out
    lse = torch.empty((B * Sq, Hq), dtype=torch.float32, device=q.device)
    cu_q = torch.arange(0, (B + 1) * Sq, Sq, dtype=torch.int32, device=q.device)
    cu_k = torch.arange(0, (B + 1) * Sk, Sk, dtype=torch.int32, device=q.device)
    torch.ops.deepklox.mha_xe3_prefill_block_sparse(
        qv, kv, vv, out_v, lse, cu_q, cu_k, Sq, Sk, index, count, k_block_size,
        scale, is_causal)
    if layout == "NHD":
        out = out.view(B, Sq, Hq, D)
    elif B == 1:
        out = out.view(1, Hq, Sq, D)
    else:
        out = out.view(B, Sq, Hq, D).transpose(1, 2).contiguous()
    if return_lse:
        return out, lse.view(B, Sq, Hq).transpose(1, 2).contiguous()
    return out


def _validate_qkv_shapes(q, k, v, layout: str) -> None:
    """Q/K/V must agree on batch, head_dim and the K/V sequence length, and
    ``Hq`` must be a multiple of ``Hkv``. The backends size the packed
    ``cu_seqlens``, the output buffer and the metadata row count from Q, so a
    mismatched K/V batch would walk past the flattened allocation."""
    B, Hq, _, D = _attention_shape(q, layout)
    Bk, Hkv, Sk, Dk = _attention_shape(k, layout)
    Bv, Hv, Sv, Dv = _attention_shape(v, layout)
    if B != Bk or B != Bv:
        raise ValueError(f"q, k and v must share the batch size, got {B}, {Bk} and {Bv}")
    if Dk != D or Dv != D:
        raise ValueError(f"q, k and v must share head_dim, got {D}, {Dk} and {Dv}")
    if Sv != Sk:
        raise ValueError(f"k and v must share the sequence length, got {Sk} and {Sv}")
    if Hv != Hkv:
        raise ValueError(f"k and v must share the number of heads, got {Hkv} and {Hv}")
    if Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv}")


def block_sparse_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    index: Optional[torch.Tensor] = None,
    count: Optional[torch.Tensor] = None,
    *,
    block_mask: Optional[torch.Tensor] = None,
    mask_q_block: Optional[int] = None,
    k_block_size: int = DEFAULT_K_BLOCK_SIZE,
    tensor_layout: str = "HND",
    backend: str = "sage_v3_hybrid",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    validate: bool = True,
    hmt: bool = False,
):
    """Attention over caller-supplied block-sparse metadata.

    Pass either ``(index, count)`` (see the module docstring) or a bool
    ``block_mask`` ``[B, Hq, ceil(Sq / mask_q_block), Nk]`` with query rows of
    ``mask_q_block`` tokens (default: the backend's ``BLK_Q``) and K columns of
    ``k_block_size`` tokens. The row count must be exactly
    ``ceil(Sq / mask_q_block)``; a finer mask is OR-reduced to ``BLK_Q`` rows,
    which can only add blocks. ``validate`` checks the metadata contract at
    the cost of one device synchronization. ``hmt=True`` applies the Hadamard
    rotation of Q and K before MXFP4 quantization (``sage_v3_hybrid``, D=128
    only); other backends reject it.
    """
    layout = _normalize_layout(tensor_layout)
    if hmt and backend != "sage_v3_hybrid":
        raise ValueError(f"hmt is only supported by the sage_v3_hybrid backend, not {backend!r}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("block_sparse_attn requires rank-4 Q/K/V tensors")
    _validate_qkv_shapes(q, k, v, layout)
    B, Hq, Sq, D = _attention_shape(q, layout)
    _, _, Sk, _ = _attention_shape(k, layout)
    blk_q, blk_k = block_shape(backend, D, is_causal)
    _check_k_block(k_block_size, blk_k)
    nq = -(-Sq // blk_q)
    nk = -(-Sk // k_block_size)

    if block_mask is not None:
        if index is not None or count is not None:
            raise ValueError("pass either block_mask or (index, count), not both")
        mask_q_block = blk_q if mask_q_block is None else int(mask_q_block)
        if mask_q_block <= 0 or blk_q % mask_q_block:
            raise ValueError(
                f"mask_q_block must be a positive divisor of the backend BLK_Q={blk_q}")
        rows = -(-Sq // mask_q_block)
        if block_mask.dim() != 4 or tuple(block_mask.shape[:2]) != (B, Hq) or block_mask.shape[3] != nk:
            raise ValueError(f"block_mask must be [{B}, {Hq}, {rows}, {nk}], got {tuple(block_mask.shape)}")
        if block_mask.shape[2] != rows:
            raise ValueError(
                f"block_mask must have exactly ceil(Sq / mask_q_block) = {rows} query rows, "
                f"got {block_mask.shape[2]}")
        block_mask = _reduce_mask_rows(block_mask, blk_q // mask_q_block, nq)
        index, count = block_map_to_metadata(block_mask)
    elif index is None or count is None:
        raise ValueError("pass (index, count) or block_mask")
    if validate:
        validate_metadata(index, count, (B, Hq, nq), nk)

    if backend == "sage_v3_hybrid":
        return _run_sage_v3_hybrid(q, k, v, index, count, layout, k_block_size, sm_scale, return_lse, hmt)
    if backend == "sage_v3_pure":
        return _run_sage_v3_pure(q, k, v, index, count, layout, k_block_size, sm_scale, return_lse)
    return _run_fa(q, k, v, index, count, layout, k_block_size, is_causal, sm_scale, return_lse)


def sparge_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    topk: Optional[HyperParam] = 0.5,
    cdfthreshd: Optional[HyperParam] = None,
    simthreshd1: HyperParam = -0.1,
    is_causal: bool = False,
    attention_sink: bool = False,
    smooth_k: bool = True,
    tensor_layout: str = "HND",
    backend: str = "sage_v3_hybrid",
    k_block_size: int = DEFAULT_K_BLOCK_SIZE,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    return_sparsity: bool = False,
    hmt: bool = False,
):
    """SpargeAttn: :func:`sparge_route` then :func:`block_sparse_attn`.

    The query route block is the backend's ``BLK_Q`` (512 for the D=128
    hybrid and non-causal FA, 256 for causal FA / D=256 hybrid / pure V3),
    coarser than
    the reference's 128. ``return_sparsity`` appends the fraction of
    attendable K blocks skipped. The reference's in-kernel ``pvthreshd``
    PV skip is not implemented. ``hmt`` is forwarded to
    :func:`block_sparse_attn`; routing always uses the unrotated Q and K.
    """
    layout = _normalize_layout(tensor_layout)
    D = q.shape[-1]
    blk_q, blk_k = block_shape(backend, D, is_causal)
    _check_k_block(k_block_size, blk_k)
    if backend == "fa":
        _fa_scale(sm_scale)  # reject a scale the kernel would rewrite, before routing
    index, count, block_map = sparge_route(
        q, k, q_block=blk_q, k_block=k_block_size, tensor_layout=layout,
        topk=topk, cdfthreshd=cdfthreshd, simthreshd1=simthreshd1,
        is_causal=is_causal, attention_sink=attention_sink, smooth_k=smooth_k,
        scale=sm_scale, return_block_map=True)
    result = block_sparse_attn(
        q, k, v, index, count, k_block_size=k_block_size, tensor_layout=layout,
        backend=backend, is_causal=is_causal, sm_scale=sm_scale,
        return_lse=return_lse, validate=False, hmt=hmt)
    if not return_sparsity:
        return result
    if is_causal:
        _, _, Sq, _ = _attention_shape(q, layout)
        _, _, Sk, _ = _attention_shape(k, layout)
        nq, nk = block_map.shape[-2:]
        rows = _causal_block_mask(nq, nk, blk_q, k_block_size, Sq, Sk, q.device).sum(-1)
        kept, attendable = _causal_attended(count, rows)
        sparsity = 1.0 - kept / float(attendable) if attendable else 0.0
    else:
        sparsity = 1.0 - count.sum().item() / float(block_map.numel())
    if isinstance(result, tuple):
        return (*result, sparsity)
    return result, sparsity


def _causal_attended(count: torch.Tensor, attendable_rows: torch.Tensor) -> Tuple[float, int]:
    """``(kept, attendable)`` K-block counts, both summed over every row.

    With bottom-right alignment and ``Sq > Sk`` a leading query block can have
    no key at all, yet the router keeps block 0 as a placeholder so the walk
    starts on a visited tile. Counting that placeholder as attended would let
    the reported sparsity drop below zero, so only blocks an attendable row can
    actually reach are counted.
    """
    rows = attendable_rows.view(1, 1, -1).to(count.dtype)
    kept = float(torch.minimum(count, rows).sum().item())
    return kept, int(attendable_rows.sum().item()) * count.shape[0] * count.shape[1]


def normalize_sparsity(sparsity: Optional[float]) -> Optional[float]:
    """PR-style ``sparsity`` (fraction of K blocks DROPPED) for the SageAttention
    V3 entry points: ``None``/``0`` means dense, otherwise must be in [0, 1)."""
    if sparsity is None:
        return None
    sparsity = float(sparsity)
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    return sparsity if sparsity > 0.0 else None
