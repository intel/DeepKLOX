# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""moe_permute / moe_unpermute: the token <-> expert-grouped row permutation
around deepklox.moe_gemm, for the vLLM modular MoE path.

    hidden_states + topk_ids -> moe_permute -> moe_gemm(W1) -> act/quant
        -> moe_gemm(W2) -> moe_unpermute(topk_weights) -> [T, H] in token order

moe_permute returns m_counts (int32 [num_local_experts]) that moe_gemm takes
as is, and nothing in either op reads device data on the host. With a
MoEPermuteWorkspace (sized once for the largest batch) and caller-owned `out`
tensors, a call allocates nothing.

Row order inside one expert is NOT part of the contract (the current kernel
keeps route order, token * topk + slot, so it is deterministic); restore rows
only through the returned inv_permuted_idx / permuted_idx.

Accuracy: moe_permute copies bits, so it is exact. moe_unpermute accumulates
in fp32 and rounds once on store; tests/test_moe_permute.py holds it to
atol = rtol = 2e-2 for bf16 / fp16 outputs, and the full layer
(permute -> moe_gemm -> SiLU-and-mul -> moe_gemm -> unpermute) to
atol = rtol = 2e-2 and a relative (Frobenius) error below 1e-2 against an
fp32 per-expert reference.
"""
from dataclasses import dataclass
from typing import Optional

import torch

from .moe_scales import XE3_TENSOR_SCALE_K, scale_a_max_elems

_INT32_MAX = 2**31 - 1
_SCALE_DTYPES = (torch.float32, torch.float16, torch.float8_e8m0fnu)


def _scale_elems(routes, num_local_experts, scale_k, dtype, pad, tensor):
    """Elements of the permuted a_scale buffer: one row per route, or moe_gemm's
    padded surface for the worst case of counts."""
    if not pad:
        return routes * scale_k
    sks = XE3_TENSOR_SCALE_K if tensor else scale_k
    return scale_a_max_elems(routes, num_local_experts, sks, dtype.itemsize)


def _require_kernels():
    if not hasattr(torch.ops.deepklox, "moe_permute"):
        raise RuntimeError(
            "moe_permute is not built; it needs DEEPKLOX_ENABLED_KERNELS "
            "including moe")


@dataclass
class MoEPermuteWorkspace:
    """Reusable buffers for moe_permute, sized for up to `max_tokens` tokens.

    One workspace per stream: a workspace must not be used by two streams at
    once. Every buffer is a view sliced per call, so a smaller batch reuses it.
    """

    max_tokens: int
    topk: int
    num_local_experts: int
    hidden_size: int
    dtype: torch.dtype
    device: torch.device
    scale_k: int = 0  # 0: no a_scale buffer; 1: [T]; > 1: [T, scale_k]
    pad_a_scale: bool = False  # a_scale buffer in moe_gemm's padded layout
    scale_dtype: torch.dtype = torch.float32  # float32, float16 or float8_e8m0fnu

    def __post_init__(self):
        _require_kernels()
        routes = self.max_tokens * self.topk
        dev = torch.device(self.device)
        self.scratch = torch.empty(
            torch.ops.deepklox.moe_permute_workspace_size(routes, self.num_local_experts),
            dtype=torch.int32, device=dev)
        self.permuted_hidden_states = torch.empty(
            routes, self.hidden_size, dtype=self.dtype, device=dev)
        self.m_counts = torch.empty(
            self.num_local_experts, dtype=torch.int32, device=dev)
        self.inv_permuted_idx = torch.empty(routes, dtype=torch.int32, device=dev)
        self.permuted_idx = torch.empty(routes, dtype=torch.int32, device=dev)
        if self.scale_dtype not in _SCALE_DTYPES:
            raise ValueError(
                f"scale_dtype must be one of {_SCALE_DTYPES}, got {self.scale_dtype}")
        # scale_k 1 with E8M0 also covers the per-token fp8 scale's duplicated rows.
        tensor = self.scale_dtype == torch.float8_e8m0fnu and self.scale_k == 1
        self.permuted_a_scale = (
            torch.empty(
                _scale_elems(routes, self.num_local_experts, self.scale_k,
                             self.scale_dtype, self.pad_a_scale, tensor),
                dtype=self.scale_dtype, device=dev)
            if self.scale_k > 0 else None)
        self.expert_scale_desc = (
            torch.empty(2, self.num_local_experts + 1, dtype=torch.int32, device=dev)
            if self.pad_a_scale and self.scale_k > 0 else None)


def moe_permute(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    num_local_experts: Optional[int] = None,
    expert_map: Optional[torch.Tensor] = None,
    a_scale: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    workspace: Optional[MoEPermuteWorkspace] = None,
    pad_a_scale: bool = False,
    expert_scale_desc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor,
           torch.Tensor]:
    """Group the T * topk routes of `hidden_states` by local expert.

    Args:
      hidden_states: [T, H], rows contiguous; any dtype (copied as bytes; the
        phase-1 contract is bf16 / fp16).
      topk_ids: [T, topk] int32 or int64 global expert ids. An id outside
        [0, num_experts), or one `expert_map` sends to -1, is dropped.
      num_experts: experts in the global id space.
      num_local_experts: experts on this rank (default num_experts); without
        `expert_map` the local experts are global ids [0, num_local_experts).
        Required with `expert_map`: it is the length of m_counts and must
        equal the local weights' expert count.
      expert_map: optional int32 [num_experts] global -> local id, -1 = remote.
      a_scale: optional activation scale moved with its token: a 0-dim fp32
        tensor is per tensor (returned unchanged); otherwise [T] or
        [T, scale_k], one scale row per token (a [1] tensor is per token, so
        it needs T == 1), float32 (fp8_block, int4 x int8), float16
        (int4 x int8) or float8_e8m0fnu (MX [T, scale_k]; a 1-D E8M0 a_scale
        is the per-token fp8 scale); any other dtype raises ValueError.
      out: optional [>= T * topk, H] buffer for the grouped rows; the returned
        permuted_hidden_states is the view of its first T * topk rows.
      workspace: optional MoEPermuteWorkspace; its buffers are used for every
        output not given explicitly. With a workspace the call allocates
        nothing: a call that would need a new buffer (non-contiguous
        topk_ids, an a_scale the workspace has no buffer for, or no `out`
        while hidden_states' dtype / H differ from the workspace's) raises.
      pad_a_scale: write a per-token a_scale in moe_gemm's
        padded A-scale layout, the one pack_moe_scales_xe3 writes (each
        expert's rows padded to XE3_SCALE_ALIGN_A, K-major, each expert's
        block 64-byte aligned, padding zeroed; a 1-D E8M0 scale written
        XE3_TENSOR_SCALE_K times per row), so it goes to moe_gemm as its
        a_scale with no pack_moe_scales_xe3. It is sized for the worst case
        of counts, moe_scales.scale_a_max_elems(T * topk, E, ...), E =
        num_local_experts, and returned [1, N] ([N] for the per-token fp8
        scale), the rank moe_gemm dispatches on. False (the default) returns
        one scale row per grouped row, the layout fp8_block's a_scale needs
        (moe_gemm rejects a padded one). No effect without a per-token a_scale.
        A workspace built with another pad_a_scale raises ValueError.
      expert_scale_desc: optional int32 [2, E + 1] output when a per-token
        a_scale is padded: row 0 the exclusive scan of m_counts, row 1 each
        expert's first element in the padded surface
        (moe_scales.scale_a_block_elems), each ending with its total.
        Given without pad_a_scale and a per-token a_scale it raises
        ValueError; another shape, dtype or device raises RuntimeError.

    Returns (permuted_hidden_states [T*topk, H], permuted_a_scale or None,
    m_counts int32 [num_local_experts], inv_permuted_idx int32 [T, topk],
    permuted_idx int32 [T*topk]). Rows are expert 0 | expert 1 | ... and only
    the first sum(m_counts) are valid; permuted_idx is -1 past them and
    inv_permuted_idx is -1 for a dropped route.

    Feeding moe_gemm: pass permuted_hidden_states, m_counts and, with
    pad_a_scale, permuted_a_scale as they are, with num_tokens=T. moe_gemm
    reads m_counts on the device and touches only the rows it covers, so
    dropped routes (invalid ids, expert_map) need no slicing and nothing
    is summed on the host. With pad_a_scale=False
    permuted_a_scale is one row per grouped row in the same order, which is
    not a moe_gemm a_scale as is.
    """
    _require_kernels()
    if hidden_states.dim() != 2 or topk_ids.dim() != 2:
        raise ValueError("hidden_states must be [T, H] and topk_ids [T, topk]")
    if hidden_states.stride(1) != 1:
        raise ValueError("hidden_states must have contiguous rows (stride(1) == 1)")
    t, h = hidden_states.shape
    topk = topk_ids.shape[1]
    routes = t * topk
    if num_experts <= 0 or num_experts > _INT32_MAX:
        raise ValueError(f"num_experts must be in (0, {_INT32_MAX}], got {num_experts}")
    if num_local_experts is None:
        if expert_map is not None:
            raise ValueError("num_local_experts is required with expert_map")
        num_local_experts = num_experts
    elif num_local_experts <= 0 or num_local_experts > num_experts:
        raise ValueError(
            f"num_local_experts must be in (0, num_experts={num_experts}], "
            f"got {num_local_experts}")
    dev = hidden_states.device
    if topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_ids must be int32 or int64, got {topk_ids.dtype}")
    if expert_map is not None:
        if expert_map.device != dev or not expert_map.is_contiguous():
            raise ValueError(
                f"expert_map must be contiguous on {dev}, got device="
                f"{expert_map.device} contiguous={expert_map.is_contiguous()}")
        if expert_map.dtype != torch.int32:
            raise ValueError(f"expert_map must be int32, got {expert_map.dtype}")
        if expert_map.shape != (num_experts,):
            raise ValueError(
                f"expert_map must be [num_experts] = [{num_experts}], got "
                f"{tuple(expert_map.shape)}")
    ws = workspace
    if not topk_ids.is_contiguous():
        if ws is not None:
            raise ValueError("topk_ids must be contiguous when a workspace is given")
        topk_ids = topk_ids.contiguous()

    if ws is not None:
        if routes > ws.max_tokens * ws.topk:
            raise ValueError(
                f"workspace holds {ws.max_tokens * ws.topk} routes, got {routes}")
        if ws.num_local_experts != num_local_experts:
            raise ValueError("workspace num_local_experts differs from the call")

    per_token_scale = a_scale is not None and a_scale.dim() > 0
    pad_a_scale = pad_a_scale and per_token_scale
    if expert_scale_desc is not None and not pad_a_scale:
        raise ValueError(
            "expert_scale_desc is an output of pad_a_scale=True with a per-token a_scale")
    if ws is not None and per_token_scale and ws.pad_a_scale != pad_a_scale:
        raise ValueError(
            f"workspace was built with pad_a_scale={ws.pad_a_scale}, "
            f"the call has pad_a_scale={pad_a_scale}")

    # A 0-dim a_scale is per tensor: it needs no permutation.
    scale_out = None
    scale_in = None
    if a_scale is not None:
        if a_scale.dim() == 0:
            if a_scale.device != dev:
                raise ValueError(f"a_scale must be on {dev}, got {a_scale.device}")
            if a_scale.dtype != torch.float32:
                raise ValueError(f"a_scale must be float32, got {a_scale.dtype}")
            scale_out = a_scale
        else:
            if a_scale.dim() not in (1, 2):
                raise ValueError(
                    f"a_scale must be 0-dim, [T] or [T, scale_k], got shape "
                    f"{tuple(a_scale.shape)}")
            if a_scale.shape[0] != t:
                raise ValueError(
                    f"a_scale's first dim must be T={t}, got shape "
                    f"{tuple(a_scale.shape)}")
            if a_scale.dtype not in _SCALE_DTYPES:
                raise ValueError(
                    f"a_scale must be one of {_SCALE_DTYPES}, got {a_scale.dtype}")
            if a_scale.device != dev:
                raise ValueError(f"a_scale must be on {dev}, got {a_scale.device}")
            if not a_scale.is_contiguous():
                if ws is not None:
                    raise ValueError(
                        "a_scale must be contiguous when a workspace is given")
                a_scale = a_scale.contiguous()
            scale_in = a_scale
            scale_k = a_scale.shape[1] if a_scale.dim() == 2 else 1
            tensor = a_scale.dtype == torch.float8_e8m0fnu and a_scale.dim() == 1
            n = _scale_elems(routes, num_local_experts, scale_k, a_scale.dtype,
                             pad_a_scale, tensor)
            if ws is not None:
                if (ws.permuted_a_scale is None or ws.scale_k != scale_k
                        or ws.scale_dtype != a_scale.dtype):
                    raise ValueError(
                        f"workspace has no a_scale buffer for {a_scale.dtype} "
                        f"scale_k={scale_k} (it was built with {ws.scale_dtype} "
                        f"scale_k={ws.scale_k})")
                buf = ws.permuted_a_scale[:n]
            else:
                buf = torch.empty(n, dtype=a_scale.dtype, device=dev)
            if pad_a_scale:
                scale_out = buf if tensor else buf.view(1, n)
            else:
                scale_out = buf.view(routes, scale_k) if a_scale.dim() == 2 else buf

    desc = None
    if pad_a_scale:
        if expert_scale_desc is not None:
            desc = expert_scale_desc
        elif ws is not None:
            desc = ws.expert_scale_desc
        else:
            desc = torch.empty(2, num_local_experts + 1, dtype=torch.int32, device=dev)

    if out is None:
        if ws is not None:
            if ws.dtype != hidden_states.dtype or ws.hidden_size != h:
                raise ValueError(
                    f"workspace rows are {ws.dtype} [*, {ws.hidden_size}], "
                    f"hidden_states is {hidden_states.dtype} [*, {h}]; pass `out`")
            out = ws.permuted_hidden_states[:routes]
        else:
            out = torch.empty(routes, h, dtype=hidden_states.dtype, device=dev)

    if ws is not None:
        m_counts = ws.m_counts
        inv = ws.inv_permuted_idx[:routes].view(t, topk)
        perm = ws.permuted_idx[:routes]
        scratch = ws.scratch
    else:
        m_counts = torch.empty(num_local_experts, dtype=torch.int32, device=dev)
        inv = torch.empty(t, topk, dtype=torch.int32, device=dev)
        perm = torch.empty(routes, dtype=torch.int32, device=dev)
        scratch = torch.empty(
            torch.ops.deepklox.moe_permute_workspace_size(routes, num_local_experts),
            dtype=torch.int32, device=dev)

    if a_scale is not None and a_scale.dim() == 0:
        # The native op never touches a 0-dim a_scale (it is per tensor, not
        # permuted), so none of its overlap checks see it either: a caller
        # aliasing it with `out` or any workspace write buffer -- m_counts,
        # inv/permuted_idx, scratch -- would see that buffer's own write
        # silently clobber the scale instead of raising.
        def _overlaps(other: torch.Tensor) -> bool:
            a_lo = a_scale.data_ptr()
            a_hi = a_lo + a_scale.element_size()
            o_lo = other.data_ptr()
            o_hi = o_lo + other.nelement() * other.element_size()
            return a_lo < o_hi and o_lo < a_hi

        if any(_overlaps(buf) for buf in (out, m_counts, inv, perm, scratch)):
            raise ValueError(
                "a_scale (0-dim) must not overlap `out` or the workspace's "
                "write buffers")

    torch.ops.deepklox.moe_permute(
        hidden_states, topk_ids, expert_map, scale_in,
        num_experts, num_local_experts,
        out, scale_out if scale_in is not None else None,
        m_counts, inv, perm, scratch, desc)
    # A caller's larger `out` keeps its storage; the result is the [T * topk, H]
    # view (rows past sum(m_counts) are unwritten when routes are dropped).
    return out[:routes], scale_out, m_counts, inv, perm


def moe_a_scale_desc(
    m_counts: torch.Tensor,
    total_rows: int,
    scale_k: int,
    dtype: torch.dtype,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The descriptor of moe_gemm's padded A-scale surface for `m_counts`.

    Returns int32 [2, E + 1], E = m_counts.numel(): row 0 the exclusive scan
    of m_counts, row 1 each expert's first element in the surface
    (moe_scales.scale_a_block_elems for scale_k entries per row of `dtype`),
    each ending with its total. It is the expert_scale_desc moe_permute
    writes, for any geometry: pass it to swiglu_dynamic_quant (scale_k 1,
    float32) to have it write gemm2's A scales in the padded layout.

    Args:
      m_counts: contiguous int32 [E] on XPU, the counts moe_gemm takes; every
        count non-negative (not checked: it would sync).
      total_rows: the rows of the grouped A; sum(m_counts) must not exceed
        it, and its worst-case surface must fit int32.
      scale_k: surface entries per row (XE3_TENSOR_SCALE_K for the per-token
        fp8 scale).
      dtype: float32, float16 or float8_e8m0fnu.
      out: optional int32 [2, E + 1] buffer.
    """
    _require_kernels()
    if dtype not in _SCALE_DTYPES:
        raise ValueError(f"dtype must be one of {_SCALE_DTYPES}, got {dtype}")
    if out is None:
        out = torch.empty(2, m_counts.numel() + 1, dtype=torch.int32, device=m_counts.device)
    torch.ops.deepklox.moe_a_scale_desc(m_counts, total_rows, scale_k, dtype.itemsize, out)
    return out


def moe_pack_a_scales(
    a_scale: torch.Tensor,
    m_counts: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    expert_scale_desc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack expert-grouped A scales into moe_gemm's padded A-scale surface on
    the device, with no host sync: the device counterpart of the A half of
    moe_scales.pack_moe_scales_xe3, for scales moe_permute did not move (e.g.
    gemm2's, quantized after gemm1).

    Args:
      a_scale: contiguous [M] or [M, scale_k], rows grouped by expert in
        m_counts order (expert 0 | expert 1 | ...): float32 or float16
        (int4 x int8) or float8_e8m0fnu (MX [M, scale_k]; a 1-D E8M0
        a_scale is the per-token fp8 scale, written XE3_TENSOR_SCALE_K times
        per row). fp8_block's a_scale is not packed: moe_gemm reads it as is.
        Rows past sum(m_counts) are not read.
      m_counts: contiguous int32 [E] on a_scale's device; every count
        non-negative and sum(m_counts) at most M (moe_gemm's own precondition
        on its counts; not checked: it would sync).
      out: optional buffer of a_scale's dtype with at least
        moe_scales.scale_a_max_elems(M, E, ...) elements.
      expert_scale_desc: optional int32 [2, E + 1] output buffer.

    Returns (packed, expert_scale_desc): packed is the surface sized for the
    worst case of counts, [N] for the per-token fp8 scale and [1, N]
    otherwise (the rank moe_gemm dispatches on), padding zeroed; the
    descriptor is moe_a_scale_desc's for this geometry.
    """
    _require_kernels()
    if a_scale.dim() not in (1, 2) or a_scale.dtype not in _SCALE_DTYPES:
        raise ValueError(
            f"a_scale must be [M] or [M, scale_k] of {_SCALE_DTYPES}, got "
            f"{a_scale.dtype} {tuple(a_scale.shape)}")
    tensor = a_scale.dtype == torch.float8_e8m0fnu and a_scale.dim() == 1
    scale_k = a_scale.shape[1] if a_scale.dim() == 2 else 1
    n = _scale_elems(a_scale.shape[0], m_counts.numel(), scale_k, a_scale.dtype, True, tensor)
    if out is None:
        out = torch.empty(n, dtype=a_scale.dtype, device=a_scale.device)
    if expert_scale_desc is None:
        expert_scale_desc = torch.empty(
            2, m_counts.numel() + 1, dtype=torch.int32, device=a_scale.device)
    torch.ops.deepklox.moe_pack_a_scales(a_scale, m_counts, out, expert_scale_desc)
    packed = out.view(-1)[:n]
    return (packed if tensor else packed.view(1, n)), expert_scale_desc


def moe_unpermute(
    permuted_hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    inv_permuted_idx: torch.Tensor,
    *,
    out: Optional[torch.Tensor] = None,
    accumulate: bool = False,
) -> tuple[torch.Tensor]:
    """out[t] (+)= sum_s topk_weights[t, s] * permuted_hidden_states[inv[t, s]].

    fp32 accumulation, routes with inv == -1 skipped.

    Args:
      permuted_hidden_states: bf16 / fp16 / fp32, contiguous [>= sum(m_counts),
        H] (moe_permute's or moe_gemm's output on its grouped rows).
      topk_weights: fp32 / bf16 / fp16 [T, topk]; made contiguous by this call
        if it is not already.
      inv_permuted_idx: int32, contiguous [T, topk] (moe_permute's
        inv_permuted_idx); -1 marks a dropped route, skipped in the sum.
      out: optional [T, H] of permuted_hidden_states' dtype; must not alias
        permuted_hidden_states, topk_weights or inv_permuted_idx. accumulate
        adds into it (e.g. on top of a shared-expert output) instead of
        overwriting it.
      accumulate: add into `out` instead of overwriting it; requires `out`.

    Returns (out,). Allocates only when `out` is None or topk_weights is not
    contiguous.
    """
    _require_kernels()
    if inv_permuted_idx.dim() != 2:
        raise ValueError("inv_permuted_idx must be [T, topk]")
    if not inv_permuted_idx.is_contiguous():
        raise ValueError("inv_permuted_idx must be contiguous")
    if topk_weights.shape != inv_permuted_idx.shape:
        raise ValueError(
            f"topk_weights {tuple(topk_weights.shape)} must match "
            f"inv_permuted_idx {tuple(inv_permuted_idx.shape)}")
    t = inv_permuted_idx.shape[0]
    h = permuted_hidden_states.shape[1]
    if out is None:
        if accumulate:
            raise ValueError("accumulate=True needs `out`")
        out = torch.empty(t, h, dtype=permuted_hidden_states.dtype,
                          device=permuted_hidden_states.device)
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()
    torch.ops.deepklox.moe_unpermute(permuted_hidden_states, topk_weights, inv_permuted_idx,
                     out, accumulate)
    return (out,)
