# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional

import torch

def fp8_fp4_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
    clean_logits: bool = True,
    max_seqlen_k: int = 0,
    logits_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute non-paged MQA logits for the XPU sparse-indexer path.

    This is a unified FP8/FP4-style API aligned with DeepGEMM signatures.
    FP8 and MXFP4 are supported on XE3P.

    Args:
        q: Tuple ``(q_fp, q_scales)``.
            - FP8 path: ``q_fp`` is ``[seq_len, num_heads, head_dim]`` with
              dtype ``torch.float8_e4m3fn`` and ``q_scales`` must be ``None``.
            - FP4 path: ``q_fp`` is packed ``torch.uint8`` with shape
                ``[seq_len, num_heads, head_dim / 2]``; ``q_scales`` is packed
                UE8M0 ``torch.int32`` with shape ``[seq_len, num_heads]``.
        kv: Tuple ``(kv_fp, kv_scales)``.
            - Current FP8 path expects ``kv_fp`` as
              ``[seq_len_kv, head_dim]`` with dtype ``torch.float8_e4m3fn`` and
              ``kv_scales`` as ``[seq_len_kv]`` with dtype ``torch.float32``.
            - FP4 path: packed ``torch.uint8`` shape
                ``[seq_len_kv, head_dim / 2]`` and packed UE8M0 ``torch.int32``
                scales of shape ``[seq_len_kv]``; currently ``head_dim == 128``.
        weights: Tensor ``[seq_len, num_heads]``, dtype ``torch.float32``.
        cu_seqlen_ks: Inclusive K-start per query token, shape ``[seq_len]``,
            dtype ``torch.int32``. Not validated: ``0 <= ks <= ke <= seq_len_kv``.
        cu_seqlen_ke: Exclusive K-end per query token, shape ``[seq_len]``,
            dtype ``torch.int32``. Not validated: see ``cu_seqlen_ks``.
        All tensors must be contiguous and on the same XPU device.
        clean_logits: If ``True``, invalid positions are set to ``-inf``.
            If ``False``, only valid positions are written; callers must mask
            invalid positions before consuming the output.
        max_seqlen_k: DeepGEMM-compatible flag. Currently requires ``0``.
        logits_dtype: Output dtype selector. Currently requires
            ``torch.float32``.

    Returns:
        Tensor of shape ``[seq_len, seq_len_kv]``, dtype ``torch.float32``.
        Invalid/masked positions are ``-inf`` when ``clean_logits=True`` and
        unspecified otherwise.
    """
    q_data, q_scale = q
    kv_data, kv_scale = kv
    return torch.ops.deepklox.fp8_fp4_mqa_logits(
        q_data,
        q_scale,
        kv_data,
        kv_scale,
        weights,
        cu_seqlen_ks,
        cu_seqlen_ke,
        clean_logits,
        max_seqlen_k,
        logits_dtype,
    )


def fp8_mqa_logits(
    q: torch.Tensor,
    kv: torch.Tensor,
    kv_scales: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Legacy FP8-only wrapper of fp8_fp4_mqa_logits."""
    return fp8_fp4_mqa_logits(
        q=(q, None),
        kv=(kv, kv_scales),
        weights=weights,
        cu_seqlen_ks=cu_seqlen_ks,
        cu_seqlen_ke=cu_seqlen_ke,
        clean_logits=True,
        max_seqlen_k=0,
        logits_dtype=torch.float32,
    )


def get_paged_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_kv: int,
    num_sms: int,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Get paged MQA logits metadata.

    Currently returns a placeholder tensor with shape [num_sms + 1, 2].

    TODO: Return scheduler-produced metadata once scheduler integration is enabled.
    """
    return torch.ops.deepklox.get_paged_mqa_logits_metadata(
        context_lens,
        block_kv,
        num_sms,
        indices,
    )

def fp8_fp4_paged_mqa_logits(
    q: tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: Optional[torch.Tensor],
    max_model_len: int,
    clean_logits: bool = True,
    logits_dtype: torch.dtype = torch.float32,
    indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute paged MQA logits from packed KV cache on XPU.

    This API mirrors DeepGEMM's unified FP8/FP4 signature.
        The XPU implementation supports:
        - FP8 on XE3P.
        - MXFP4 paged logits on XE3P, with DeepGEMM-style packed inputs.

    Args:
        q: Tuple ``(q_fp, q_scales)``.
            - FP8 path: ``q_fp`` has shape
              ``[batch_size, next_n, heads, index_dim]`` with dtype
              ``torch.float8_e4m3fn``, and ``q_scales`` is ``None``.
            - FP4 path: ``q_fp`` has shape
                ``[batch_size, next_n, heads, index_dim / 2]`` with dtype
                ``torch.uint8``, and ``q_scales`` has shape
                ``[batch_size, next_n, heads, index_dim / 32]`` with dtype
                ``torch.int32`` or ``torch.uint8``.
        kv_cache: Packed paged KV cache.
            - FP8 path: shape ``[num_blocks, block_size, 1, index_dim + 4]``;
                last 4 bytes per token hold FP32 dequant scales.
            - FP4 path: shape
                ``[num_blocks, block_size, 1, index_dim / 2 + index_dim / 32]``;
                trailing bytes hold one UE8M0 scale byte per 32-value group.
        weights: Tensor ``[batch_size * next_n, heads]``, dtype
            ``torch.float32``.
        context_lens: Tensor ``[batch_size]``, dtype ``torch.int32``. Not
            validated: entries must be in ``[0, max_blocks * block_size]``.
        block_tables: Tensor ``[batch_size, max_blocks]``, dtype
            ``torch.int32``. Not validated: entries used by ``context_lens``
            must lie in ``[0, num_blocks)``.
        schedule_metadata: Optional scheduler metadata. If ``None``, a
            placeholder ``int32`` tensor with shape ``[0, 2]`` is passed.
            TODO: use real scheduler metadata once available.
        max_model_len: Output width (max context/model length).
        clean_logits: If ``True``, initialize the output to ``-inf`` before
            computing valid logits. If ``False``, invalid positions are
            unspecified and must be masked by the caller. Applies to FP8/FP4.
        logits_dtype: Output dtype selector. Currently requires
            ``torch.float32``.
        indices: Optional varlen indices (reserved pass-through).
            TODO: consume indices in kernel/scheduler path when wired.

    Returns:
        Tensor of shape ``[batch_size * next_n, max_model_len]``, dtype
        ``torch.float32``. Unfilled/invalid positions are ``-inf`` when
        ``clean_logits=True`` and unspecified otherwise.
    """
    if schedule_metadata is None:
        schedule_metadata = torch.empty(
            (0, 2),
            dtype=torch.int32,
            device=context_lens.device,
        )
    q_data, q_scale = q
    return torch.ops.deepklox.fp8_fp4_paged_mqa_logits(
        q_data,
        q_scale,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule_metadata,
        max_model_len,
        clean_logits,
        logits_dtype,
        indices,
    )


def fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: Optional[torch.Tensor],
    max_model_len: int,
) -> torch.Tensor:
    """Legacy FP8-only wrapper of fp8_fp4_paged_mqa_logits."""
    return fp8_fp4_paged_mqa_logits(
        q=(q_fp8, None),
        kv_cache=kv_cache_fp8,
        weights=weights,
        context_lens=context_lens,
        block_tables=block_tables,
        schedule_metadata=schedule_metadata,
        max_model_len=max_model_len,
        clean_logits=True,
        logits_dtype=torch.float32,
        indices=None,
    )


def get_sparse_mqa_logits_metadata(
    cu_seq_len_k_start: torch.Tensor,
    cu_seq_len_k_end: torch.Tensor,
    num_kv_tokens: int,
    sparse_kv_block_indices: torch.Tensor,
    qk_dtype: torch.dtype,
    sparse_block_kv: int,
    use_unaligned_ks: bool = False,
) -> torch.Tensor:
    """Build the schedule metadata for ``fp8_fp4_sparse_mqa_logits`` (DeepGEMM signature).

    Args:
        cu_seq_len_k_start: Inclusive KV start per query token, int32 ``[num_q_tokens]``.
        cu_seq_len_k_end: Exclusive KV end per query token, int32 ``[num_q_tokens]``.
        num_kv_tokens: Number of KV tokens.
        sparse_kv_block_indices: int32 ``[num_q_tokens, num_max_sparse_blocks]``. Each row
            starts with the valid blocks (``ceil((end - start) / sparse_block_kv)`` of them).
        qk_dtype: ``torch.float8_e4m3fn`` (MXFP8) or ``torch.int8``/``torch.uint8`` (packed MXFP4).
        sparse_block_kv: Tokens per sparse block (8 or 16).
        use_unaligned_ks: If ``True``, block ``i`` of a row covers tokens
            ``[i * sparse_block_kv + start % sparse_block_kv, +sparse_block_kv)``.

    Returns:
        Opaque int32 metadata tensor; reuse it across indexer layers of a step.
    """
    return torch.ops.deepklox.get_sparse_mqa_logits_metadata(
        cu_seq_len_k_start,
        cu_seq_len_k_end,
        num_kv_tokens,
        sparse_kv_block_indices,
        qk_dtype,
        sparse_block_kv,
        use_unaligned_ks,
    )


def fp8_fp4_sparse_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor],
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    metadata: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int,
    use_unaligned_ks: bool = False,
) -> torch.Tensor:
    """Sparse MQA logits over gathered KV blocks (DeepGEMM signature, XE3P only).

    Args:
        q: ``(q_fp, q_sf)``; ``q_fp`` is ``[num_q_tokens, 32, 128]`` ``torch.float8_e4m3fn``
            or packed MXFP4 ``[num_q_tokens, 32, 64]`` ``torch.int8``/``torch.uint8``;
            ``q_sf`` is int32 ``[num_q_tokens, 32]`` (4 packed UE8M0, granularity 32).
        kv: ``(kv_fp, kv_sf)``; ``kv_fp`` is ``[num_kv_tokens, head_dim]`` (same dtype as q),
            ``kv_sf`` is int32 ``[num_kv_tokens]``.
        weights: bf16 ``[num_q_tokens, 32]`` with ``stride(1) == 1``.
        metadata: From ``get_sparse_mqa_logits_metadata``.
        num_max_sparse_blocks: Columns of ``sparse_kv_block_indices``.
        sparse_block_kv: Tokens per sparse block.
        use_unaligned_ks: Must match the value used to build ``metadata``.

    Returns:
        bf16 ``[num_q_tokens, num_max_sparse_blocks * sparse_block_kv]``; column
        ``j * sparse_block_kv + o`` is token ``o`` of block ``j``. Columns of blocks
        ``j >= n_valid`` are left unwritten. Rows are NaN if ``metadata`` was built with
        a different ``sparse_block_kv`` / ``use_unaligned_ks``, or if the row starts past
        the end of ``kv`` (``num_kv_tokens`` larger than ``kv``).
    """
    q_data, q_scale = q
    kv_data, kv_scale = kv
    return torch.ops.deepklox.fp8_fp4_sparse_mqa_logits(
        q_data,
        q_scale,
        kv_data,
        kv_scale,
        weights,
        metadata,
        num_max_sparse_blocks,
        sparse_block_kv,
        use_unaligned_ks,
    )


def get_paged_sparse_mqa_logits_metadata(
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    indices: torch.Tensor,
    page_kv: int,
    sparse_kv_block_indices: torch.Tensor,
    qk_dtype: torch.dtype,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Build the metadata for ``fp8_fp4_paged_sparse_mqa_logits`` (DeepGEMM signature).

    Args:
        context_lens: int32 ``[num_q_tokens]``; KV length of each query token.
        block_table: int32 ``[num_q_tokens, max_pages]``; per query token, the cache
            pages of its request.
        indices: int32 ``[num_q_tokens]`` request index per query token (queries of a
            request are consecutive).
        page_kv: Tokens per cache page (multiple of ``sparse_block_kv``).
        sparse_kv_block_indices: int32 ``[num_q_tokens, num_max_sparse_blocks]``
            context-relative block indices; each row starts with its
            ``min(num_max_sparse_blocks, ceil(context_len / sparse_block_kv))`` valid blocks.
        qk_dtype: ``torch.float8_e4m3fn`` (MXFP8) or ``torch.int8``/``torch.uint8`` (packed MXFP4).
        sparse_block_kv: Tokens per sparse block (8 or 16).

    Returns:
        Opaque int32 metadata tensor (block table already resolved); reuse it across
        indexer layers of a step.
    """
    return torch.ops.deepklox.get_paged_sparse_mqa_logits_metadata(
        context_lens,
        block_table,
        indices,
        page_kv,
        sparse_kv_block_indices,
        qk_dtype,
        sparse_block_kv,
    )


def fp8_fp4_paged_sparse_mqa_logits(
    q: tuple[torch.Tensor, torch.Tensor],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    metadata: torch.Tensor,
    num_max_sparse_blocks: int,
    sparse_block_kv: int,
) -> torch.Tensor:
    """Sparse MQA logits over a paged fused KV cache (DeepGEMM signature, XE3P only).

    Args:
        q: ``(q_fp, q_sf)``; ``q_fp`` is ``[num_q_tokens, 1, 32, 128]`` ``torch.float8_e4m3fn``
            or packed MXFP4 ``[num_q_tokens, 1, 32, 64]``; ``q_sf`` is int32 ``[num_q_tokens, 1, 32]``.
        kv_cache: uint8 ``[num_pages, page_kv, 1, head_dim_bytes + 4]``. Each page holds
            ``page_kv`` token rows of ``head_dim_bytes`` followed by ``page_kv`` packed
            UE8M0 int32 scales; the page stride must be a multiple of 512 bytes.
        weights: bf16 ``[num_q_tokens, 32]`` with ``stride(1) == 1``.
        metadata: From ``get_paged_sparse_mqa_logits_metadata``.
        num_max_sparse_blocks: Columns of ``sparse_kv_block_indices``.
        sparse_block_kv: Tokens per sparse block.

    Returns:
        bf16 ``[num_q_tokens, num_max_sparse_blocks * sparse_block_kv]``; column
        ``j * sparse_block_kv + o`` is context token ``block_j * sparse_block_kv + o``.
        Columns of blocks ``j >= n_valid`` are left unwritten. Rows are NaN if ``metadata``
        was built with a different ``sparse_block_kv``; blocks are NaN if their page lies
        past the end of ``block_table`` or is not in ``[0, num_pages)``.
    """
    q_data, q_scale = q
    return torch.ops.deepklox.fp8_fp4_paged_sparse_mqa_logits(
        q_data,
        q_scale,
        kv_cache,
        weights,
        metadata,
        num_max_sparse_blocks,
        sparse_block_kv,
    )
