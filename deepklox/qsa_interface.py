# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Qwen QSA kernel interfaces."""

from typing import Optional

import torch



def qsa_prepare_xpu(*args, **kwargs):
	"""Fused Qwen3.8 QSA prepare (Xe3P only).

	Caller contract (values cannot be validated without a host sync): slot
	tensors (``state_slots``, ``compressed_slots``, ``main_slots``) hold -1 or
	slots inside their cache; ``positions`` (including every MRoPE axis) lie in
	``[0, cos_sin_cache.size(0))``; ``query_starts`` is non-decreasing from 0
	to ``q.size(0)``; ``state_table`` entries and ``k_work_metadata`` rows
	index valid blocks.
	"""
	try:
		kernel = torch.ops.deepklox.qsa_prepare_xpu
	except AttributeError as exc:
		raise RuntimeError(
			"qsa_prepare_xpu was not built; install with "
			"DEEPKLOX_ENABLED_KERNELS=qsa"
		) from exc
	return kernel(*args, **kwargs)


def qsa_mqa_paged_fp8(
	q: torch.Tensor,
	k_cache: torch.Tensor,
	page_table: torch.Tensor,
	query_start_loc: torch.Tensor,
	visible_blocks: torch.Tensor,
	max_query_len: int,
	num_columns: Optional[int] = None,
	score_scale: Optional[float] = None,
) -> torch.Tensor:
	"""Xe3P FP8 paged indexer scoring matching the NVIDIA prefill path.

	Q/K are unscaled E4M3 tensors. ``query_start_loc`` contains cumulative
	packed-query offsets and may start at a non-zero offset. ``visible_blocks``
	is precomputed by QSA metadata preparation. ``score_scale`` defaults to 1.0,
	matching the unscaled NVIDIA FP8 prefill path.

	Returns an FP32 tensor with logical shape ``(rows, num_columns)``, unit
	column stride (``stride(1) == 1``), and row stride padded to a multiple of
	16 FP32 elements (64 bytes, ``stride(0) == (num_columns + 15) & ~15``) for
	Block2D store alignment. When ``rows > 1`` and ``num_columns % 16 != 0``
	the returned view is non-contiguous; consumers must honor ``stride(0)`` or
	explicitly materialize a contiguous tensor (e.g. ``logits.contiguous()``)
	before operations that require contiguity such as ``logits.view(-1)``.

	Requires a build with DEEPKLOX_ENABLED_KERNELS including qsa.
	"""
	try:
		kernel = torch.ops.deepklox.qsa_mqa_paged_fp8
	except AttributeError as exc:
		raise RuntimeError(
			"qsa_mqa_paged_fp8 was not built; install with "
			"DEEPKLOX_ENABLED_KERNELS=qsa"
		) from exc
	return kernel(
		q,
		k_cache,
		page_table,
		query_start_loc,
		visible_blocks,
		max_query_len,
		num_columns,
		score_scale,
	)


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    logical_indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    sm_scale: Optional[float] = None,
    q_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
    round_before_gate: bool = False,
) -> torch.Tensor:
    """Drop-in replacement for the upstream Triton wrapper of the same name.

    K/V caches are bf16, float8_e4m3fn (with per-tensor ``k_scale`` /
    ``v_scale`` host floats), or uint8 OCP MXFP4 (144-byte packed rows:
    bytes 0..127 hold 256 E2M1 values low-nibble-first, bytes 128..135
    hold 8 inline UE8M0 block scales per 32 dims, bytes 136..143 are
    8-byte zero padding; 16-byte aligned; ``k_scale``/``v_scale`` omitted).

    ``sm_scale`` is keyword-only and absent upstream, where it is always
    ``head_dim ** -0.5``.
    Full-FP8 Q/K/V additionally requires ``q_scale`` and returns bf16.
    ``output_gate`` is optional bf16 [rows, num_heads, head_dim], applied as
    out = out * sigmoid(output_gate).

    Caller contract (not validated, no host sync): ``logical_indices`` are
    -1 or token ids below ``block_table.size(1) * page_size`` of the row's
    request; ``block_table`` entries are in ``[0, num_pages)``;
    ``token_to_req`` is in ``[0, block_table.size(0))``.
    ``round_before_gate`` rounds the attention output and the sigmoid to bf16
    before that product, so the result is bit-identical to writing the bf16
    output and gating it in a separate bf16 kernel (with the SPV_INTEL_sigmoid
    sigmoid Triton emits for ``1 / (1 + exp(-x))``).
    """
    return torch.ops.deepklox.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        logical_indices,
        block_table,
        token_to_req,
        sm_scale,
        out,
        k_scale,
        v_scale,
        q_scale,
        output_gate,
        round_before_gate,
    )


def qsa_sparse_paged_attention_blocks(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    selected_blocks: torch.Tensor,
    query_positions: torch.Tensor,
    seq_lens: torch.Tensor,
    slot_mapping: torch.Tensor,
    compress_ratio: int,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    *,
    sm_scale: Optional[float] = None,
    output_gate: Optional[torch.Tensor] = None,
    round_before_gate: bool = False,
    blocks_ascending: bool = False,
) -> torch.Tensor:
    """``qsa_sparse_paged_attention`` over selected compression blocks.

    ``selected_blocks`` is int32 [rows, block_topk] (top-k block ids, -1
    padded). The kernels expand each row in their index read to the
    ``block_topk * compress_ratio + compress_ratio - 1`` token ids vLLM's
    ``qsa_expand_mask_block_indices`` writes: the tokens of each selected block
    visible at ``query_positions`` (int64 [rows]) within ``seq_lens`` (int32
    [num_seqs], indexed by ``token_to_req``), then the incomplete tail group;
    rows with a negative ``slot_mapping`` (int64) entry select nothing.

    The result is ``qsa_sparse_paged_attention`` over those token ids, bit for
    bit, except for the rows the prefill kernels reorder. They take more than
    1024 rows or more than 2048 rows x KV heads, and below 32 rows x KV heads a
    selection whose expanded width ``block_topk * compress_ratio +
    compress_ratio - 1`` fits in one 16-token tile (e.g. ``block_topk`` 3 at
    ``compress_ratio`` 4); other batches take the split-KV decode kernels, and
    ``DEEPKLOX_QSA_DECODE=prefill`` forces them. With bf16 or fp8 K/V,
    ``2 <= block_topk <= 512`` and more rows than sequences (``seq_lens``
    entries) they walk a row with ``block_topk`` complete blocks, i.e.
    ``min((position + 1) // compress_ratio, seq_len // compress_ratio) >=
    block_topk``, in ascending block id order (ids compared as unsigned, so
    negative ids come last), whatever their order in ``selected_blocks``. For
    those rows the result is ``qsa_sparse_paged_attention`` over the token ids
    of the ascending selection, bit for bit. It differs from walking the order
    given by rounding only, from two sources: the float32 accumulation order
    of the softmax denominator and of P @ V, and the 16-bit probabilities P
    (bf16, or fp16 with fp8 K/V), which are rounded relative to the running
    row maximum and so depend on the order in which the tiles arrive. All
    other rows, a batch of one row per sequence (decode), the decode kernels
    and ``block_topk`` above 512 walk ``selected_blocks`` in the order given.
    The ascending ids go through a ``[KV heads, rows, block_topk]`` int32
    scratch allocated from the torch allocator.

    If ``blocks_ascending=True``, the caller supplies the blocks in ascending
    order with padding last. The kernel walks the input order and does not
    allocate sorting scratch. The flag does not validate the input order.

    ``compress_ratio`` must be a power of two and query positions below
    2**31. K/V caches and their scales are as for
    ``qsa_sparse_paged_attention`` (bf16, or float8_e4m3fn with ``k_scale`` /
    ``v_scale``).
    """
    return torch.ops.deepklox.qsa_sparse_paged_attention_blocks(
        q,
        k_cache,
        v_cache,
        selected_blocks,
        query_positions,
        seq_lens,
        slot_mapping,
        compress_ratio,
        block_table,
        token_to_req,
        sm_scale,
        out,
        k_scale,
        v_scale,
        output_gate,
        round_before_gate,
        blocks_ascending,
    )


def qsa_mqa_paged(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    visible_blocks: torch.Tensor,
    num_columns: Optional[int] = None,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Drop-in replacement for the upstream Triton wrapper of the same name.

    Scores every compressed KV column of each row's request::

        logits[row, col] = sum_h relu(dot(K[col], Q[row, h])) / score_scale

    masked to ``-inf`` past the row's visible compressed length.  ``score_scale``
    defaults to ``sqrt(head_dim)`` and is a *divisor*, matching upstream.

    ``visible_blocks`` is an int32 ``[rows]`` tensor of populated compressed
    columns per row, computed upstream when the attention metadata is built.
    Caller contract (not validated): ``page_table`` entries are in
    ``[0, k_cache.size(0))``, ``token_to_req`` in ``[0, page_table.size(0))``.

    Returns ``logits [rows, num_columns] float32``.
    """
    return torch.ops.deepklox.qsa_mqa_paged(
        q,
        k_cache,
        page_table,
        token_to_req,
        visible_blocks,
        num_columns,
        score_scale,
    )
