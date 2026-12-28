# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional, Tuple

import torch



def kpool_fwht_quant_fp8(q: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate each 128-wide row by Hadamard-128, then quantize to FP8.

    Args:
        q: ``[rows, 128]`` bfloat16, contiguous -- one indexer head vector per
            row.

    Returns:
        ``(q_fp8 [rows, 128] float8_e4m3fn, q_scale [rows, 1] float32)``.
    """
    return torch.ops.deepklox.kpool_fwht_quant_fp8(q)


def kpool_compress_and_write_cache(
    kv_cache: torch.Tensor,
    slot_k: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    loc: torch.Tensor,
    pool_size: int,
    write_mask: Optional[torch.Tensor] = None,
    round_scale: bool = True,
    return_compressed: bool = False,
    write_cache: bool = True,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Compress ``pool_size`` tokens into one FP8 K vector and cache it.

    Args:
        kv_cache: ``[num_blocks, block_size, 132]`` uint8, written in place.
        slot_k: ``[n_pools, pool_size, 128]`` bfloat16 raw per-token K.
        slot_score: ``[n_pools, pool_size, 128]`` bfloat16 per-token gate score.
        ape: ``[pool_size, 128]`` float32 per-slot position bias.
        loc: ``[n_pools]`` int64 flat physical slot per pool. Not validated:
            every entry must lie in ``[0, num_blocks * block_size)``.
        pool_size: tokens per pool.
        write_mask: optional ``[n_pools]`` bool; only pools whose entry is
            ``True`` are written. Mutually exclusive with ``return_compressed``.
        round_scale: use a power-of-two (ue8m0) scale.
        return_compressed: also return the quantized pools.
        write_cache: write into ``kv_cache``.

    Returns:
        ``(compressed_k, compressed_scale)`` when ``return_compressed``, else
        ``None``.
    """
    k, s = torch.ops.deepklox.kpool_compress_and_write_cache(
        kv_cache,
        slot_k,
        slot_score,
        ape,
        loc,
        pool_size,
        write_mask,
        round_scale,
        return_compressed,
        write_cache,
    )
    return (k, s) if return_compressed else None


def kpool_compress_prefill_and_write_cache(
    kv_cache: torch.Tensor,
    key: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    slot_mapping: torch.Tensor,
    pool_size: int,
    round_scale: bool = True,
) -> None:
    """Compress every completed pool of a flat prefill batch into the cache.

    Builds each pool from the flat per-token inputs in-kernel, so the caller
    needs no window gather. Token ``r`` completes the pool
    ``[r - pool_size + 1, r]`` and writes it at ``slot_mapping[r]`` iff
    ``slot_mapping[r] >= 0`` and ``r >= pool_size - 1``. Identical to gathering
    those windows and calling :func:`kpool_compress_and_write_cache` with the
    equivalent ``write_mask``.

    Args:
        kv_cache: ``[num_blocks, block_size, 132]`` uint8, written in place.
        key: ``[n, 128]`` bfloat16 raw per-token K; rows may be strided.
        gate_score: ``[n, 128]`` bfloat16 per-token gate score; rows may be
            strided.
        ape: ``[pool_size, 128]`` float32 per-slot position bias.
        slot_mapping: ``[n]`` int32 or int64 pool-granular slots, -1 for tokens
            that do not complete a pool. Not validated: non-negative entries
            must lie in ``[0, num_blocks * block_size)``. int64 slots are read
            natively without narrowing.
        pool_size: tokens per pool.
        round_scale: use a power-of-two (ue8m0) scale.
    """
    torch.ops.deepklox.kpool_compress_prefill_and_write_cache(
        kv_cache, key, gate_score, ape, slot_mapping, pool_size, round_scale
    )


def kpool_seed_tail_cache(
    tail_kv_cache: torch.Tensor,
    key: torch.Tensor,
    gate_score: torch.Tensor,
    tslot: torch.Tensor,
    kpool: int,
) -> None:
    """Seed each request's incomplete trailing pool into its paged tail.

    Args:
        tail_kv_cache: ``[num_blocks, 2, kpool, 128]`` bfloat16, in place.
            Blocks and the K/score halves may be strided; only the head
            dimension has to be contiguous.
        key: ``[n_tokens, 128]`` bfloat16; rows may be strided.
        gate_score: ``[n_tokens, 128]`` bfloat16; rows may be strided.
        tslot: ``[n_tokens]`` int32 ``block * kpool + pos % kpool``, or < 0.
            Not validated: non-negative entries must lie in
            ``[0, num_blocks * kpool)``.
        kpool: tokens per pool.
    """
    torch.ops.deepklox.kpool_seed_tail_cache(tail_kv_cache, key, gate_score, tslot, kpool)


def kpool_decode_update_and_write_cache(
    kv_cache: torch.Tensor,
    tail_kv_cache: torch.Tensor,
    tail_slot_mapping: torch.Tensor,
    key: torch.Tensor,
    slot_score: torch.Tensor,
    ape: torch.Tensor,
    slot_mapping: torch.Tensor,
    positions: torch.Tensor,
    pool_size: int,
    round_scale: bool = True,
) -> None:
    """Batched decode-step kpool tail update and pool-completion cache write.

    One launch covers the whole batch. Inputs are grouped per request as
    ``[num_requests, next_n, ...]``; each request's tokens are processed in
    position order so a pool completion sees the ring stashes of earlier tokens
    in the same call.

    Args:
        kv_cache: ``[num_blocks, block_size, 132]`` uint8, written in place.
        tail_kv_cache: ``[num_blocks, 2, pool_size, 128]`` bfloat16, in place.
            Blocks and the K/score halves may be strided (vLLM binds a view of
            a block-interleaved KV allocation); only the head dimension has to
            be contiguous.
        tail_slot_mapping: ``[num_requests, next_n]`` int32. Not validated:
            entries must address a valid ``tail_kv_cache`` block. int64 is
            converted to int32; values must be within int32 range (caller
            guarantees).
        key: ``[num_requests, next_n, 128]`` bfloat16.
        slot_score: ``[num_requests, next_n, 128]`` bfloat16.
        ape: ``[pool_size, 128]`` float32.
        slot_mapping: ``[num_requests, next_n]`` int32, pool-granular. Not
            validated: non-negative entries must lie in
            ``[0, num_blocks * block_size)``. int64 is converted to int32;
            values must be within int32 range (caller guarantees).
        positions: ``[num_requests, next_n]`` int32, token-granular; int64 is
            converted to int32, values must be within int32 range (caller
            guarantees).
        pool_size: tokens per pool.
        round_scale: use a power-of-two (ue8m0) scale.
    """
    torch.ops.deepklox.kpool_decode_update_and_write_cache(
        kv_cache,
        tail_kv_cache,
        tail_slot_mapping,
        key,
        slot_score,
        ape,
        slot_mapping,
        positions,
        pool_size,
        round_scale,
    )


def kpool_expand_pools_and_append_tail(
    pool_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    pool_size: int,
) -> torch.Tensor:
    """Expand selected pool ids to token ids and append the trailing pool.

    Args:
        pool_ids: ``[rows, n_groups]`` int32 or int64; -1 marks an unfilled
            slot.
        seq_lens: ``[rows]`` int32 token-granular sequence length (``>= 0``);
            int64 is converted to int32, values must be within int32 range
            (caller guarantees).
        pool_size: tokens per pool.

    Returns:
        ``[rows, n_groups * pool_size + pool_size - 1]`` int32, -1 where unset.
    """
    return torch.ops.deepklox.kpool_expand_pools_and_append_tail(pool_ids, seq_lens, pool_size)
