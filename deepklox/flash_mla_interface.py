# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
from typing import Optional, Tuple, Union

import torch



def flash_mla_with_kvcache(
    q: torch.Tensor,  #
    k_cache: torch.Tensor,
    block_table: Optional[torch.Tensor],
    cache_seqlens: Optional[torch.Tensor],
    head_dim_v: int,
    tile_scheduler_metadata: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    num_splits: Optional[int] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    is_fp8_kvcache: bool = False,
    indices: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    extra_k_cache: Optional[torch.Tensor] = None,
    extra_indices_in_kvcache: Optional[torch.Tensor] = None,
    topk_length: Optional[torch.Tensor] = None,
    extra_topk_length: Optional[torch.Tensor] = None,
    return_softmax_lse: bool = False,
    is_prefill: bool = False,
    lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """
    Arguments:
        q: (batch_size, seq_len_q, num_heads_q, head_dim).
        k_cache: (num_blocks, page_block_size, num_heads_k, head_dim).
                Different modes (including fp8/bf16, and sparsity) has different KV cache layouts. See comments below for details.
                The KV cache must be contiguously valid for sparse attention on sm100. Here "contiguously valid" means that every byte, from the very beginning of the KV cache, till the last byte in the KV cache, is valid memory address to visit (i.e. won't IMA). In other words, the KV cache could be a slice of a larger array, but cannot be a list of disjoint memory blocks.
        block_table: (batch_size, max_num_blocks_per_seq), torch.int32. Can be None when sparse attention is used.
        cache_seqlens: (batch_size), torch.int32. Can be None when sparse attention is used.
        head_dim_v: Head_dim of v. Must be 512
        sched_meta: FlashMLASchedMeta, return by get_mla_metadata. You may reuse the same sched_meta across different invocations, but only when the tensor shapes and the values of cache_seqlens, topk_length, and extra_topk_length remain the same.
        num_splits: Number of SplitKV partitions. If None, the XPU kernel uses
            a runtime heuristic. A positive explicit value is used unchanged.
        softmax_scale: float. The scaling of QK^T before applying softmax. Default to 1 / sqrt(head_dim_k).
        causal: bool. Whether to apply causal attention mask. Only valid for dense attention
        is_fp8_kvcache: bool.
        indices: (batch_size, seq_len_q, topk). KV indices when sparse attention is enabled.
                    Caller contract: every index must be -1 or in [0, num_blocks * page_block_size) (and extra indices likewise for extra_k_cache); values are not validated on the host.
                    Pay attention that indices_in_kvcache[i][j][k] = (the index of the page block where token t resides) * block_size + (the offset of token t among the page block),
                    where t is the k-th token of the j-th q-sequence in the i-th batch.
        attn_sink: Optional[torch.Tensor], (num_heads_q, ), torch.float32. If presented, the final output will be scaled by exp(lse) / (exp(lse) + exp(attn_sink)). Have no affect on the returned softmax_lse. +inf will cause the result to become 0.
        extra_k_cache and extra_indices_in_kvcache: If provided, will attend to these extra tokens in addition to those in k_cache and indices_in_kvcache. For a V4.1 528-byte MXFP8 k_cache, extra_k_cache may either use the same layout or the 272-byte MXFP4 layout (256 packed E2M1 bytes followed by 16 UE8M0 scales per token).
        topk_length/extra_topk_length: (batch_size,), torch.int32, values must be in [0, topk] ([0, extra_topk]). If provided, each batch uses a single active length shared across its q positions, and only the leftmost topk_length indices are processed.
        is_prefill: bool. Run a sparse prefill-shaped call with many query tokens through the fused
                sparse prefill kernel: V3.2 (656-byte cache, no extra cache), V32_NO_ROPE_RAW (512-byte
                unscaled cache, no extra cache) or V4.1 (528-byte MXFP8 cache, optionally with a 528-byte
                MXFP8 or 272-byte MXFP4 extra cache). Same indices and outputs as decode; seq_len_q may
                exceed 1. The flat caches (V3.2, V32_NO_ROPE_RAW) must be contiguous and 16-byte aligned
                (indices then address their flat rows). num_splits and tile_scheduler_metadata are
                ignored. The V32_NO_ROPE_RAW prefill path is experimental: for that layout both entry
                points compute the same arithmetic, and which kernel serves prefill is still to be
                decided by measurement; the decode kernel is the default until then.

    For DeepSeek V3, DeepSeek V3.1, and DeepSeek V3.2:
        head_dim should be 576 while head_dim_v should be 512.
        In FP8+sparse mode, each token's KV cache is 656 Bytes, structured as:
            - The shape of the tensor `k_cache` is (num_blocks, page_block_size, num_heads_k, head_dim), and num_heads_k must be 1.
            - First 512 bytes: The "quantized NoPE" part, containing 512 float8_e4m3 values.
            - Next 16 bytes: Scale factors, containing 4 float32 values. The first float32 is the scale for the first 128 float8_e4m3 values, the second for the next 128, and so on.
            - Last 128 bytes: The "RoPE" part, containing 64 bfloat16 values. This part is not quantized for accuracy.

    for DeepSeek V4, in fp8 + sparse mode, each token's KV cache is 584 Bytes, structured as:
        -   **First 448 bytes:** The "quantized NoPE" part, containing 448
            `float8_e4m3` values.
        -   **Next 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
            part is not quantized for accuracy.
        -   **Last 8 bytes:** Scale factors, containing 7 `ue8m0` values + 1B pad.
            The first `ue8m0` is the scale for the first 64 `float8_e4m3` values,
            the second for the next 64, and so on.

    for DeepSeek V4.1, in fp8 + sparse mode, each token's KV cache is 528 Bytes, structured as:
        -   **First 512 bytes:** 512 `float8_e4m3` values (NoPE and RoPE).
        -   **Last 16 bytes:** Scale factors, containing 16 `ue8m0` values, one per
            32 `float8_e4m3` values.
        Each token's scales immediately follow its own 512-byte data.
        The legacy page-separated V4.1 layout is not supported.

    A DeepSeek V4.1 MXFP4 extra cache uses 272 bytes per token:
        -   **First 256 bytes:** 512 packed E2M1 values, even value in the low nibble.
        -   **Last 16 bytes:** 16 UE8M0 scales, one per 32 values.
        Each page block stores all tokens' packed data first, then their scales.

    For the V32_NO_ROPE_RAW layout (used by GLM-5.3-Flash: kv_lora_rank=512, no RoPE), in fp8 + sparse mode,
    each token's KV cache is 512 Bytes, the first 512 bytes of a DeepSeek V3.2 row:
        -   **All 512 bytes:** The NoPE part, containing 512 unscaled `float8_e4m3` values.
        "Raw" means no stored scale bytes: the codes are the values (the writer casts the latent straight to
        fp8, clamped to the e4m3 range), and any per-tensor factor is applied outside the cache. There is no
        RoPE part. The 512-byte width identifies the layout.

    Return:
        out: (batch_size, seq_len_q, num_heads_q, head_dim_v).
        softmax_lse: (batch_size, num_heads_q, seq_len_q), torch.float32.
    """
    sched_meta = tile_scheduler_metadata
    indices_in_kvcache = indices
    # assert isinstance(sched_meta, FlashMLASchedMeta), "tile_scheduler_metadata must be of type FlashMLASchedMeta"
    if num_splits is not None:
        if isinstance(num_splits, bool) or not isinstance(num_splits, int):
            raise TypeError("num_splits must be None or a positive integer")
        if num_splits <= 0:
            raise ValueError("num_splits must be greater than 0")

    topk = indices_in_kvcache.shape[-1] if indices_in_kvcache is not None else None
    extra_topk = (
        extra_indices_in_kvcache.shape[-1]
        if extra_indices_in_kvcache is not None
        else None
    )
    if softmax_scale is None:
        softmax_scale = q.shape[-1] ** (-0.5)

    v41_prefill = is_prefill and q.shape[-1] == 512 and k_cache.shape[-1] == 528
    if is_prefill:
        if topk is None:
            raise ValueError("is_prefill requires sparse indices")
        if causal:
            raise ValueError("causal must be False when sparse attention is enabled")
        if not is_fp8_kvcache:
            raise ValueError("is_prefill requires an fp8 KV cache")
        if not (
            v41_prefill
            or (q.shape[-1] == 576 and k_cache.shape[-1] == 656)
            or (q.shape[-1] == 512 and k_cache.shape[-1] == 512)
        ):
            raise ValueError(
                "is_prefill supports V3.2 (576/656), V32_NO_ROPE_RAW (512/512, unscaled) or "
                "V4.1 MXFP8 (512/528)"
            )
        if not v41_prefill and (
            extra_k_cache is not None or extra_indices_in_kvcache is not None
        ):
            raise ValueError("is_prefill supports extra_k_cache only with a V4.1 cache")
        if (extra_k_cache is None) != (extra_indices_in_kvcache is None):
            raise ValueError(
                "extra_k_cache and extra_indices_in_kvcache must be provided together"
            )
        b, s_q, h_q, d_qk = q.shape
        num_tokens = b * s_q

        # Per-batch lengths apply to every query token of that batch; the op
        # takes one entry per s_q consecutive rows.
        def per_token_length(length):
            if length is None:
                return None
            if len(length.shape) != 1 or length.shape[0] != b:
                raise ValueError(
                    "topk_length/extra_topk_length must be of shape (batch_size,)"
                )
            return length

        topk_length = per_token_length(topk_length)
        extra_topk_length = per_token_length(extra_topk_length)
        flat_extra_indices = None
        if extra_indices_in_kvcache is not None:
            flat_extra_indices = extra_indices_in_kvcache.contiguous().reshape(
                num_tokens, 1, extra_topk
            )
        flat_out = None
        if out is not None and out.is_contiguous():
            flat_out = out.view(num_tokens, h_q, head_dim_v)
        flat_lse = None
        if lse is not None:
            if lse.dtype != torch.float32:
                raise ValueError("lse must be float32")
            if lse.shape not in ((b, s_q, h_q), (num_tokens, h_q)):
                raise ValueError(
                    f"lse must have shape ({b}, {s_q}, {h_q}) or ({num_tokens}, {h_q}), got {tuple(lse.shape)}"
                )
            if lse.device != q.device:
                raise ValueError("lse must be on the same device as q")
            if not lse.is_contiguous():
                raise ValueError("lse must be contiguous")
            flat_lse = lse.view(num_tokens, h_q)
        prefill_out, _, prefill_lse = torch.ops.deepklox.sparse_prefill_fwd(
            q.reshape(num_tokens, h_q, d_qk),
            k_cache,
            indices_in_kvcache.reshape(num_tokens, 1, topk),
            softmax_scale,
            head_dim_v,
            attn_sink,
            topk_length,
            flat_out,
            return_softmax_lse or (lse is not None),
            extra_k_cache,
            flat_extra_indices,
            extra_topk_length,
            flat_lse,
        )
        prefill_out = prefill_out.view(b, s_q, h_q, head_dim_v)
        if out is not None:
            if flat_out is None:
                out.copy_(prefill_out)
            prefill_out = out
        if lse is not None:
            if flat_lse is None:
                lse.copy_(prefill_lse.view(lse.shape))
            ret_lse = lse
        elif return_softmax_lse:
            ret_lse = prefill_lse.view(b, s_q, h_q)
        else:
            ret_lse = None
        return (prefill_out, ret_lse)

    if topk is not None:
        # Sparse attention
        if causal:
            raise ValueError("causal must be False when sparse attention is enabled")
        if not is_fp8_kvcache:
            raise ValueError(
                "is_fp8_kvcache must be True when sparse attention is enabled"
            )
        if q.shape[1] != 1:
            raise ValueError("seq_len_q must be 1 unless is_prefill=True")
        if not (
            (q.shape[-1] == 512 and k_cache.shape[-1] in (584, 528, 512))
            or (q.shape[-1] == 576 and k_cache.shape[-1] == 656)
        ):
            raise ValueError(
                "Only DeepSeek V4 (q head_dim=512, kv head_bytes=584), V4.1 (q head_dim=512, kv head_bytes=528), "
                "V32_NO_ROPE_RAW (q head_dim=512, kv head_bytes=512, unscaled) and V3.2 (q head_dim=576, "
                "kv head_bytes=656) layouts are supported"
            )
        scheduler_metadata = (
            None if sched_meta is None else sched_meta.tile_scheduler_metadata
        )
        scheduler_num_splits = None if sched_meta is None else sched_meta.num_splits

        if topk_length is not None:
            if len(topk_length.shape) != 1 or topk_length.shape[0] != q.shape[0]:
                raise ValueError("topk_length must be of shape (batch_size,)")

        if extra_topk is not None:
            if extra_k_cache is None:
                raise ValueError(
                    "extra_k_cache must be provided when extra_topk is provided"
                )
            if extra_topk_length is not None and (
                len(extra_topk_length.shape) != 1
                or extra_topk_length.shape[0] != q.shape[0]
            ):
                raise ValueError("extra_topk_length must be of shape (batch_size,)")

        if lse is not None:
            if lse.dtype != torch.float32:
                raise ValueError("lse must be float32")
            if lse.shape != (q.shape[0], q.shape[1], q.shape[2]):
                raise ValueError(
                    f"lse must have shape ({q.shape[0]}, {q.shape[1]}, {q.shape[2]}), got {tuple(lse.shape)}"
                )
            if lse.device != q.device:
                raise ValueError("lse must be on the same device as q")

        out, lse_out = torch.ops.deepklox.sparse_decode_fwd(
            q,
            k_cache,
            indices_in_kvcache,
            topk_length,
            attn_sink,
            out,
            scheduler_metadata,
            scheduler_num_splits,
            num_splits,
            extra_k_cache,
            extra_indices_in_kvcache,
            extra_topk_length,
            head_dim_v,
            softmax_scale,
            return_softmax_lse or (lse is not None),
            lse,
        )
        return (out, lse_out)
    else:
        raise NotImplementedError(
            "Dense MLA for flash_mla_with_kvcache is not implemented, use flash_attn_with_kvcache instead."
        )


def flash_mla_sparse_fwd(
    q: torch.Tensor,  # [s_q, h_q, d_qk]
    kv: torch.Tensor,  # [s_kv, h_kv, d_qk]
    indices: torch.Tensor,  # [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
    sm_scale: float,
    d_v: int = 512,
    attn_sink: Optional[torch.Tensor] = None,  # [h_q]
    topk_length: Optional[torch.Tensor] = None,  # [s_q]
    out: Optional[torch.Tensor] = None,  # [s_q, h_q, d_v]
    return_softmax_lse: bool = False,
    lse: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Sparse attention prefill kernel

    Args:
        q: [s_q, h_q, d_qk], bfloat16
        kv: [s_kv, h_kv, d_qk], bfloat16
        indices: [s_q, h_kv, topk], int32. Invalid indices should be set to -1 or numbers >= s_kv
            Caller contract: valid values are in [0, s_kv); other values are not validated on the host.
        sm_scale: float
        d_v: The dimension of value vectors. Can only be 512
        attn_sink: optional, [h_q], float32.
            If attn_sink is provided, when computing output, output will be additionally multiplied by exp(lse) / (exp(lse) + exp(attn_sink)).
            +-inf in attn_sink will be handled normally (i.e., -inf has no effect, +inf will make corresponding output all zeros).
            This argument has no effect on lse and max_logits.
        topk_length: optional, [s_q], int32. If provided, the i-th q token will only attend to k tokens specified by indices[i, :, :topk_length[i]], ignoring later k/v tokens (even if provided in indices).
            In extremely rare cases (topk_length provided, there is a valid topk index between topk_length[i] ~ s_kv, and that topk index points to a k token containing NaN), operator output will contain NaN, so please avoid this situation.
            A tensor of s_q / n entries gives one length per n consecutive q tokens.
        out: optional output tensor, [s_q, h_q, d_v], bfloat16, contiguous.
        return_softmax_lse: Whether to return max_logits and lse in addition to output.
        lse: optional output tensor for softmax_lse, [s_q, h_q], float32, contiguous.

    Returns:
        output, or (output, max_logits, lse) if return_softmax_lse=True or lse is not None.
        Please refer to tests/ref.py for the precise definitions of these parameters.
        - output: [s_q, h_q, d_v], bfloat16
        - max_logits:  [s_q, h_q], float
        - lse: [s_q, h_q], float, log-sum-exp of attention scores
    """
    # The shared kernel entry also serves flash_mla_with_kvcache(is_prefill=True).
    if kv.dtype != torch.bfloat16:
        raise ValueError(
            "flash_mla_sparse_fwd requires a bfloat16 kv; run a packed fp8 "
            "(V32 fp8_ds_mla or V32_NO_ROPE_RAW) cache through "
            "flash_mla_with_kvcache(..., is_prefill=True)"
        )
    if lse is not None:
        if lse.dtype != torch.float32:
            raise ValueError("lse must be float32")
        if lse.shape != (q.shape[0], q.shape[1]):
            raise ValueError(
                f"lse must have shape ({q.shape[0]}, {q.shape[1]}), got {tuple(lse.shape)}"
            )
        if lse.device != q.device:
            raise ValueError("lse must be on the same device as q")
        if not lse.is_contiguous():
            raise ValueError("lse must be contiguous")
    results = torch.ops.deepklox.sparse_prefill_fwd(
        q, kv, indices, sm_scale, d_v, attn_sink, topk_length, out,
        return_softmax_lse or (lse is not None),
        None, None, None, lse
    )
    if return_softmax_lse or lse is not None:
        return (results[0], results[1], results[2])
    return results[0]


def flash_mla_window_prefill(
    q: torch.Tensor,  # [s_q, h_q, 576]
    kv_cache: torch.Tensor,  # [num_blocks, block_size, (1,) 656]
    block_table: torch.Tensor,  # [>= num_reqs, max_blocks], int32
    cu_seqlens_q: torch.Tensor,  # [num_reqs + 1], int32
    seq_lens: torch.Tensor,  # [num_reqs], int32
    window: int,
    sm_scale: float,
    attn_sink: Optional[torch.Tensor] = None,  # [h_q]
    out: Optional[torch.Tensor] = None,  # [s_q, h_q, 512]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Causal sliding-window (dense) MLA prefill over a paged DeepSeek V3.2
    fp8_ds_mla cache.

    The i-th query row of request r is at position
    p = seq_lens[r] - (cu_seqlens_q[r + 1] - cu_seqlens_q[r]) + i and attends
    the keys at positions (p - window, p] of request r, read through
    block_table. Those keys must already be in the cache. Rows outside
    cu_seqlens_q are not written.

    Args:
        q: [s_q, h_q, 576], bfloat16, contiguous; h_q must be 8, 16, 32 or a
            multiple of 64.
        kv_cache: [num_blocks, block_size, (1,) 656], uint8 or float8_e4m3fn,
            with contiguous 656-byte rows; block_size must be a power of 2 and
            at least 32. Pages may be strided (e.g. BLHNC layer packing):
            stride(0) >= block_size * 656 and data_ptr / stride(0) 16-byte
            aligned.
        block_table: [>= num_reqs, max_blocks], int32.
        cu_seqlens_q: [num_reqs + 1], int32 query row offsets.
        seq_lens: [num_reqs], int32 total tokens per request, queries included.
        window: number of keys each query attends, itself included.
        sm_scale: softmax scale.
        attn_sink: optional [h_q] float32, as in flash_mla_sparse_fwd.
        out: optional [s_q, h_q, 512] bfloat16 output.

    Returns:
        (output [s_q, h_q, 512] bfloat16, lse [s_q, h_q] float32)
    """
    out, lse = torch.ops.deepklox.mla_window_prefill_fwd(
        q,
        kv_cache,
        block_table,
        cu_seqlens_q,
        seq_lens,
        window,
        sm_scale,
        attn_sink,
        out,
    )
    return out, lse
