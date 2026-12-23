# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Scale-surface packing for the Xe3 (CRI) MoE grouped GEMM (deepklox.moe_gemm).

The Xe3 moe_gemm adapter consumes scales already packed into the padded
device surface the greedy kernel reads and does no packing itself; callers
pack with pack_moe_scales_xe3, which needs the per-expert counts on the host
since the A surface is padded per expert.
"""

import torch

from .moe_weights import _interleave_gate_up

# Must stay in lock-step with deepklox::moe::kScaleAlign / kScaleAlignA / kScaleBaseAlignBytes /
# kTensorScaleK /
# kTensorPaddedScaleN and the per-dtype Config::group_k / group_n: the kernel
# derives its scale strides from the same values, so drift here silently
# mis-strides the surface.
XE3_SCALE_ALIGN = 64  # deepklox::moe::kScaleAlign
XE3_SCALE_ALIGN_A = 4  # deepklox::moe::kScaleAlignA
XE3_SCALE_BASE_ALIGN_BYTES = 64  # deepklox::moe::kScaleBaseAlignBytes
XE3_TENSOR_SCALE_K = 2  # deepklox::moe::kTensorScaleK
XE3_TENSOR_PADDED_N = 64  # deepklox::moe::kTensorPaddedScaleN
XE3_MX_GROUP_K = 32  # MxFp8/MxFp4 Config::group_k
XE3_MX_GROUP_N = 1  # MxFp8/MxFp4 Config::group_n
XE3_FP8_BLOCK_GROUP = 128  # Fp8BlockGreedy::group_k / group_n (kFp8BlockScaleK/N)
# Int4Int8Greedy::group_k (kInt4Int8ScaleGroupK): one K group, group_n 1, so the
# grids are [rows, 1] for A and [E, N, 1] for B.
XE3_INT4_INT8_GROUP_K = 1 << 20


def round_up(v, align):
    return ((v + align - 1) // align) * align


def scale_a_block_elems(m, scale_k_store, elem_size):
    """Elements of one expert's A-scale block (deepklox::moe::ScaleABlock::elems)."""
    align = XE3_SCALE_BASE_ALIGN_BYTES // elem_size
    return round_up(round_up(m, XE3_SCALE_ALIGN_A) * scale_k_store, align)


def scale_a_max_elems(total_m, num_experts, scale_k_store, elem_size):
    """Upper bound on the A surface of any counts summing to total_m
    (deepklox::moe::ScaleABlock::max_elems)."""
    align = XE3_SCALE_BASE_ALIGN_BYTES // elem_size
    n = (total_m + (XE3_SCALE_ALIGN_A - 1) * num_experts) * scale_k_store
    return (n + (align - 1) * num_experts) // align * align


def pack_moe_scales_xe3(
    a_scale,
    b_scale,
    m_counts,
    n,
    k,
    num_experts,
    is_tensor,
    group_k=XE3_MX_GROUP_K,
    group_n=XE3_MX_GROUP_N,
    gate_up=False,
):
    """Pack the logical scale grids into the padded Xe3 device surface.

    Byte-for-byte reproduction of deepklox::moe::pack_moe_scales. Pure
    gather/scatter with no arithmetic, run on the device on the store type:
    raw E8M0 bytes (viewed as uint8), float32 for fp8_block, float32 or
    float16 for INT4 x INT8. Block grids are [rows, ceil(K/group_k)] for A and
    [E, ceil(N/group_n), ceil(K/group_k)] for B.

    Layout (see moe_scale_layout.hpp):
      * A surface: experts concatenated, each padded to ``XE3_SCALE_ALIGN_A``
        token rows; within an expert element (row, ks) sits at
        ``row + ks * padded_Mg`` (K-major over the padded rows). Each expert's
        block is zero-padded to a multiple of ``XE3_SCALE_BASE_ALIGN_BYTES``, so
        every block starts 64-byte aligned (``scale_a_block_elems``).
      * B surface: per-expert stripe of ``padded_scale_n * scale_k_store``;
        element (col, ks) sits at ``col + ks * padded_scale_n``.

    fp8_block (float32, group_k == group_n == XE3_FP8_BLOCK_GROUP) is not
    packed: the logical grids come back contiguous, [total_m, ceil(K/128)]
    and [E, ceil(N/128), ceil(K/128)], the layout moe_gemm reads for it.

    Tensor path (fp8 per-token A / per-expert B): scale_k_store == 2 with the
    single scale duplicated across both K slots, padded_scale_n == 64 with the
    per-expert scale broadcast across the whole stripe. The packed A surface is
    returned 1D for the tensor path and 2D for the block path -- the rank is the
    tensor-vs-block dispatch tag the adapter reads (both share the fp8 dtype).

    Args:
      a_scale: Logical per-token (tensor path) or per-token, per-K-group
        (block path) A scale; reshaped to [total_m, scale_k_logical], so any
        shape with that many elements, in that order, works.
      b_scale: Logical per-expert (tensor path) or per-expert, per-N-group,
        per-K-group (block path) B scale; reshaped to [num_experts] or
        [num_experts, scale_n, scale_k_logical].
      m_counts: 1D tensor of exactly num_experts per-expert token counts
        (any count may be 0); must sum to a_scale's row count (total_m).
      n: Output width (N); must be positive.
      k: Reduction width (K), logical (pre-group); must be positive.
      num_experts: Number of experts; must be positive, and the length
        m_counts and b_scale's expert axis are checked against.
      is_tensor: True packs the tensor (per-token A / per-expert B) surface,
        False the block (group_k x group_n) surface.
      group_k: Block-path K group width (ignored when is_tensor).
      group_n: Block-path N group width (ignored when is_tensor).
      gate_up: The fused gate/up GEMM's B scale. Block path (group_n == 1
        only): b_scale's N rows are interleaved per 16-row block exactly like
        deepklox.prepack_moe_weights_xe3(gate_up=True) interleaves the
        weight's, before this packs them -- a plain (non-gate/up) b_scale is
        wrong for the gate/up kernel. Tensor path (fp8_tensor): one scale per
        expert, nothing to interleave, so gate_up changes nothing there.
        a_scale is per A row, unaffected either way.

    Returns:
      (packed_a, packed_b): the padded device surfaces the Xe3 moe_gemm
      adapter reads directly, with no further conversion.

    Raises:
      ValueError: n, k or num_experts is not positive; m_counts is not 1D
        with exactly num_experts entries; any count in m_counts is negative;
        the counts do not sum to a_scale's row count; a_scale or b_scale does
        not have the element count its path expects; a_scale and b_scale do
        not share a dtype or a device; or gate_up is set on the block path
        with group_n != 1.
    """
    if gate_up and not is_tensor and group_n != 1:
        raise ValueError(
            "pack_moe_scales_xe3: gate_up on the block path needs group_n == 1 "
            f"(one B scale row per N column), got group_n={group_n}"
        )
    if n <= 0 or k <= 0 or num_experts <= 0:
        raise ValueError(
            f"pack_moe_scales_xe3: n, k and num_experts must be positive, got "
            f"n={n}, k={k}, num_experts={num_experts}"
        )
    if m_counts.dim() != 1 or m_counts.shape[0] != num_experts:
        raise ValueError(
            f"pack_moe_scales_xe3: m_counts must be 1D with num_experts="
            f"{num_experts} entries, got shape {tuple(m_counts.shape)}"
        )
    counts = m_counts.tolist()
    negative = next((e for e, c in enumerate(counts) if c < 0), None)
    if negative is not None:
        raise ValueError(
            f"pack_moe_scales_xe3: m_counts must be non-negative, got m_counts[{negative}] < 0"
        )

    total_m = a_scale.shape[0]
    if sum(counts) != total_m:
        raise ValueError(
            f"pack_moe_scales_xe3: m_counts sum to {sum(counts)}, a_scale has "
            f"{total_m} rows"
        )
    if a_scale.dtype != b_scale.dtype:
        raise ValueError(
            f"pack_moe_scales_xe3: a_scale and b_scale must share a dtype, got "
            f"{a_scale.dtype} and {b_scale.dtype}"
        )
    if a_scale.device != b_scale.device:
        raise ValueError(
            f"pack_moe_scales_xe3: a_scale and b_scale must share a device, got "
            f"{a_scale.device} and {b_scale.device}"
        )

    if is_tensor:
        scale_k_logical = 1
        scale_k_store = XE3_TENSOR_SCALE_K
        scale_n = 1
        padded_scale_n = XE3_TENSOR_PADDED_N
    else:
        scale_k_logical = (k + group_k - 1) // group_k
        scale_k_store = scale_k_logical
        scale_n = (n + group_n - 1) // group_n
        padded_scale_n = round_up(scale_n, XE3_SCALE_ALIGN)

    a_expected = total_m * scale_k_logical
    if a_scale.numel() != a_expected:
        raise ValueError(
            f"pack_moe_scales_xe3: a_scale has {a_scale.numel()} elements, "
            f"expected total_m * scale_k_logical = {total_m} * {scale_k_logical} "
            f"= {a_expected}"
        )
    b_expected = num_experts if is_tensor else num_experts * scale_n * scale_k_logical
    if b_scale.numel() != b_expected:
        raise ValueError(
            f"pack_moe_scales_xe3: b_scale has {b_scale.numel()} elements, "
            + (
                f"the tensor path needs num_experts = {b_expected}"
                if is_tensor
                else "the block path needs num_experts * scale_n * "
                f"scale_k_logical = {num_experts} * {scale_n} * "
                f"{scale_k_logical} = {b_expected}"
            )
        )

    dev = a_scale.device
    scale_dtype = a_scale.dtype
    is_e8m0 = scale_dtype == torch.float8_e8m0fnu
    store = torch.uint8 if is_e8m0 else scale_dtype

    def _as_store(t):
        return t.contiguous().view(torch.uint8) if is_e8m0 else t.contiguous()

    a_u8 = _as_store(a_scale.reshape(total_m, scale_k_logical))
    if is_tensor:
        # One scale per expert: nothing to interleave for gate_up (unaffected by N row order).
        b_u8 = _as_store(b_scale.reshape(num_experts))
    else:
        b_logical = b_scale.reshape(num_experts, scale_n, scale_k_logical)
        if gate_up:
            b_logical = _interleave_gate_up(b_logical)
        b_u8 = _as_store(b_logical)

    if (not is_tensor and scale_dtype == torch.float32
            and group_k == XE3_FP8_BLOCK_GROUP and group_n == XE3_FP8_BLOCK_GROUP):
        # fp8_block: moe_gemm reads the logical row-major layout as is.
        return a_u8, b_u8

    # --- A surface -----------------------------------------------------------
    a_blocks = []
    in_off = 0
    for g in range(num_experts):
        mg = int(counts[g])
        padded_mg = round_up(mg, XE3_SCALE_ALIGN_A)
        flat = torch.zeros(
            scale_a_block_elems(mg, scale_k_store, a_u8.element_size()),
            dtype=store,
            device=dev,
        )
        block = flat[: scale_k_store * padded_mg].view(scale_k_store, padded_mg)
        if mg > 0:
            rows = a_u8[in_off : in_off + mg]  # [mg, scale_k_logical]
            if is_tensor:
                block[:, :mg] = rows[:, 0].unsqueeze(0).expand(scale_k_store, mg)
            else:
                block[:, :mg] = rows.transpose(0, 1)
        a_blocks.append(flat)
        in_off += mg
    packed_a = (
        torch.cat(a_blocks) if a_blocks else torch.zeros(0, dtype=store, device=dev)
    )

    # --- B surface -----------------------------------------------------------
    b_blocks = []
    for g in range(num_experts):
        block = torch.zeros(scale_k_store, padded_scale_n, dtype=store, device=dev)
        if is_tensor:
            block[:, :] = b_u8[g]
        else:
            block[:, :scale_n] = b_u8[g].transpose(0, 1)  # [scale_k_store, scale_n]
        b_blocks.append(block.reshape(-1))
    packed_b = torch.cat(b_blocks)

    if is_e8m0:
        packed_a = packed_a.view(torch.float8_e8m0fnu)
        packed_b = packed_b.view(torch.float8_e8m0fnu)
    if not is_tensor:
        packed_a = packed_a.unsqueeze(0)
    return packed_a, packed_b
