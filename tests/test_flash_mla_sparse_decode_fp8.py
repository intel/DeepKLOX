# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import math
import os
import zlib
from itertools import product

import pytest
import torch
from .utils import get_scope_params, get_test_scope


FULL_SCOPE_PARAMS = {
    "default": {
        # 192: non-power-of-two pages (hybrid models) take the divmod gather
        "block_size": [128, 192, 256],
        "has_attn_sink": [False, True],
        "has_extra": [False, True],
        # V32_NO_ROPE_RAW runs a smaller matrix, see
        # test_flash_mla_sparse_decode_fp8_kvcache_raw512.
        "kv_format": ["v4", "v32", "v41"],
        "extra_topk": [1024, 2048],
        "topk": [6, 512],
        "h_q": [6, 22, 64, 96],
        "s_q": [1, 32, 128],
    }
}

CI_SCOPE_PARAMS = {
    "default": {
        "block_size": [128, 192],
        "has_attn_sink": [True],
        "has_extra": [False, True],
        "kv_format": ["v4", "v32", "v41"],
        "extra_topk": [28],
        "topk": [22, 48],
        "h_q": [8, 64],
        "s_q": [1, 16],
    }
}
ACTIVE_SCOPE_PARAMS = get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS)

NOPE_DIM = 448
ROPE_DIM = 64
D_QK = NOPE_DIM + ROPE_DIM
D_V = 512
DATA_BYTES_PER_TOKEN = NOPE_DIM + ROPE_DIM * 2
SCALE_BYTES_PER_TOKEN = 8
HEAD_BYTES = DATA_BYTES_PER_TOKEN + SCALE_BYTES_PER_TOKEN

# DeepSeek V3/V3.1/V3.2 fp8 sparse layout: per-token contiguous 656B payload
# [512B NoPE fp8][16B scale = 4 float32][128B RoPE = 64 bf16]. Each float32
# scales 128 NoPE values. Logical query head dim is 576.
V32_NOPE_DIM = 512
V32_ROPE_DIM = 64
V32_D_QK = V32_NOPE_DIM + V32_ROPE_DIM
V32_NUM_SCALES = 4
V32_SCALE_BYTES_PER_TOKEN = V32_NUM_SCALES * 4  # 4 float32
V32_HEAD_BYTES = V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN + V32_ROPE_DIM * 2  # 656

def _pack_sparse_fp8_kv_deepseek_v4(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical bf16 KV into DeepSeek V4 sparse fp8 cache layout.

    Physical block layout is:
      [block_size * 576B token data][block_size * 8B token scales]

    The returned 4D tensor mirrors vLLM's logical wrapper view over the packed
    bytes: [num_blocks, block_size, 1, 584] with dim-1 stride 584.
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == D_QK

    packed_storage = torch.empty(
        (num_blocks, block_size * HEAD_BYTES), device=kv.device, dtype=torch.uint8
    )
    dequant = torch.empty_like(kv, dtype=torch.float32)

    nope = kv[:, :, 0, :NOPE_DIM].float()
    rope = kv[:, :, 0, NOPE_DIM:].contiguous()
    # Power-of-two ue8m0 scale per 64 NoPE values; byte 7 is padding.
    nope_tiles = nope.view(num_blocks, block_size, 7, NOPE_DIM // 7)
    scale_inv = nope_tiles.abs().amax(dim=-1) / 448.0
    scale_inv = torch.pow(2, torch.clamp_min(scale_inv, 1e-4).log2().ceil())
    scale_bytes = torch.zeros(
        (num_blocks, block_size, SCALE_BYTES_PER_TOKEN),
        device=kv.device,
        dtype=torch.uint8,
    )
    scale_bytes[..., :7] = scale_inv.to(torch.float8_e8m0fnu).view(torch.uint8)

    nope_fp8 = (nope_tiles / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn)
    dequant[:, :, 0, :NOPE_DIM] = (nope_fp8.float() * scale_inv.unsqueeze(-1)).view(
        num_blocks, block_size, NOPE_DIM
    )
    nope_fp8 = nope_fp8.view(num_blocks, block_size, NOPE_DIM)
    dequant[:, :, 0, NOPE_DIM:] = rope.float()

    data_region = packed_storage[:, : block_size * DATA_BYTES_PER_TOKEN].view(
        num_blocks, block_size, DATA_BYTES_PER_TOKEN
    )
    scale_region = packed_storage[:, block_size * DATA_BYTES_PER_TOKEN :].view(
        num_blocks, block_size, SCALE_BYTES_PER_TOKEN
    )

    data_region[..., :NOPE_DIM] = nope_fp8.contiguous().view(torch.uint8)
    data_region[..., NOPE_DIM:] = rope.view(torch.uint8).view(
        num_blocks, block_size, ROPE_DIM * 2
    )
    scale_region.copy_(scale_bytes)

    packed = (
        packed_storage.view(num_blocks, block_size, HEAD_BYTES)
        .unsqueeze(-2)
        .view(torch.float8_e4m3fn)
    )
    return packed, dequant


def _pack_sparse_fp8_kv_deepseek_v32(
    kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical bf16 KV into DeepSeek V3.2 sparse fp8 cache layout.

    Each token is a contiguous 656B payload:
      [512B NoPE fp8][16B scale = 4 float32][128B RoPE = 64 bf16]

    Returns the same logical wrapper view used by the vLLM integration,
    [num_blocks, block_size, 1, 656], plus the FP32 dequantized reference
    [num_blocks, block_size, 1, 576].
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == V32_D_QK

    packed_storage = torch.empty(
        (num_blocks, block_size * V32_HEAD_BYTES),
        device=kv.device,
        dtype=torch.uint8,
    )
    dequant = torch.empty_like(kv, dtype=torch.float32)

    nope = kv[:, :, 0, :V32_NOPE_DIM].float()
    rope = kv[:, :, 0, V32_NOPE_DIM:].contiguous()
    # One float32 scale per 128 NoPE values.
    nope_tiles = nope.view(num_blocks, block_size, V32_NUM_SCALES, -1)
    scales = (nope_tiles.abs().amax(dim=-1) / 448.0).clamp_min(1e-6)

    nope_fp8 = (nope_tiles / scales.unsqueeze(-1)).to(torch.float8_e4m3fn)
    dequant[:, :, 0, :V32_NOPE_DIM] = (nope_fp8.float() * scales.unsqueeze(-1)).view(
        num_blocks, block_size, V32_NOPE_DIM
    )
    nope_fp8 = nope_fp8.view(num_blocks, block_size, V32_NOPE_DIM)
    dequant[:, :, 0, V32_NOPE_DIM:] = rope.float()

    token_region = packed_storage.view(num_blocks, block_size, V32_HEAD_BYTES)
    # [0:512] NoPE fp8.
    token_region[..., :V32_NOPE_DIM] = nope_fp8.contiguous().view(torch.uint8)
    # [512:528] scales (4 float32).
    token_region[
        ..., V32_NOPE_DIM : V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN
    ] = scales.view(torch.uint8).view(
        num_blocks, block_size, V32_SCALE_BYTES_PER_TOKEN
    )
    # [528:656] RoPE (64 bf16).
    token_region[..., V32_NOPE_DIM + V32_SCALE_BYTES_PER_TOKEN :] = rope.view(
        torch.uint8
    ).view(num_blocks, block_size, V32_ROPE_DIM * 2)

    packed = (
        packed_storage.view(num_blocks, block_size, V32_HEAD_BYTES)
        .unsqueeze(-2)
        .view(torch.float8_e4m3fn)
    )
    return packed, dequant


# DeepSeek V4.1: 512 fp8 values + 16 ue8m0 scales (one per 32 values) per token
V41_D_QK = 512
V41_SCALE_GROUP = 32
V41_NUM_SCALES = V41_D_QK // V41_SCALE_GROUP  # 16
V41_HEAD_BYTES = V41_D_QK + V41_NUM_SCALES  # 528
V41_MXFP4_SCALE_GROUP = 32
V41_MXFP4_NUM_SCALES = V41_D_QK // V41_MXFP4_SCALE_GROUP  # 16
V41_MXFP4_DATA_BYTES = V41_D_QK // 2  # two E2M1 values per byte
V41_MXFP4_HEAD_BYTES = V41_MXFP4_DATA_BYTES + V41_MXFP4_NUM_SCALES  # 272


def _pack_sparse_fp8_kv_deepseek_v41(
    kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical bf16 KV into DeepSeek V4.1 sparse fp8 cache layout.

    Mirrors upstream FlashMLA tests/quant.py (V41_FP8Sparse). Physical block
    layout has one contiguous [512B fp8 data][16B ue8m0 scales] record per token.
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == V41_D_QK

    block_bytes = block_size * V41_HEAD_BYTES
    padded_block_bytes = (block_bytes + 511) // 512 * 512
    packed_storage = torch.empty(
        (num_blocks, padded_block_bytes), device=kv.device, dtype=torch.uint8
    )[:, :block_bytes]

    tiles = (
        kv[:, :, 0, :]
        .float()
        .view(num_blocks, block_size, V41_NUM_SCALES, V41_SCALE_GROUP)
    )
    scale_inv = tiles.abs().amax(dim=-1) / 448.0
    scale_inv = torch.pow(2, torch.clamp_min(scale_inv, 1e-4).log2().ceil())
    q_fp8 = (tiles / scale_inv.unsqueeze(-1)).to(torch.float8_e4m3fn)
    dequant = (
        (q_fp8.to(torch.bfloat16) * scale_inv.to(torch.bfloat16).unsqueeze(-1))
        .float()
        .view(num_blocks, block_size, 1, d_qk)
    )

    records = packed_storage.view(num_blocks, block_size, V41_HEAD_BYTES)
    data_region = records[..., :V41_D_QK]
    scale_region = records[..., V41_D_QK:]
    data_region.copy_(q_fp8.view(num_blocks, block_size, V41_D_QK).view(torch.uint8))
    scale_region.copy_(scale_inv.to(torch.float8_e8m0fnu).view(torch.uint8))

    packed = packed_storage.view(num_blocks, block_size, 1, V41_HEAD_BYTES).view(
        torch.float8_e4m3fn
    )
    return packed, dequant


def _pack_sparse_mxfp4_kv_deepseek_v41(
    kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical V4.1 KV into the standard 272-byte MXFP4 layout.

    Physical block layout is:
      [block_size * 256B packed E2M1][block_size * 16B UE8M0 scales].
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == V41_D_QK

    tiles = kv[:, :, 0, :].float().view(
        num_blocks, block_size, V41_MXFP4_NUM_SCALES,
        V41_MXFP4_SCALE_GROUP,
    )
    scale = torch.pow(
        2.0,
        torch.clamp_min(tiles.abs().amax(dim=-1) / 6.0, 1e-4).log2().ceil(),
    )
    normalized = tiles / scale.unsqueeze(-1)
    positive_codebook = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=kv.device,
    )
    magnitude_code = (
        normalized.abs().unsqueeze(-1) - positive_codebook
    ).abs().argmin(dim=-1).to(torch.uint8)
    code = magnitude_code | ((normalized < 0).to(torch.uint8) << 3)
    flat_code = code.view(num_blocks, block_size, d_qk)
    packed_code = flat_code[..., 0::2] | (flat_code[..., 1::2] << 4)

    decoded = positive_codebook[magnitude_code.long()]
    decoded = torch.where(normalized < 0, -decoded, decoded)
    dequant = (decoded * scale.unsqueeze(-1)).to(torch.bfloat16).view_as(kv)

    storage = torch.empty(
        (num_blocks, block_size * V41_MXFP4_HEAD_BYTES),
        device=kv.device,
        dtype=torch.uint8,
    )
    data_region = storage[:, : block_size * V41_MXFP4_DATA_BYTES].view(
        num_blocks, block_size, V41_MXFP4_DATA_BYTES
    )
    scale_region = storage[:, block_size * V41_MXFP4_DATA_BYTES :].view(
        num_blocks, block_size, V41_MXFP4_NUM_SCALES
    )
    data_region.copy_(packed_code)
    scale_region.copy_(scale.to(torch.float8_e8m0fnu).view(torch.uint8))
    packed = storage.view(
        num_blocks, block_size, 1, V41_MXFP4_HEAD_BYTES
    )
    return packed, dequant.float()


# V32_NO_ROPE_RAW: 512 B/token, the first 512 bytes of a V3.2 row: 512
# unscaled fp8 e4m3 NoPE values, no scale bytes and no RoPE. "Raw" means no
# stored scales: the writer casts the 512-wide latent straight to e4m3, so the
# codes are the values and the kernel's multiplier is the constant 1. Used by
# GLM-5.3-Flash.
RAW_D_QK = 512
RAW_HEAD_BYTES = RAW_D_QK  # 512: no scale bytes
FP8_E4M3_MAX = torch.finfo(torch.float8_e4m3fn).max  # 448


def _pack_sparse_fp8_kv_v32_no_rope_raw(
    kv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack logical bf16 KV into the V32_NO_ROPE_RAW sparse fp8 cache layout.

    Each token is a contiguous 512B payload of 512 unscaled float8_e4m3
    values; there are no scale bytes and no RoPE.

    Returns the [num_blocks, block_size, 1, 512] wrapper view plus the
    reference tensor the kernel reconstructs, [num_blocks, block_size, 1, 512]:
    the fp8 codes widened to bf16, which is exact.
    """
    num_blocks, block_size, num_heads, d_qk = kv.shape
    assert num_heads == 1
    assert d_qk == RAW_D_QK

    # Bare cast; e4m3 has no inf, so clamp to its range as the writer must.
    nope_fp8 = (
        kv[:, :, 0, :]
        .float()
        .clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
        .to(torch.float8_e4m3fn)
    )
    dequant = (
        nope_fp8.to(torch.bfloat16).float().view(num_blocks, block_size, 1, RAW_D_QK)
    )
    packed = nope_fp8.contiguous().view(num_blocks, block_size, 1, RAW_HEAD_BYTES)
    return packed, dequant


KV_FORMAT_D_QK = {
    "v4": D_QK,
    "v32": V32_D_QK,
    "v41": V41_D_QK,
    "v32_no_rope_raw": RAW_D_QK,
}
KV_FORMAT_HEAD_BYTES = {
    "v4": HEAD_BYTES,
    "v32": V32_HEAD_BYTES,
    "v41": V41_HEAD_BYTES,
    "v32_no_rope_raw": RAW_HEAD_BYTES,
}


def _make_logical_kv(shape, kv_format: str, device) -> torch.Tensor:
    kv = torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.5
    if kv_format == "v41":
        # Vary the magnitude per scale tile so the scales differ
        tile_factor = torch.pow(
            2.0, (torch.arange(V41_NUM_SCALES, device=device) % 3 - 1).float()
        ).repeat_interleave(V41_SCALE_GROUP)
        kv = (kv.float() * tile_factor).to(torch.bfloat16)
    # V32_NO_ROPE_RAW has no scales: randn * 0.5 lies well inside the e4m3 range.
    return kv


def _pack_sparse_fp8_kv(
    kv: torch.Tensor, kv_format: str | None = None, *, v32_fp32_scales: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dispatch to the V4, V4.1, V32_NO_ROPE_RAW or V3.2 packer."""
    if kv_format is None:
        kv_format = "v32" if kv.shape[-1] == V32_D_QK else "v4"
    if kv_format == "v32":
        packed, dequant = _pack_sparse_fp8_kv_deepseek_v32(kv)
        # Generic decode rounds scaled KV before QK/PV; HSplit scales in FP32.
        if not v32_fp32_scales:
            dequant = dequant.bfloat16().float()
        return packed, dequant
    if kv_format == "v41":
        return _pack_sparse_fp8_kv_deepseek_v41(kv)
    if kv_format == "v32_no_rope_raw":
        return _pack_sparse_fp8_kv_v32_no_rope_raw(kv)
    return _pack_sparse_fp8_kv_deepseek_v4(kv)


def _is_xe3p() -> bool:
    if not hasattr(torch, "xpu") or not torch.xpu.is_available():
        return False
    from deepklox import _C

    return bool(_C.is_xe3p())


def _call_or_skip_unsupported(kv_format: str, fn):
    try:
        return fn()
    except RuntimeError as e:
        v1_only = {"v41": "V4.1", "v32_no_rope_raw": "V32_NO_ROPE_RAW"}
        if (
            kv_format in v1_only
            and v1_only[kv_format] in str(e)
            and "only supported" in str(e)
        ):
            pytest.skip(f"{v1_only[kv_format]} sparse decode needs the XE3P v1 build")
        raise


@pytest.mark.parametrize("apply_q_norm", [False, True])
@pytest.mark.parametrize("kv_mxfp8", [False, True])
@pytest.mark.parametrize("block_size", ACTIVE_SCOPE_PARAMS["block_size"])
@pytest.mark.parametrize("use_graph", [False, True])
def test_fused_deepseek_kv_insert_preserves_packed_layout(
    apply_q_norm, kv_mxfp8, block_size, use_graph
):
    """Match packed bytes exactly without overwriting unused slots or page padding."""
    if not _is_xe3p():
        pytest.skip("requires an Xe3P device")

    from deepklox import fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert as insert

    device = "xpu"
    slots = torch.tensor(
        [0, block_size - 1, block_size + 1, 2 * block_size + 5, -1],
        device=device,
        dtype=torch.int64,
    )
    coordinates = torch.arange(3 * block_size * D_QK, device=device).view(
        3, block_size, 1, D_QK
    )
    logical_kv = (
        (coordinates % 15 - 7).float()
        * torch.pow(2.0, ((coordinates // 32) % 4 - 2).float())
    ).to(torch.bfloat16)
    kv = logical_kv.view(-1, D_QK).index_select(0, slots.clamp_min(0))
    q = torch.ones((slots.numel(), 2, D_QK), device=device, dtype=torch.bfloat16)
    positions = torch.arange(slots.numel(), device=device, dtype=torch.int64)
    cos_sin = torch.zeros((slots.numel(), ROPE_DIM), device=device)
    cos_sin[:, : ROPE_DIM // 2] = 1

    packed, _ = _pack_sparse_fp8_kv(logical_kv, "v41" if kv_mxfp8 else "v4")
    block_bytes = packed.size(1) * packed.size(3)
    storage = torch.full((3, block_bytes + 128), 0xA5, device=device, dtype=torch.uint8)
    cache = storage[:, 16 : 16 + block_bytes]
    expected = storage.clone()
    written = torch.zeros((3, block_size), device=device, dtype=torch.bool)
    written.view(-1)[slots[:-1]] = True
    if kv_mxfp8:
        byte_mask = written.unsqueeze(-1).expand(-1, -1, V41_HEAD_BYTES).reshape(3, -1)
    else:
        byte_mask = torch.cat(
            [
                written.unsqueeze(-1).expand(-1, -1, width).reshape(3, -1)
                for width in (DATA_BYTES_PER_TOKEN, SCALE_BYTES_PER_TOKEN)
            ],
            dim=-1,
        )
    expected[:, 16 : 16 + block_bytes][byte_mask] = packed.view(torch.uint8).view(
        3, -1
    )[byte_mask]

    def run():
        return insert(
            q,
            kv,
            cache,
            slots,
            positions,
            cos_sin,
            4,
            1e-6,
            block_size,
            apply_q_norm,
            kv_mxfp8,
            True,
            False,
        )

    q_out = run()
    if use_graph:
        storage.fill_(0xA5)
        torch.xpu.synchronize()
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph):
            q_out = run()
        graph.replay()
    torch.testing.assert_close(storage, expected, rtol=0, atol=0)
    torch.testing.assert_close(q_out[:, :2], q, rtol=0, atol=0)


def _reference_sparse_decode(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float,
    topk_length: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    extra_kv: torch.Tensor | None = None,
    extra_indices: torch.Tensor | None = None,
    extra_topk_length: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s_q, h_q, d_qk = q.shape
    assert d_qk in (D_QK, V32_D_QK)

    q_f = q.float()
    kv_flat = kv.view(-1, 1, d_qk).squeeze(1).float()
    all_logits = []
    all_values = []
    all_valid = []

    def normalize_topk_length(active_topk_length: torch.Tensor) -> torch.Tensor:
        if active_topk_length.dim() == 1:
            assert active_topk_length.shape == (b,)
            return active_topk_length.view(b, 1, 1)
        assert active_topk_length.shape == (b, s_q)
        return active_topk_length.unsqueeze(-1)

    def append_range(
        active_kv: torch.Tensor,
        active_indices: torch.Tensor,
        active_topk_length: torch.Tensor | None,
    ):
        active_flat = active_kv.view(-1, 1, d_qk).squeeze(1).float()
        active_indices = active_indices.clone()
        topk = active_indices.shape[-1]
        if active_topk_length is not None:
            normalized_topk_length = normalize_topk_length(active_topk_length)
            mask = (
                torch.arange(topk, device=q.device).view(1, 1, topk)
                >= normalized_topk_length
            )
            active_indices[mask.expand_as(active_indices)] = -1

        valid = (active_indices >= 0) & (active_indices < active_flat.shape[0])
        gather_indices = active_indices.masked_fill(~valid, 0)
        gathered = active_flat.index_select(0, gather_indices.reshape(-1)).view(
            b, s_q, topk, d_qk
        )
        logits = torch.einsum("bshd,bskd->bshk", q_f, gathered) * sm_scale
        logits = logits.masked_fill(~valid.unsqueeze(2), float("-inf"))
        all_logits.append(logits)
        all_values.append(gathered[..., :D_V])
        all_valid.append(valid)

    append_range(kv_flat.view_as(kv), indices, topk_length)
    if extra_kv is not None:
        assert extra_indices is not None
        append_range(extra_kv, extra_indices, extra_topk_length)

    logits = torch.cat(all_logits, dim=-1)
    values = torch.cat(all_values, dim=2)
    lse = torch.logsumexp(logits, dim=-1)
    lse_for_out = lse
    if attn_sink is not None:
        lse_for_out = torch.logsumexp(
            torch.stack([lse, attn_sink.view(1, 1, h_q).expand_as(lse)], dim=0), dim=0
        )
    lse_for_out = lse_for_out.masked_fill(lse_for_out == float("-inf"), float("inf"))
    probs = torch.exp(logits - lse_for_out.unsqueeze(-1))
    out = torch.einsum("bshk,bskd->bshd", probs, values)
    lse = lse.masked_fill(lse == float("-inf"), float("inf"))
    return out.to(torch.bfloat16), lse


KVCACHE_PARAMS = (
    "s_q",
    "h_q",
    "topk",
    "extra_topk",
    "block_size",
    "kv_format",
    "has_extra",
    "has_attn_sink",
)
KVCACHE_CASES = list(product(*(ACTIVE_SCOPE_PARAMS[name] for name in KVCACHE_PARAMS)))
if get_test_scope() == "ci":
    # Short V32 rows expose premature BF16 rounding of the FP32 scales.
    KVCACHE_CASES.append((128, 64, 6, 1024, 128, "v32", False, False))


@pytest.mark.parametrize(KVCACHE_PARAMS, KVCACHE_CASES)
def test_flash_mla_sparse_decode_fp8_kvcache(
    s_q, h_q, topk, extra_topk, block_size, kv_format, has_attn_sink, has_extra
):
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(1234)

    # Exercise decode batch layout: batch size b with single query token per request.
    b = s_q
    s_q = 1
    num_blocks = 128
    storage_num_blocks = num_blocks * 2
    extra_num_blocks, extra_block_size = 256, block_size
    extra_storage_num_blocks = extra_num_blocks * 2
    d_qk = KV_FORMAT_D_QK[kv_format]
    head_bytes = KV_FORMAT_HEAD_BYTES[kv_format]
    sm_scale = d_qk**-0.5

    q = torch.randn((b, s_q, h_q, d_qk), device=device, dtype=torch.bfloat16) * 0.5

    logical_kv = _make_logical_kv(
        (storage_num_blocks, block_size, 1, d_qk), kv_format, device
    )
    # This matrix uses automatic splits. Explicit num_splits forces generic decode.
    v32_fp32_scales = (
        kv_format == "v32"
        and _v4_dispatch_enabled(is_prefill=False, require_splitk=False)
        and (block_size & (block_size - 1)) == 0
        and (h_q in (16, 32) or h_q % 64 == 0)
    )
    packed_storage, dequant_storage = _pack_sparse_fp8_kv(
        logical_kv, kv_format, v32_fp32_scales=v32_fp32_scales
    )
    packed_kv = packed_storage[::2]
    dequant_kv = dequant_storage[::2].contiguous()
    assert packed_kv.size(0) == num_blocks
    assert packed_kv.stride(0) > block_size * head_bytes
    assert packed_kv.stride(1) == head_bytes

    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk), device=device, dtype=torch.int32
    )
    indices[0, 0, -1] = num_blocks * block_size + 11
    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)

    attn_sink = None
    if has_attn_sink:
        attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25

    packed_extra_kv = None
    dequant_extra_kv = None
    extra_indices = None
    extra_topk_length = None
    if has_extra:
        logical_extra_kv = _make_logical_kv(
            (extra_storage_num_blocks, extra_block_size, 1, d_qk), kv_format, device
        )
        packed_extra_storage, dequant_extra_storage = _pack_sparse_fp8_kv(
            logical_extra_kv, kv_format, v32_fp32_scales=v32_fp32_scales
        )
        packed_extra_kv = packed_extra_storage[::2]
        dequant_extra_kv = dequant_extra_storage[::2].contiguous()
        extra_head_bytes = head_bytes
        assert packed_extra_kv.size(0) == extra_num_blocks
        assert packed_extra_kv.stride(0) > extra_block_size * extra_head_bytes
        assert packed_extra_kv.stride(1) == extra_head_bytes
        extra_indices = torch.randint(
            0,
            extra_num_blocks * extra_block_size,
            (b, s_q, extra_topk),
            device=device,
            dtype=torch.int32,
        )
        extra_topk_length = torch.randint(
            1, extra_topk + 1, (b,), device=device, dtype=torch.int32
        )

    # Use the kernel's runtime split heuristic.
    num_splits = None

    out, lse = _call_or_skip_unsupported(kv_format, lambda: flash_mla_with_kvcache(
        q,
        packed_kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=D_V,
        tile_scheduler_metadata=None,
        num_splits=num_splits,
        softmax_scale=sm_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra_kv,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
    ))

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(),
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra_kv,
        extra_indices,
        extra_topk_length,
    )

    assert out.shape == (b, s_q, h_q, D_V)
    assert lse is not None
    assert lse.shape == (b, s_q, h_q)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("num_splits", [1, 2, 64])
@pytest.mark.parametrize("kv_format", ACTIVE_SCOPE_PARAMS["kv_format"])
def test_flash_mla_sparse_decode_fp8_explicit_num_splits(num_splits, kv_format):
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4321)

    b, s_q, h_q = 4, 1, 8
    # Give Reduce64 exactly 64 B_TOPK=32 blocks so correctness covers its full
    # paired-load loop, not merely the specialization with mostly idle splits.
    topk, extra_topk = (1024, 1024) if num_splits == 64 else (22, 28)
    num_blocks, block_size = 128, 64
    extra_num_blocks, extra_block_size = 256, 64
    d_qk = KV_FORMAT_D_QK[kv_format]
    sm_scale = d_qk**-0.5

    q = torch.randn((b, s_q, h_q, d_qk), device=device, dtype=torch.bfloat16) * 0.5
    logical_kv = _make_logical_kv((num_blocks, block_size, 1, d_qk), kv_format, device)
    packed_kv, dequant_kv = _pack_sparse_fp8_kv(logical_kv, kv_format)

    logical_extra_kv = _make_logical_kv(
        (extra_num_blocks, extra_block_size, 1, d_qk), kv_format, device
    )
    packed_extra_kv, dequant_extra_kv = _pack_sparse_fp8_kv(
        logical_extra_kv, kv_format
    )

    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk), device=device, dtype=torch.int32
    )
    extra_indices = torch.randint(
        0,
        extra_num_blocks * extra_block_size,
        (b, s_q, extra_topk),
        device=device,
        dtype=torch.int32,
    )
    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)
    extra_topk_length = torch.randint(
        1, extra_topk + 1, (b,), device=device, dtype=torch.int32
    )

    out, lse = _call_or_skip_unsupported(kv_format, lambda: flash_mla_with_kvcache(
        q,
        packed_kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=D_V,
        tile_scheduler_metadata=None,
        num_splits=num_splits,
        softmax_scale=sm_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=None,
        extra_k_cache=packed_extra_kv,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
    ))

    out_without_lse, lse_none = flash_mla_with_kvcache(
        q,
        packed_kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=D_V,
        tile_scheduler_metadata=None,
        num_splits=num_splits,
        softmax_scale=sm_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=None,
        extra_k_cache=packed_extra_kv,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=False,
    )

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(),
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        None,
        dequant_extra_kv,
        extra_indices,
        extra_topk_length,
    )

    assert out.shape == (b, s_q, h_q, D_V)
    assert lse is not None
    assert lse.shape == (b, s_q, h_q)
    assert lse_none is None
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out_without_lse, out, atol=0, rtol=0)

    # Test passing pre-allocated out and lse buffers
    out_buf = torch.empty((b, s_q, h_q, D_V), dtype=torch.bfloat16, device="xpu")
    lse_buf = torch.empty((b, s_q, h_q), dtype=torch.float32, device="xpu")
    out_with_buf, lse_with_buf = flash_mla_with_kvcache(
        q,
        packed_kv,
        block_table=None,
        cache_seqlens=None,
        head_dim_v=D_V,
        tile_scheduler_metadata=None,
        out=out_buf,
        num_splits=num_splits,
        softmax_scale=sm_scale,
        causal=False,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=None,
        extra_k_cache=packed_extra_kv,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        lse=lse_buf,
    )
    assert out_with_buf is out_buf
    assert lse_with_buf is lse_buf
    torch.testing.assert_close(out_with_buf, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_with_buf, ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize("has_attn_sink", [False, True])
@pytest.mark.parametrize("num_splits", [1, 2])
@pytest.mark.parametrize("kv_format", ACTIVE_SCOPE_PARAMS["kv_format"])
def test_flash_mla_sparse_decode_fp8_short_topk_length(
    kv_format, num_splits, has_attn_sink
):
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(2468)

    b, s_q, h_q = 5, 1, 64
    topk, extra_topk = 512, 128
    num_blocks, block_size = 128, 64
    d_qk = KV_FORMAT_D_QK[kv_format]
    sm_scale = d_qk**-0.5

    q = torch.randn((b, s_q, h_q, d_qk), device=device, dtype=torch.bfloat16) * 0.5
    logical_kv = _make_logical_kv((num_blocks, block_size, 1, d_qk), kv_format, device)
    packed_kv, dequant_kv = _pack_sparse_fp8_kv(logical_kv, kv_format)
    logical_extra_kv = _make_logical_kv(
        (num_blocks, block_size, 1, d_qk), kv_format, device
    )
    packed_extra_kv, dequant_extra_kv = _pack_sparse_fp8_kv(logical_extra_kv, kv_format)

    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk), device=device, dtype=torch.int32
    )
    extra_indices = torch.randint(
        0,
        num_blocks * block_size,
        (b, s_q, extra_topk),
        device=device,
        dtype=torch.int32,
    )
    # Rows far shorter than topk, a row with no valid entry at all, and a row
    # whose valid entries are all in the extra range.
    topk_length = torch.tensor([0, 1, 33, topk, 0], device=device, dtype=torch.int32)
    extra_topk_length = torch.tensor(
        [0, 0, 5, extra_topk, 70], device=device, dtype=torch.int32
    )
    attn_sink = None
    if has_attn_sink:
        attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25

    out, lse = _call_or_skip_unsupported(
        kv_format,
        lambda: flash_mla_with_kvcache(
            q,
            packed_kv,
            block_table=None,
            cache_seqlens=None,
            head_dim_v=D_V,
            tile_scheduler_metadata=None,
            num_splits=num_splits,
            softmax_scale=sm_scale,
            causal=False,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=packed_extra_kv,
            extra_indices_in_kvcache=extra_indices,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            return_softmax_lse=True,
        ),
    )

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(),
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra_kv,
        extra_indices,
        extra_topk_length,
    )

    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


# Only the layouts with a fp8 prefill kernel: V3.2 and V32_NO_ROPE_RAW.
@pytest.mark.parametrize("kv_format", ["v32", "v32_no_rope_raw"])
@pytest.mark.parametrize("has_attn_sink", [False, True])
@pytest.mark.parametrize("b,s_q", [(64, 1), (4, 16)])
@pytest.mark.parametrize("h_q", [8, 64])
def test_flash_mla_sparse_decode_fp8_is_prefill(h_q, b, s_q, has_attn_sink, kv_format):
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(2468)

    topk, num_blocks, block_size = 256, 64, 64
    d_qk = KV_FORMAT_D_QK[kv_format]
    sm_scale = d_qk**-0.5
    q = torch.randn((b, s_q, h_q, d_qk), device=device, dtype=torch.bfloat16) * 0.5
    logical_kv = _make_logical_kv(
        (num_blocks, block_size, 1, d_qk), kv_format, device
    )
    packed_kv, _ = _pack_sparse_fp8_kv(logical_kv, kv_format)
    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk), device=device, dtype=torch.int32
    )
    indices[0, 0, -1] = -1
    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink else None
    )

    def run(is_prefill, q_in, idx, out=None):
        return flash_mla_with_kvcache(
            q_in, packed_kv, block_table=None, cache_seqlens=None,
            head_dim_v=D_V, out=out, softmax_scale=sm_scale,
            is_fp8_kvcache=True, indices=idx, attn_sink=attn_sink,
            topk_length=topk_length if q_in.shape[0] == b else
            topk_length.repeat_interleave(s_q),
            return_softmax_lse=True, is_prefill=is_prefill,
        )

    out, lse = _call_or_skip_unsupported(kv_format, lambda: run(True, q, indices))
    assert out.shape == (b, s_q, h_q, D_V)
    assert lse.shape == (b, s_q, h_q)

    # Decode takes one query token per request.
    dec_out, dec_lse = _call_or_skip_unsupported(
        kv_format,
        lambda: run(
            False,
            q.reshape(b * s_q, 1, h_q, d_qk),
            indices.reshape(b * s_q, 1, topk),
        ),
    )
    torch.testing.assert_close(lse, dec_lse.view_as(lse), atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, dec_out.view_as(out), atol=1e-2, rtol=1e-2)

    out_buf = torch.empty_like(out)
    out2, _ = run(True, q, indices, out=out_buf)
    assert out2.data_ptr() == out_buf.data_ptr()
    torch.testing.assert_close(out2, out, atol=0, rtol=0)


# (s_q, h_q, block_size, extra_block_size, num_splits, has_attn_sink,
#  topk_len). s_q > 1 runs is_prefill=True. h_q covers the B_H=8/16/32 fused
# specializations plus multi-head-block grids, extra block 48 the
# non-power-of-two page addressing. topk_len selects which ranges pass a
# per-batch length ("both", "none", or only "extra"). Prefill shapes cover both
# the SplitKV (small grids) and direct (s_q=128) prefill kernels, the latter
# also with 64-head blocks on power-of-two and other page sizes.
V41_CASES = [
    (1, 8, 64, 64, None, True, "both"),
    (1, 16, 64, 256, None, False, "both"),
    (1, 32, 64, 48, 1, True, "none"),
    (1, 64, 128, 64, 4, True, "extra"),
    (16, 8, 64, 64, None, True, "both"),
    (16, 16, 64, 256, 1, False, "none"),
    (16, 32, 64, 48, 4, True, "extra"),
    (16, 64, 64, 64, None, True, "both"),
    (128, 16, 64, 64, None, True, "both"),
    (128, 64, 48, 48, None, True, "both"),
    (128, 64, 64, 48, None, False, "extra"),
]


@pytest.mark.parametrize("extra_fmt", ["none", "fp8", "mxfp4"])
@pytest.mark.parametrize(
    "s_q,h_q,block_size,extra_block_size,num_splits,has_attn_sink,topk_len",
    V41_CASES,
)
def test_flash_mla_v41_kvcache_formats(
    s_q, h_q, block_size, extra_block_size, num_splits, has_attn_sink,
    topk_len, extra_fmt,
):
    """V4.1 MXFP8 main cache alone, or with an MXFP8/MXFP4 extra cache
    sharing one softmax state, for decode and prefill."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(9876)
    is_prefill = s_q > 1
    b = 2 if is_prefill else 4
    num_blocks, extra_num_blocks = 16, 24
    # Not multiples of the 32-token fused tile: exercises partial tiles.
    topk, extra_topk = 100, 150
    sm_scale = V41_D_QK**-0.5

    q = torch.randn(
        (b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16
    ) * 0.5
    logical_kv = _make_logical_kv(
        (num_blocks, block_size, 1, V41_D_QK), "v41", device
    )
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(logical_kv)
    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk),
        device=device, dtype=torch.int32,
    )
    indices[0, 0, -1] = -1
    indices[-1, -1, 0] = num_blocks * block_size
    topk_length = None
    if topk_len == "both":
        topk_length = torch.randint(
            1, topk + 1, (b,), device=device, dtype=torch.int32
        )

    packed_extra = dequant_extra = extra_indices = extra_topk_length = None
    if extra_fmt != "none":
        logical_extra = _make_logical_kv(
            (extra_num_blocks, extra_block_size, 1, V41_D_QK), "v41", device
        )
        if extra_fmt == "fp8":
            packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
                logical_extra
            )
        else:
            packed_extra, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(
                logical_extra
            )
            assert packed_extra.stride(1) == V41_MXFP4_HEAD_BYTES
        extra_indices = torch.randint(
            0, extra_num_blocks * extra_block_size, (b, s_q, extra_topk),
            device=device, dtype=torch.int32,
        )
        extra_indices[0, 0, -1] = extra_num_blocks * extra_block_size
        extra_indices[-1, -1, 1] = -1
        if topk_len in ("both", "extra"):
            extra_topk_length = torch.randint(
                1, extra_topk + 1, (b,), device=device, dtype=torch.int32
            )
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink else None
    )

    def run(q_in, idx, extra_idx, tl, etl, prefill):
        return flash_mla_with_kvcache(
            q_in, packed_kv, None, None, D_V,
            num_splits=num_splits,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=idx,
            attn_sink=attn_sink,
            extra_k_cache=packed_extra,
            extra_indices_in_kvcache=extra_idx,
            topk_length=tl,
            extra_topk_length=etl,
            return_softmax_lse=True,
            is_prefill=prefill,
        )

    out, lse = run(
        q, indices, extra_indices, topk_length, extra_topk_length, is_prefill
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q, dequant_kv, indices, sm_scale, topk_length, attn_sink,
        dequant_extra, extra_indices, extra_topk_length,
    )
    assert out.shape == (b, s_q, h_q, D_V)
    assert lse.shape == (b, s_q, h_q)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)

    if is_prefill:
        # Prefill must agree with decode over the same query tokens flattened
        # into the batch dimension.
        def flat(t):
            return None if t is None else t.repeat_interleave(s_q)

        flat_extra_indices = None
        if extra_indices is not None:
            flat_extra_indices = extra_indices.reshape(b * s_q, 1, extra_topk)
        dec_out, dec_lse = run(
            q.reshape(b * s_q, 1, h_q, V41_D_QK),
            indices.reshape(b * s_q, 1, topk),
            flat_extra_indices,
            flat(topk_length), flat(extra_topk_length), False,
        )
        torch.testing.assert_close(
            lse, dec_lse.view_as(lse), atol=1e-3, rtol=1e-3
        )
        torch.testing.assert_close(
            out, dec_out.view_as(out), atol=1e-2, rtol=1e-2
        )


@pytest.mark.parametrize("has_attn_sink", [False, True])
@pytest.mark.parametrize(
    "is_prefill,b,s_q,h_q,topk",
    [
        (True, 1, 8, 64, 256),
        (True, 1, 2, 64, 256),
        (True, 1, 4, 64, 2048),
        (False, 1, 1, 64, 2048),
        (False, 16, 1, 16, 512),
    ],
)
def test_flash_mla_v41_split_merge_large_logits(
    is_prefill, b, s_q, h_q, topk, has_attn_sink
):
    """Key splits are merged by their lse. With every logit at -2.9e31 the
    float32 lse absorbs the log of the split's key count, and the merge still
    has to weight the splits by 1 / (number of splits): the output is the
    common value -2^50, or 0 next to a sink at logit 0."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse attention needs an Xe3P device")
    device = "xpu"
    sm_scale = V41_D_QK**-0.5
    q = torch.full(
        (b, s_q, h_q, V41_D_QK), 2.0**50, device=device, dtype=torch.bfloat16
    )
    kv = torch.full((8, 64, 1, V41_D_QK), -(2.0**50), device=device).to(torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    indices = torch.full((b, s_q, topk), -1, device=device, dtype=torch.int32)
    indices[..., ::3] = 7
    attn_sink = (
        torch.zeros((h_q,), device=device, dtype=torch.float32)
        if has_attn_sink
        else None
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    expected_out = torch.full_like(
        out, 0.0 if has_attn_sink else -(2.0**50), dtype=torch.float32
    )
    expected_lse = torch.full_like(lse, -(2.0**100) * V41_D_QK * sm_scale)
    torch.testing.assert_close(lse, expected_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out.float(), expected_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "is_prefill,b,s_q,h_q,sink_gap",
    [
        (True, 1, 8, 16, 86.0),
        (False, 1, 1, 64, 86.0),
        (False, 1, 1, 64, math.inf),
        (False, 16, 1, 64, math.inf),
    ],
)
def test_flash_mla_v41_split_merge_dominant_sink(is_prefill, b, s_q, h_q, sink_gap):
    """Split merge next to a sink that is sink_gap above the lse of all 2048
    keys (logits 0, values 2^120 in d 0). exp(86 + ln(splits)) overflows
    float32, the output 2^120 / (1 + e^86) = 0.059 does not. A sink at +inf
    gives 0 even where a partial result overflows (16 sequences)."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse attention needs an Xe3P device")
    device = "xpu"
    topk = 2048
    q = torch.zeros((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    kv = torch.zeros((8, 64, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
    kv[..., 0] = 2.0**120
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    indices = torch.full((b, s_q, topk), 7, device=device, dtype=torch.int32)
    attn_sink = torch.full(
        (h_q,), math.log(topk) + sink_gap, device=device, dtype=torch.float32
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=V41_D_QK**-0.5,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    expected_out = torch.zeros_like(out, dtype=torch.float32)
    if sink_gap != math.inf:
        expected_out[..., 0] = 2.0**120 / (1 + math.exp(sink_gap))
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(topk)), atol=1e-3, rtol=1e-3
    )
    # the expected output is 0.059: a tenth of the file's absolute tolerance
    torch.testing.assert_close(out.float(), expected_out, atol=2e-3, rtol=2e-2)


@pytest.mark.parametrize("sm_scale", [0.0, -(V41_D_QK**-0.5)])
@pytest.mark.parametrize("is_prefill", [False, True])
def test_flash_mla_v41_rejects_nonpositive_scale(is_prefill, sm_scale):
    """The sparse kernels mask invalid keys before scaling, so a scale <= 0
    would give them weight: the op rejects it."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse attention needs an Xe3P device")
    device = "xpu"
    s_q = 2 if is_prefill else 1
    q = torch.randn((1, s_q, 64, V41_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((2, 64, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(0, 128, (1, s_q, 32), device=device, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="sm_scale must be finite and positive"):
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            is_prefill=is_prefill,
        )


@pytest.mark.parametrize("has_attn_sink", [False, True])
@pytest.mark.parametrize("with_lengths", [False, True])
@pytest.mark.parametrize(
    "b,s_q,topk,extra_topk",
    [
        (1, 1, 32, 32),
        (2, 5, 128, 512),
        (8, 5, 128, 512),
        (16, 5, 128, 512),
        (25, 5, 128, 512),
        (2, 128, 128, 512),
        (3, 4, 64, 0),
        (1, 7, 272, 0),
        (1, 20, 640, 0),
        (1, 40, 640, 0),
        (1, 125, 600, 100),
        (1, 1024, 20, 0),
    ],
)
def test_flash_mla_v41_prefill_v4_shapes(
    b, s_q, topk, extra_topk, with_lengths, has_attn_sink
):
    """V4.1 prefill through the single-launch V4-role kernel (the default for
    64 heads, d 512, 64-row pages): partial tiles, invalid indices, per-row key
    counts, extra cache, sink, fewer tokens than work-groups and more, and the
    token counts whose last token per core is split between two teams."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(4321)
    h_q, block_size, num_blocks = 64, 64, 32
    sm_scale = V41_D_QK**-0.5
    s_kv = num_blocks * block_size
    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    # Token 0 of both caches holds fp8 NaN codes and NaN scales and no index
    # selects it: invalid indices must contribute nothing, whatever row they
    # resolve to.
    for packed in (packed_kv, packed_extra):
        row0 = packed[0, 0].view(torch.uint8)
        row0.fill_(0x7F)
        row0[..., V41_D_QK:] = 0xFF
    indices = torch.randint(1, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        1, s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
    )
    indices[..., 3::7] = -1
    indices[..., 5::11] = s_kv + 3
    extra_indices[..., 2::7] = -1
    extra_indices[..., 6::11] = s_kv + 9
    topk_length = extra_topk_length = None
    if with_lengths:
        topk_length = torch.randint(0, topk + 1, (b,), device=device, dtype=torch.int32)
        extra_topk_length = torch.randint(
            0, extra_topk + 1, (b,), device=device, dtype=torch.int32
        )
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink
        else None
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra if extra_topk else None,
        extra_indices_in_kvcache=extra_indices if extra_topk else None,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length if extra_topk else None,
        return_softmax_lse=True,
        is_prefill=s_q > 1,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra if extra_topk else None,
        extra_indices if extra_topk else None,
        extra_topk_length if extra_topk else None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("s_q", [2, 5, 12, 40])
def test_flash_mla_v41_prefill_v4_short_key_lengths(s_q):
    """The V4-role kernel runs only the key tiles a row's lengths reach. Rows
    with no key, one key, keys in one cache only, one key past a tile and the
    full lists, next to each other; 2 and 12 tokens a row split a token between
    two teams, with a different length on each token of a core."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(977)
    b, h_q, topk, extra_topk, block_size, num_blocks = 8, 64, 128, 512, 64, 32
    sm_scale = V41_D_QK**-0.5
    s_kv = num_blocks * block_size
    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        0, s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
    )
    lengths = [0, 1, 0, 33, 32, 128, 64, 1]
    extra_lengths = [0, 0, 1, 0, 32, 512, 257, 1]
    topk_length = torch.tensor(lengths, device=device, dtype=torch.int32)
    extra_topk_length = torch.tensor(extra_lengths, device=device, dtype=torch.int32)
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
        is_prefill=True,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra,
        extra_indices,
        extra_topk_length,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


def test_flash_mla_v41_prefill_v4_query_storage_offset():
    """A query that starts 8 bytes into its storage is not on a 64-byte
    boundary. The single-launch V4-role kernel loads Q with 2D block messages
    and leaves such a call to the fused kernels."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(4321)
    s_q, h_q, block_size, num_blocks, topk = 64, 64, 64, 8, 128
    sm_scale = V41_D_QK**-0.5
    storage = (
        torch.randn((s_q * h_q * V41_D_QK + 4,), device=device, dtype=torch.bfloat16)
        * 0.5
    )
    q = storage[4:].view(1, s_q, h_q, V41_D_QK)
    assert q.data_ptr() % 64 == 8
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, num_blocks * block_size, (1, s_q, topk), device=device, dtype=torch.int32
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=True,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q, dequant_kv, indices, sm_scale, None, None, None, None, None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "case,s_q",
    [
        ("low_logits", 64),

        ("ref_jump", 8),
        ("ref_jump", 64),
        ("ref_jump_extra", 8),
        ("ref_jump_extra", 64),
        ("below_ref_jump", 64),
        ("small_weight", 64),
    ],
)
def test_flash_mla_v41_prefill_v4_extreme_values(case, s_q):
    """Value ranges the lazy softmax rescale of the single-launch V4-role
    prefill kernel has to survive: every logit below -1e30; 32 keys with
    values 2^122 followed, in the main or the extra cache, by keys whose logits
    are 339 higher, which must scale the first ones to zero (two teams with 8
    tokens, one with 64); values 2^120 with a second tile whose logits are
    5.3 higher, too little to move the reference, which must not overflow; and
    values 2^125 on keys whose weight is 2^-121 of the maximum, which the
    reference's headroom must not round away."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    h_q, block_size, num_blocks, topk = 64, 64, 4, 256
    sm_scale = V41_D_QK**-0.5
    q = torch.full((1, s_q, h_q, V41_D_QK), 4.0, device=device, dtype=torch.bfloat16)
    kv = torch.zeros(
        (num_blocks, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16
    )
    indices = torch.full((1, s_q, topk), -1, device=device, dtype=torch.int32)
    extra_indices = None
    expected_out = torch.zeros((1, s_q, h_q, D_V), device=device)
    if case == "low_logits":
        q.fill_(2.0**50)
        kv.fill_(-(2.0**50))
        indices[..., ::3] = 7
        expected_out.fill_(-(2.0**50))
        # the float32 logit absorbs the log of the key count
        expected_lse = -(2.0**100) * V41_D_QK * sm_scale
    elif case == "below_ref_jump":
        q[..., :32] = 0
        rows = kv.view(-1, V41_D_QK)
        rows[1:65, 0] = 2.0**120
        rows[33:65, 32:] = 0.0625
        indices[..., :64] = torch.arange(1, 65, device=device, dtype=torch.int32)
        logit = 480 * 4.0 * 0.0625 * sm_scale  # 5.3; the first 32 keys: 0
        expected_out[..., 0] = 2.0**120
        expected_out[..., 32:] = 0.0625 / (1 + math.exp(-logit))
        expected_lse = logit + math.log(32) + math.log1p(math.exp(-logit))
    elif case == "small_weight":
        sm_scale = 84 / (480 * 4.0)
        q[..., :32] = 0
        rows = kv.view(-1, V41_D_QK)
        rows[1:33, 32:] = 1.0  # logit 84
        rows[33:65, 0] = 2.0**125  # logit 0
        indices[..., :64] = torch.arange(1, 65, device=device, dtype=torch.int32)
        weight = math.exp(-84.0)
        expected_out[..., 0] = 2.0**125 * weight / (1 + weight)  # 14.06
        expected_out[..., 32:] = 1 / (1 + weight)
        expected_lse = 84 + math.log(32) + math.log1p(weight)
    else:
        q[..., :32] = 0
        rows = kv.view(-1, V41_D_QK)
        rows[1:33, 0] = 2.0**122  # logit 0
        rows[129:161, 32:] = 4.0  # logit 480 * 16 * sm_scale = 339.4
        indices[..., :128] = torch.arange(1, 129, device=device, dtype=torch.int32)
        late = torch.arange(129, 161, device=device, dtype=torch.int32)
        if case == "ref_jump":
            indices[..., 128:160] = late
        else:
            extra_indices = late.expand(1, s_q, 32).contiguous()
        expected_out[..., 32:] = 4.0
        expected_lse = 480 * 16 * sm_scale + math.log(32)
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        extra_k_cache=packed_kv if extra_indices is not None else None,
        extra_indices_in_kvcache=extra_indices,
        return_softmax_lse=True,
        is_prefill=True,
    )
    torch.testing.assert_close(
        lse, torch.full_like(lse, expected_lse), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(out.float(), expected_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("s_q", [64, 33])
@pytest.mark.parametrize(
    "keys,v_log2,sink",
    [(3072, 125, None), (8192, 120, 95.0), (8192, 0, 95.0)],
)
def test_flash_mla_v41_prefill_v4_long_list_extreme_values(keys, v_log2, sink, s_q):
    """Long key lists at equal logits in the single-launch V4-role prefill
    kernel (one team with 64 tokens, two with 33 on 32 cores): the sum of P V
    must stay inside float32 for values close to its limit, and an attention
    sink whose weight does not fit float32 must still normalise the output.
    Every logit is 0 and all values are equal, so the output is
    v * keys / (keys + exp(sink))."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    h_q, block_size = 64, 64
    kv = torch.zeros(
        (keys // block_size, block_size, 1, V41_D_QK),
        device=device,
        dtype=torch.bfloat16,
    )
    kv[..., 0] = 2.0**v_log2
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    q = torch.zeros((1, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    indices = (
        torch.arange(keys, device=device, dtype=torch.int32)
        .expand(1, s_q, keys)
        .contiguous()
    )
    attn_sink = None
    share = 1.0
    if sink is not None:
        attn_sink = torch.full((h_q,), sink, device=device, dtype=torch.float32)
        share = keys / (keys + math.exp(sink))
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=V41_D_QK**-0.5,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        return_softmax_lse=True,
        is_prefill=True,
    )
    expected_out = torch.zeros((1, s_q, h_q, D_V), device=device)
    expected_out[..., 0] = 2.0**v_log2 * share
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(keys)), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(out.float(), expected_out, atol=0, rtol=2e-2)


@pytest.mark.parametrize("scale_log2", [90, 100, 120])
def test_flash_mla_v41_prefill_v4_large_softmax_scale(scale_log2):
    """A softmax scale near the float32 limit on zero logits: 64 tokens with
    32 equal keys return the value and lse = ln(32) in the V4-role prefill
    kernel, whose logit scale must stay the caller's."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    s_q, h_q, keys = 64, 64, 32
    kv = torch.zeros((1, 64, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
    kv[..., 0] = 1.0
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    q = torch.zeros((1, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    indices = (
        torch.arange(keys, device=device, dtype=torch.int32)
        .expand(1, s_q, keys)
        .contiguous()
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=2.0**scale_log2,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=True,
    )
    expected_out = torch.zeros((1, s_q, h_q, D_V), device=device)
    expected_out[..., 0] = 1.0
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(keys)), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(out.float(), expected_out, atol=0, rtol=2e-2)


@pytest.mark.parametrize("s_q", [64, 33])
def test_flash_mla_v41_prefill_v4_small_keys_large_queries(s_q):
    """Keys at 2^-120 against queries at 2^120 in the V4-role prefill kernel:
    16 keys with logit +1 and value 1, 16 with logit -1 and value 0. The keys
    must reach the logits at their stored size: the weight of the first 16 is
    1 / (1 + e^-2)."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse prefill needs an Xe3P device")
    device = "xpu"
    h_q, keys, small_log2 = 64, 32, -120
    kv = torch.zeros((1, 64, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    # The helper does not pack values this small. Rows by hand: e4m3 codes
    # (0x38 = 1, 0xB8 = -1), then one e8m0 scale per 32 elements.
    rows = packed_kv[0, :keys].view(torch.uint8)
    rows[..., :V41_D_QK] = 0
    rows[..., V41_D_QK:] = 0x7F
    rows[:16, ..., 0] = 0x38
    rows[16:, ..., 0] = 0xB8
    rows[:16, ..., 32] = 0x38
    rows[..., V41_D_QK] = 0x7F + small_log2
    small = 2.0**small_log2
    q = torch.zeros((1, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    q[..., 0] = 2.0**-small_log2
    indices = (
        torch.arange(keys, device=device, dtype=torch.int32)
        .expand(1, s_q, keys)
        .contiguous()
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=1.0,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=True,
    )
    weight = 1 / (1 + math.exp(-2.0))
    expected_out = torch.zeros((1, s_q, h_q, D_V), device=device)
    expected_out[..., 0] = small * (2 * weight - 1)
    expected_out[..., 32] = weight
    expected_lse = 1 + math.log(16) + math.log1p(math.exp(-2.0))
    torch.testing.assert_close(
        lse, torch.full_like(lse, expected_lse), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(out.float(), expected_out, atol=0, rtol=2e-2)


@pytest.mark.parametrize("ratio", [1, 2])
@pytest.mark.parametrize("h_q", [16, 32, 64, 128])
def test_flash_mla_v41_prefill_tpa_shape(h_q, ratio):
    """DSv4.1 prefill as token-parallel (64 heads) and head-parallel (16 heads)
    attention run it: SWA window 128 on the MXFP8 cache plus CSA top-k 512 on
    the MXFP4 compressed extra cache (compress ratio 1 or 2), causal indices
    for the last s_q tokens of the sequence."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(2026)
    b, s_q, block_size = 1, 256, 64
    window, extra_topk = 128, 512
    s_kv = 2048
    s_extra = s_kv // ratio
    sm_scale = V41_D_QK**-0.5

    q = torch.randn(
        (b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16
    ) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((s_kv // block_size, block_size, 1, V41_D_QK), "v41", device)
    )
    logical_extra = _make_logical_kv(
        (s_extra // block_size, block_size, 1, V41_D_QK), "v41", device
    )
    packed_extra, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(logical_extra)

    # Query positions start inside the first window, so early rows hold -1.
    pos = torch.arange(s_q, device=device) + (window // 2)
    win = pos.unsqueeze(1) - torch.arange(window - 1, -1, -1, device=device)
    indices = torch.where(win >= 0, win, -1).to(torch.int32).view(b, s_q, window)
    # Compressed top-k: unique random slots among the (pos + 1) // ratio
    # visible entries, -1 beyond them. Out-of-range ids sit inside the active
    # prefix, and both lengths cut off valid entries.
    visible = (pos + 1) // ratio
    extra_indices = torch.full(
        (s_q, extra_topk), -1, device=device, dtype=torch.int32
    )
    for i in range(s_q):
        n = min(int(visible[i]), extra_topk)
        extra_indices[i, :n] = torch.randperm(int(visible[i]), device=device)[:n]
    extra_indices = extra_indices.view(b, s_q, extra_topk)
    extra_indices[:, 1::7, 2:4] = s_extra
    topk_length = torch.full((b,), window - 5, device=device, dtype=torch.int32)
    extra_topk_length = torch.full((b,), 100, device=device, dtype=torch.int32)
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25

    out, lse = flash_mla_with_kvcache(
        q, packed_kv, None, None, D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
        is_prefill=True,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q, dequant_kv, indices, sm_scale, topk_length, attn_sink,
        dequant_extra, extra_indices, extra_topk_length,
    )
    assert out.shape == (b, s_q, h_q, D_V)
    assert lse.shape == (b, s_q, h_q)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("extra_fmt", ["fp8", "mxfp4"])
@pytest.mark.parametrize("b,h_q", [(20, 16), (32, 32)])
def test_flash_mla_v41_decode_v4_mxfp4_small_heads(b, h_q, extra_fmt):
    """V4.1 decode on the V4 role-pipelined Split-K path for h_q=16 (T=20) and
    h_q=32 (T=32) with MXFP8 or MXFP4 extra KV cache."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(2027)
    s_q, block_size = 1, 64
    num_blocks, extra_num_blocks = 32, 32
    topk, extra_topk = 128, 512
    sm_scale = V41_D_QK**-0.5

    q = torch.randn(
        (b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16
    ) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    logical_extra = _make_logical_kv(
        (extra_num_blocks, block_size, 1, V41_D_QK), "v41", device
    )
    if extra_fmt == "mxfp4":
        packed_extra, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(
            logical_extra
        )
    else:
        packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
            logical_extra
        )

    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk),
        device=device, dtype=torch.int32,
    )
    extra_indices = torch.randint(
        0, extra_num_blocks * block_size, (b, s_q, extra_topk),
        device=device, dtype=torch.int32,
    )
    indices[0, 0, -1] = -1
    extra_indices[-1, 0, 0] = extra_num_blocks * block_size
    topk_length = torch.linspace(
        1, topk, b, device=device
    ).to(torch.int32)
    extra_topk_length = torch.linspace(
        0, extra_topk, b, device=device
    ).to(torch.int32)
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25

    out, lse = flash_mla_with_kvcache(
        q, packed_kv, None, None, D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
        is_prefill=False,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q, dequant_kv, indices, sm_scale, topk_length, attn_sink,
        dequant_extra, extra_indices, extra_topk_length,
    )
    assert out.shape == (b, s_q, h_q, D_V)
    assert lse.shape == (b, s_q, h_q)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


# Above INT32_MAX and 16-byte aligned.
WIDE_STRIDE = 1 << 32


def _wide_outer_stride(t: torch.Tensor) -> torch.Tensor:
    """Same single-row view of t with an unused dim-0 stride of WIDE_STRIDE."""
    assert t.size(0) == 1
    return t.as_strided(t.shape, (WIDE_STRIDE, *t.stride()[1:]))


@pytest.mark.parametrize("extra_fmt", ["none", "fp8", "mxfp4"])
def test_flash_mla_v41_prefill_wide_strides(extra_fmt):
    """Single-page V4.1 caches and a single-token extra_indices may carry an
    unused outer stride above INT32_MAX; prefill must accept them and match
    the compact views exactly."""
    from deepklox import _C

    device = "xpu"
    torch.manual_seed(1357)
    h_q, block_size, topk, extra_topk = 16, 64, 48, 40
    sm_scale = V41_D_QK**-0.5

    q = torch.randn(
        (1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16
    ) * 0.5
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((1, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, block_size, (1, 1, topk), device=device, dtype=torch.int32
    )
    packed_extra = extra_indices = None
    if extra_fmt != "none":
        pack_extra = (
            _pack_sparse_fp8_kv_deepseek_v41 if extra_fmt == "fp8"
            else _pack_sparse_mxfp4_kv_deepseek_v41
        )
        packed_extra, _ = pack_extra(
            _make_logical_kv((1, block_size, 1, V41_D_QK), "v41", device)
        )
        extra_indices = torch.randint(
            0, block_size, (1, 1, extra_topk), device=device, dtype=torch.int32
        )

    def run(kv, extra_kv, extra_idx):
        out, _, lse = _C.sparse_prefill_fwd(
            q, kv, indices, sm_scale, D_V, None, None, None, True,
            extra_kv, extra_idx, None,
        )
        return out, lse

    ref_out, ref_lse = run(packed_kv, packed_extra, extra_indices)

    def widen(t):
        return None if t is None else _wide_outer_stride(t)

    wide_kv = widen(packed_kv)
    assert wide_kv.stride(0) > torch.iinfo(torch.int32).max
    out, lse = run(wide_kv, widen(packed_extra), widen(extra_indices))
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


def _spread_pages(t: torch.Tensor, stride0: int) -> torch.Tensor:
    """Same paged cache with its pages stride0 bytes apart."""
    assert t.element_size() == 1
    page = t.size(1) * t.stride(1)
    raw = t.as_strided((t.size(0), page), (t.stride(0), 1))
    buf = torch.empty(
        (t.size(0) - 1) * stride0 + page, dtype=t.dtype, device=t.device
    )
    buf.as_strided(raw.shape, (stride0, 1)).copy_(raw)
    return buf.as_strided(t.shape, (stride0, *t.stride()[1:]))


@pytest.mark.skipif(
    get_test_scope() == "ci", reason="allocates 2 to 4 GiB per cache"
)
@pytest.mark.parametrize("extra_fmt", ["none", "fp8", "mxfp4"])
@pytest.mark.parametrize(
    "page_stride", [1 << 31, (1 << 32) - (1 << 16), 1 << 32]
)
def test_flash_mla_v41_prefill_far_pages(page_stride, extra_fmt):
    """Unsplit 64-head prefill on two-page V4.1 caches whose second page
    starts 2 GiB above the first, ends just below 4 GiB, or starts at 4 GiB:
    the rows must be read exactly as from the compact caches."""
    from deepklox import _C

    device = "xpu"
    torch.manual_seed(2468)
    s_q, h_q, block_size, topk, extra_topk = 160, 64, 64, 72, 104
    sm_scale = V41_D_QK**-0.5

    q = torch.randn(
        (s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16
    ) * 0.5
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((2, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, 2 * block_size, (s_q, 1, topk), device=device, dtype=torch.int32
    )
    # The last token of the second page: the highest row offset.
    indices[:, :, 0] = 2 * block_size - 1
    packed_extra = extra_indices = None
    if extra_fmt != "none":
        pack_extra = (
            _pack_sparse_fp8_kv_deepseek_v41 if extra_fmt == "fp8"
            else _pack_sparse_mxfp4_kv_deepseek_v41
        )
        packed_extra, _ = pack_extra(
            _make_logical_kv((2, block_size, 1, V41_D_QK), "v41", device)
        )
        extra_indices = torch.randint(
            0, 2 * block_size, (s_q, 1, extra_topk),
            device=device, dtype=torch.int32,
        )
        extra_indices[:, :, 0] = 2 * block_size - 1

    def run(kv, extra_kv):
        out, _, lse = _C.sparse_prefill_fwd(
            q, kv, indices, sm_scale, D_V, None, None, None, True,
            extra_kv, extra_indices, None,
        )
        return out, lse

    ref_out, ref_lse = run(packed_kv, packed_extra)
    try:
        far_kv = _spread_pages(packed_kv, page_stride)
        far_extra = (
            None if packed_extra is None
            else _spread_pages(packed_extra, page_stride)
        )
    except RuntimeError:
        pytest.skip("device cannot allocate a cache above 4 GiB")
    assert far_kv.stride(0) == page_stride
    out, lse = run(far_kv, far_extra)
    torch.testing.assert_close(lse, ref_lse, atol=0, rtol=0)
    torch.testing.assert_close(out, ref_out, atol=0, rtol=0)


@pytest.mark.parametrize(
    "d_qk,head_bytes",
    [
        (576, RAW_HEAD_BYTES),  # V3.2 query on 512-byte raw rows
        (576, V41_HEAD_BYTES),  # V3.2 query on 528-byte V4.1 rows
        (576, HEAD_BYTES),  # V3.2 query on 584-byte V4 rows
        (512, V32_HEAD_BYTES),  # d_qk=512 query on 656-byte fp8_ds_mla rows
        (512, 600),  # no layout packs 600 bytes per token
        (512, 500),  # nor 500
    ],
)
def test_flash_mla_sparse_decode_fp8_rejects_layout_mismatch(d_qk, head_bytes):
    """The packed layout is inferred from (d_qk, head_bytes); an unknown width
    or a crossed pair must be refused rather than decoded with the wrong
    geometry."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    b, h_q, num_blocks, block_size, topk = 2, 8, 4, 64, 16
    q = torch.randn((b, 1, h_q, d_qk), device=device, dtype=torch.bfloat16)
    packed = torch.zeros(
        (num_blocks, block_size, 1, head_bytes),
        device=device,
        dtype=torch.float8_e4m3fn,
    )
    indices = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .expand(b, 1, topk)
        .contiguous()
    )
    with pytest.raises((ValueError, RuntimeError)):
        flash_mla_with_kvcache(
            q,
            packed,
            None,
            None,
            D_V,
            softmax_scale=d_qk**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
        )


def test_flash_mla_sparse_decode_fp8_infers_512_byte_rows():
    """512-byte rows with d_qk=512 are inferred as V32_NO_ROPE_RAW from the
    tensor alone. The same fp8 codes re-packed as DeepSeek V4.1 rows with unit
    (2^0) ue8m0 scales describe the same values, so the two decodes must agree
    with each other and with the reference; a misread width would not."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(31)
    b, h_q, num_blocks, block_size, topk = 4, 16, 16, 64, 64
    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.5
    raw_kv, dequant = _pack_sparse_fp8_kv(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        ),
        "v32_no_rope_raw",
    )
    assert raw_kv.shape[-1] == RAW_HEAD_BYTES
    indices = torch.randint(
        0, num_blocks * block_size, (b, 1, topk), device=device, dtype=torch.int32
    )
    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)

    # V4.1 view of the same codes: each token is [512 B data][16 B ue8m0
    # scales], every scale byte 127 (= 2^0).
    v41_scales = torch.full(
        (num_blocks, block_size, 1, V41_HEAD_BYTES - V41_D_QK),
        127,
        device=device,
        dtype=torch.uint8,
    )
    v41_kv = torch.cat([raw_kv.view(torch.uint8), v41_scales], dim=-1).view(
        torch.float8_e4m3fn
    )

    def run(kv):
        return flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            D_V,
            softmax_scale=RAW_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
            return_softmax_lse=True,
        )

    out, lse = _call_or_skip_unsupported("v32_no_rope_raw", lambda: run(raw_kv))
    out_v41, lse_v41 = run(v41_kv)
    ref_out, ref_lse = _reference_sparse_decode(
        q.float(), dequant, indices, RAW_D_QK**-0.5, topk_length, None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, lse_v41, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, out_v41, atol=1e-2, rtol=1e-2)


V4_TINY_BATCH_SPLITK_FULL = [
    (1, 128, 512, False, False, "none"),
    (1, 128, 512, True, False, "partial"),
    (2, 128, 512, True, False, "empty_row"),
    (3, 128, 512, False, False, "partial"),
    (4, 128, 512, True, True, "partial"),
    (8, 128, 512, True, False, "partial"),
    (1, 2048, 0, True, False, "none"),
    (1, 2048, 0, True, False, "all_empty"),
    (2, 2048, 0, False, False, "partial"),
    (4, 2048, 0, True, False, "partial"),
    (8, 2048, 0, True, True, "none"),
    (1, 137, 503, True, False, "none"),
]
V4_TINY_BATCH_SPLITK_CI = [
    (1, 128, 512, True, False, "partial"),
    (2, 128, 512, True, False, "empty_row"),
    (4, 128, 512, True, True, "partial"),
    (1, 2048, 0, True, False, "all_empty"),
    (1, 137, 503, True, False, "none"),
]
V4_ACTIVE_SPLITK_CASES = get_scope_params(
    {"default": {"cases": V4_TINY_BATCH_SPLITK_FULL}},
    {"default": {"cases": V4_TINY_BATCH_SPLITK_CI}},
)["cases"]


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize(
    "b,topk,extra_topk,has_attn_sink,is_prefill,empty_mode",
    V4_ACTIVE_SPLITK_CASES,
)
def test_flash_mla_v41_tiny_batch_splitk(
    b, topk, extra_topk, has_attn_sink, is_prefill, empty_mode
):
    """Tiny-batch V4.1 MXFP8 h_q=64 Split-K path across B=1..8, K=128+512 and
    K=2048, covering decode/prefill, attn_sink, partial/empty splits, and
    non-tile-aligned topk."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4242 + b * 31 + topk)
    h_q, block_size = 64, 64
    num_blocks, extra_num_blocks = 64, 32
    sm_scale = V41_D_QK**-0.5

    q_shape = (1, b, h_q, V41_D_QK) if is_prefill else (b, 1, h_q, V41_D_QK)
    idx_shape = (1, b, topk) if is_prefill else (b, 1, topk)
    q = torch.randn(q_shape, device=device, dtype=torch.bfloat16) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, num_blocks * block_size, idx_shape, device=device, dtype=torch.int32
    )

    packed_extra = dequant_extra = extra_indices = None
    if extra_topk > 0:
        xidx_shape = (1, b, extra_topk) if is_prefill else (b, 1, extra_topk)
        packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
            _make_logical_kv((extra_num_blocks, block_size, 1, V41_D_QK), "v41", device)
        )
        extra_indices = torch.randint(
            0,
            extra_num_blocks * block_size,
            xidx_shape,
            device=device,
            dtype=torch.int32,
        )

    len_b = 1 if is_prefill else b
    topk_length = extra_topk_length = None
    if empty_mode == "all_empty":
        indices.fill_(-1)
        topk_length = torch.zeros((len_b,), device=device, dtype=torch.int32)
    elif empty_mode == "empty_row":
        indices[0, :, :] = -1
        topk_length = torch.tensor(
            [0] + [topk // 2] * (len_b - 1), device=device, dtype=torch.int32
        )
        if extra_indices is not None:
            extra_indices[0, :, :] = -1
            extra_topk_length = torch.tensor(
                [0] + [extra_topk // 3] * (len_b - 1),
                device=device,
                dtype=torch.int32,
            )
    elif empty_mode == "partial":
        indices[..., ::19] = -1
        topk_length = torch.randint(
            1, topk + 1, (len_b,), device=device, dtype=torch.int32
        )
        if extra_indices is not None:
            extra_indices[..., ::23] = -1
            extra_topk_length = torch.randint(
                0, extra_topk + 1, (len_b,), device=device, dtype=torch.int32
            )

    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink
        else None
    )

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra,
        extra_indices,
        extra_topk_length,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


# V32_NO_ROPE_RAW through the kvcache matrix above, on GLM-5.3-Flash sized
# shapes (h_q 16 and 64 per rank, 256-token pages) instead of the full sweep.
RAW512_KVCACHE_FULL_SCOPE_PARAMS = {
    "default": {
        "block_size": [192, 256],
        "has_attn_sink": [False, True],
        "has_extra": [False, True],
        "extra_topk": [1024],
        "topk": [6, 512],
        "h_q": [16, 64],
        "s_q": [1, 32],
    }
}

RAW512_KVCACHE_CI_SCOPE_PARAMS = {
    "default": {
        "block_size": [256],
        "has_attn_sink": [True],
        "has_extra": [True],
        "extra_topk": [28],
        "topk": [48],
        "h_q": [16],
        "s_q": [1],
    }
}
RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS = get_scope_params(
    RAW512_KVCACHE_FULL_SCOPE_PARAMS, RAW512_KVCACHE_CI_SCOPE_PARAMS
)


@pytest.mark.parametrize(
    "has_attn_sink", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["has_attn_sink"]
)
@pytest.mark.parametrize("has_extra", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["has_extra"])
@pytest.mark.parametrize("block_size", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["block_size"])
@pytest.mark.parametrize("extra_topk", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["extra_topk"])
@pytest.mark.parametrize("topk", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["topk"])
@pytest.mark.parametrize("h_q", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("s_q", RAW512_KVCACHE_ACTIVE_SCOPE_PARAMS["s_q"])
def test_flash_mla_sparse_decode_fp8_kvcache_raw512(
    s_q, h_q, topk, extra_topk, block_size, has_attn_sink, has_extra
):
    test_flash_mla_sparse_decode_fp8_kvcache(
        s_q,
        h_q,
        topk,
        extra_topk,
        block_size,
        "v32_no_rope_raw",
        has_attn_sink,
        has_extra,
    )


RAW512_FULL_SCOPE_PARAMS = {
    "default": {
        "h_q": [8, 64],
        "has_attn_sink": [False, True],
        "partial_lengths": [False, True],
    }
}

RAW512_CI_SCOPE_PARAMS = {
    "default": {
        "h_q": [64],
        "has_attn_sink": [True],
        "partial_lengths": [False, True],
    }
}
RAW512_ACTIVE_SCOPE_PARAMS = get_scope_params(
    RAW512_FULL_SCOPE_PARAMS, RAW512_CI_SCOPE_PARAMS
)


@pytest.mark.parametrize("has_attn_sink", RAW512_ACTIVE_SCOPE_PARAMS["has_attn_sink"])
@pytest.mark.parametrize("h_q", RAW512_ACTIVE_SCOPE_PARAMS["h_q"])
def test_flash_mla_sparse_decode_fp8_raw512_matches_v32_with_unit_scales(
    h_q, has_attn_sink
):
    """A V32_NO_ROPE_RAW row is the V3.2 row's fp8 codes with unit scales and
    no RoPE tail. Inserting 4 float32 scales of 1.0 and a zero RoPE tail into
    every raw row, and zero RoPE dims into q, therefore describes the same
    attention problem to the V3.2 decode, so both must agree. This pins the
    unscaled, no-RoPE gather to the proven V3.2 path independently of the
    Python reference."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(97)
    b, num_blocks, block_size, topk = 6, 32, 64, 96
    sm_scale = RAW_D_QK**-0.5

    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.5
    raw_kv, _ = _pack_sparse_fp8_kv(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        ),
        "v32_no_rope_raw",
    )
    indices = torch.randint(
        0, num_blocks * block_size, (b, 1, topk), device=device, dtype=torch.int32
    )
    indices[0, 0, -1] = -1
    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)
    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink
        else None
    )

    # V3.2 view of the same cache: [512 fp8][16 B unit scales][128 B zero RoPE].
    raw_rows = raw_kv.view(torch.uint8).view(num_blocks, block_size, RAW_HEAD_BYTES)
    unit_scales = torch.ones(
        (num_blocks, block_size, V32_NUM_SCALES), device=device, dtype=torch.float32
    ).view(torch.uint8)
    rope_tail = torch.zeros(
        (num_blocks, block_size, V32_ROPE_DIM * 2), device=device, dtype=torch.uint8
    )
    v32_kv = (
        torch.cat([raw_rows, unit_scales, rope_tail], dim=-1)
        .unsqueeze(-2)
        .view(torch.float8_e4m3fn)
    )
    q_v32 = torch.cat(
        [q, torch.zeros((b, 1, h_q, V32_ROPE_DIM), device=device, dtype=q.dtype)],
        dim=-1,
    )

    def run(q_in, kv):
        return flash_mla_with_kvcache(
            q_in,
            kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            return_softmax_lse=True,
        )

    out, lse = _call_or_skip_unsupported("v32_no_rope_raw", lambda: run(q, raw_kv))
    ref_out, ref_lse = run(q_v32, v32_kv)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


# The decode extra (compressed) cache shares the main cache's row width, so on
# V32_NO_ROPE_RAW it is 512 bytes; is_prefill accepts one only for V4.1.
@pytest.mark.parametrize(
    "partial_lengths", RAW512_ACTIVE_SCOPE_PARAMS["partial_lengths"]
)
@pytest.mark.parametrize("has_attn_sink", RAW512_ACTIVE_SCOPE_PARAMS["has_attn_sink"])
@pytest.mark.parametrize("h_q", RAW512_ACTIVE_SCOPE_PARAMS["h_q"])
def test_flash_mla_sparse_decode_fp8_raw512_extra_cache(
    h_q, has_attn_sink, partial_lengths
):
    """Main and extra V32_NO_ROPE_RAW caches in one decode call, over 256-token
    pages, against the reference.

    The two scopes are tiled independently and only the main one carries the
    -1 and out-of-range entries, so swapped scope lengths, strides or masks do
    not reproduce the reference. `partial_lengths` scans a prefix of each
    scope (topk_length < topk, extra_topk_length < extra_topk), including rows
    where one or both scopes are empty; without it no length tensor is passed.
    """
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(1717)

    b, s_q = 6, 1
    topk, extra_topk = 128, 512
    # 256: the GLM-5.3-Flash page size, which has its own gather fast path.
    block_size = 256
    num_blocks, extra_num_blocks = 16, 8
    sm_scale = RAW_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.5

    def raw_pool(blocks: int, seed: int):
        torch.manual_seed(seed)
        return _pack_sparse_fp8_kv(
            _make_logical_kv(
                (blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
            ),
            "v32_no_rope_raw",
        )

    packed_kv, dequant_kv = raw_pool(num_blocks, 11)
    packed_extra_kv, dequant_extra_kv = raw_pool(extra_num_blocks, 29)
    assert packed_kv.shape[-1] == RAW_HEAD_BYTES
    assert packed_extra_kv.shape[-1] == RAW_HEAD_BYTES

    indices = torch.randint(
        0, num_blocks * block_size, (b, s_q, topk), device=device, dtype=torch.int32
    )
    # An unused slot and a slot past the pool: both contribute nothing.
    indices[0, 0, -1] = -1
    indices[1, 0, 0] = num_blocks * block_size + 7
    extra_indices = torch.randint(
        0,
        extra_num_blocks * block_size,
        (b, s_q, extra_topk),
        device=device,
        dtype=torch.int32,
    )

    if partial_lengths:
        topk_length = torch.tensor(
            [0, 1, 33, topk, 7, 64], device=device, dtype=torch.int32
        )
        extra_topk_length = torch.tensor(
            [0, 96, 5, extra_topk, 0, 300], device=device, dtype=torch.int32
        )
    else:
        # No length tensors: the kernels built without topk_length.
        topk_length = None
        extra_topk_length = None

    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_attn_sink
        else None
    )

    out, lse = _call_or_skip_unsupported(
        "v32_no_rope_raw",
        lambda: flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=packed_extra_kv,
            extra_indices_in_kvcache=extra_indices,
            topk_length=topk_length,
            extra_topk_length=extra_topk_length,
            return_softmax_lse=True,
        ),
    )

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(),
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra_kv,
        extra_indices,
        extra_topk_length,
    )

    assert out.shape == (b, s_q, h_q, D_V)
    assert lse.shape == (b, s_q, h_q)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize(
    "extra_head_bytes",
    [
        V41_MXFP4_HEAD_BYTES,  # 272: V4.1 MXFP4 compressed rows
        V41_HEAD_BYTES,  # 528: V4.1 MXFP8 rows
        HEAD_BYTES,  # 584: V4 rows
    ],
)
def test_flash_mla_sparse_decode_fp8_raw512_rejects_extra_cache_width(
    extra_head_bytes,
):
    """The extra cache shares the main cache's layout, so on V32_NO_ROPE_RAW
    its rows must be 512 bytes. A different width (including the 272-byte
    MXFP4 rows, which only V4.1 accepts) must be refused rather than gathered
    with the wrong row pitch."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    b, h_q, num_blocks, block_size, topk, extra_topk = 2, 8, 4, 64, 16, 16
    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        ),
        "v32_no_rope_raw",
    )
    packed_extra_kv = torch.zeros(
        (num_blocks, block_size, 1, extra_head_bytes),
        device=device,
        dtype=torch.uint8,
    )
    indices = torch.zeros((b, 1, topk), device=device, dtype=torch.int32)
    extra_indices = torch.zeros((b, 1, extra_topk), device=device, dtype=torch.int32)

    with pytest.raises((ValueError, RuntimeError)):
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=RAW_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            extra_k_cache=packed_extra_kv,
            extra_indices_in_kvcache=extra_indices,
        )


def test_flash_mla_sparse_decode_fp8_raw512_rejects_extra_cache_on_is_prefill():
    """is_prefill=True gathers a second cache only for the V4.1 MXFP8 layout,
    so passing one with the raw 512-byte layout must be refused instead of
    silently dropping the extra rows from the result."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    b, s_q, h_q, num_blocks, block_size, topk = 2, 4, 8, 4, 64, 16
    q = torch.randn((b, s_q, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        ),
        "v32_no_rope_raw",
    )
    indices = torch.zeros((b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.zeros((b, s_q, topk), device=device, dtype=torch.int32)

    with pytest.raises((ValueError, RuntimeError)):
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=RAW_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            extra_k_cache=packed_kv,
            extra_indices_in_kvcache=extra_indices,
            is_prefill=True,
        )


@pytest.mark.parametrize("padded", ["kv", "extra_kv"])
def test_flash_mla_sparse_decode_fp8_raw512_rejects_padded_rows(padded):
    """The 512-byte row width alone selects V32_NO_ROPE_RAW, so rows cut out of
    a wider record (528-byte rows sliced to their first 512 bytes, stride(1)
    528) must be refused: the gather steps 512 bytes per token and would read
    the next token from the padding."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    b, h_q, num_blocks, block_size, topk = 2, 8, 4, 64, 16
    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        ),
        "v32_no_rope_raw",
    )
    padded_kv = torch.zeros(
        (num_blocks, block_size, 1, V41_HEAD_BYTES),
        device=device,
        dtype=torch.float8_e4m3fn,
    )[..., :RAW_HEAD_BYTES]
    assert padded_kv.shape[-1] == RAW_HEAD_BYTES
    assert padded_kv.stride(1) == V41_HEAD_BYTES
    indices = torch.zeros((b, 1, topk), device=device, dtype=torch.int32)

    extra = {}
    if padded == "extra_kv":
        extra = {"extra_k_cache": padded_kv, "extra_indices_in_kvcache": indices}

    with pytest.raises(RuntimeError) as excinfo:
        flash_mla_with_kvcache(
            q,
            padded_kv if padded == "kv" else packed_kv,
            None,
            None,
            D_V,
            softmax_scale=RAW_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            **extra,
        )
    if "only supported" in str(excinfo.value):
        pytest.skip("V32_NO_ROPE_RAW sparse decode needs the XE3P v1 build")
    assert "512-byte token rows" in str(excinfo.value)


# ---------------------------------------------------------------------------
# GLM-5.3-Flash shapes on the V32_NO_ROPE_RAW fp8 sparse KV layout,
# through both entry points (decode kernel and is_prefill=True).
#
# GLM-5.3-Flash runs sparse MLA over a 512 B/token cache of unscaled e4m3 codes
# (no scales, no RoPE), BF16 queries, pages of 256 tokens and a softmax scale of
# 1/16 (qk_head_dim 256). Its sparse indexer (the kpool path) emits one index
# row of width 2051 per query token, laid out as kpool_expand_pools_and_append_tail
# writes it: pool slot g holds the 4 consecutive slots of the g-th selected group
# in columns 4g..4g+3, -1 where no group fills the slot, and the newest 0-3
# tokens always sit at columns 2048..2050. topk_length is the prefix the kernel
# scans, which must reach past the tail whenever there is one.
#
# The tests below build those rows without an sglang dependency and run them
# through both entry points of flash_mla_with_kvcache, the decode kernel and
# is_prefill=True, against an fp32 reference. The row patterns are the ones the
# model produces in decode, MTP verify and prefill / extend.
# ---------------------------------------------------------------------------

# GLM-5.3-Flash geometry.
GLM53_PAGE_SIZE = 256
GLM53_SM_SCALE = 1.0 / 16  # qk_head_dim 256

# kpool indexer output geometry.
KPOOL_INDEX_TOPK = 2048  # tokens covered by the selected pool groups
KPOOL_SIZE = 4  # tokens per pool group
KPOOL_INDEX_WIDTH = KPOOL_INDEX_TOPK + KPOOL_SIZE - 1  # 2051 entries per row
KPOOL_MAX_GROUPS = KPOOL_INDEX_TOPK // KPOOL_SIZE  # 512 groups per row


def _glm53_num_pages(requests: list[list[int]]) -> int:
    """KV pool size for a batch: page 0, which sglang reserves, plus every
    request's own pages. Each request maps its logical pages through its own
    table, so a batch of many long requests needs many more pages than any
    single request does."""
    return 1 + sum(
        math.ceil((max(visible) if visible else 0) / GLM53_PAGE_SIZE)
        for visible in requests
    )


GLM53_FULL_SCOPE_PARAMS = {
    "default": {
        "entry": ["decode", "prefill"],
        "h_q": [64, 16],
        "case": [
            "sparse_tails",
            "short_full_width",
            "history_holes",
            "decode_rows_1",
            "decode_rows_3",
            "mixed_batch_64",
            "mtp_verify_3",
            "prefill_chunk_96",
        ],
    }
}

GLM53_CI_SCOPE_PARAMS = {
    "default": {
        "entry": ["decode", "prefill"],
        "h_q": [64],
        # Short, sparse-tail and empty rows in one call; the other row
        # patterns run nightly.
        "case": ["mixed_batch_64"],
    }
}
GLM53_ACTIVE_SCOPE_PARAMS = get_scope_params(
    GLM53_FULL_SCOPE_PARAMS, GLM53_CI_SCOPE_PARAMS
)


def _kpool_topk_length(length: int) -> int:
    """Valid index entries for a row that sees `length` tokens.

    All tokens up to 2051; beyond that 512 groups of 4 plus the 0-3 newest
    tokens that do not complete a group yet.
    """
    return (
        KPOOL_SIZE * min(length // KPOOL_SIZE, KPOOL_MAX_GROUPS) + length % KPOOL_SIZE
    )


def _kpool_prefix_length(length: int) -> int:
    """Entries the kernel must scan for a row that sees `length` tokens: the
    selected history when the length is a multiple of 4, else up to the tail
    at column 2048 (2049..2051)."""
    tail = length % KPOOL_SIZE
    if tail:
        return KPOOL_INDEX_TOPK + tail
    return KPOOL_SIZE * min(length // KPOOL_SIZE, KPOOL_MAX_GROUPS)


def _row_prefix(row: torch.Tensor) -> int:
    """Smallest prefix of `row` holding every non-negative entry."""
    valid = (row >= 0).nonzero()
    return int(valid.max()) + 1 if valid.numel() else 0


class _KpoolIndexBuilder:
    """Builds GLM-5.3-Flash index rows as kpool_expand_pools_and_append_tail
    lays them out.

    Every request maps its logical pages through its own random, non-monotonic
    page table; page 0 is never handed out, as sglang reserves it. The rows of
    one request share its page table. `hole_rate` drops that fraction of the
    selected pool slots to -1, as the producer does for unfilled pool ids. All
    random choices come from `seed`.
    """

    def __init__(self, num_pages: int, device, seed: int, hole_rate: float = 0.0):
        self.device = device
        self.hole_rate = hole_rate
        self.gen = torch.Generator().manual_seed(seed)
        self.free_pages = (
            torch.randperm(num_pages - 1, generator=self.gen) + 1
        ).tolist()

    def new_page_table(self, max_length: int) -> torch.Tensor:
        n = math.ceil(max_length / GLM53_PAGE_SIZE)
        assert len(self.free_pages) >= n, "KV pool too small for this case"
        return torch.tensor(
            [self.free_pages.pop() for _ in range(n)], dtype=torch.int64
        )

    def row(self, length: int, page_table: torch.Tensor) -> torch.Tensor:
        """One index row for a request whose first `length` tokens are visible.

        Pool slot g (columns 4g..4g+3) holds the 4 consecutive slots of the
        g-th selected group, -1 where no group fills the slot; the newest
        `length mod 4` tokens sit at columns 2048..2050; -1 elsewhere.
        """
        row = torch.full((KPOOL_INDEX_WIDTH,), -1, dtype=torch.int32)
        n_groups = length // KPOOL_SIZE
        if n_groups > KPOOL_MAX_GROUPS:
            # The indexer's top-k: 512 distinct groups out of the history,
            # in score order (not sorted by position).
            groups = torch.randperm(n_groups, generator=self.gen)[:KPOOL_MAX_GROUPS]
        else:
            groups = torch.arange(n_groups)
        if self.hole_rate > 0 and groups.numel() > 1:
            keep = torch.rand(groups.numel(), generator=self.gen) >= self.hole_rate
            keep[0] = True
            groups = torch.where(keep, groups, torch.full_like(groups, -1))

        def to_slots(pos: torch.Tensor) -> torch.Tensor:
            # Groups are 4-aligned, so each one lies inside a single page.
            slots = page_table[pos // GLM53_PAGE_SIZE] * GLM53_PAGE_SIZE
            return (slots + pos % GLM53_PAGE_SIZE).to(torch.int32)

        if groups.numel():
            group_pos = (
                groups[:, None] * KPOOL_SIZE + torch.arange(KPOOL_SIZE)[None, :]
            ).reshape(-1)
            hist = to_slots(group_pos.clamp_min(0))
            hist[group_pos < 0] = -1
            row[: hist.numel()] = hist
        tail_count = length % KPOOL_SIZE
        if tail_count:
            tail_pos = torch.arange(n_groups * KPOOL_SIZE, length)
            row[KPOOL_INDEX_TOPK : KPOOL_INDEX_TOPK + tail_count] = to_slots(tail_pos)
        if self.hole_rate == 0:
            assert int((row >= 0).sum()) == _kpool_topk_length(length)
            assert _row_prefix(row) == _kpool_prefix_length(length)
        return row

    def batch(self, requests: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        """Index rows for a batch; `requests` holds one list of visible lengths
        per request. Returns indices [R, 1, W] and topk_length [R] (the prefix
        covering every valid entry), int32, on the device, rows in request
        order."""
        rows, lengths = [], []
        for visible in requests:
            table = self.new_page_table(max(visible) if visible else 0)
            for length in visible:
                row = self.row(length, table)
                rows.append(row)
                lengths.append(_row_prefix(row))
        indices = torch.stack(rows).unsqueeze(1).to(self.device)
        topk_length = torch.tensor(lengths, dtype=torch.int32, device=self.device)
        return indices, topk_length


def _make_glm53_raw_pool(
    num_pages: int, device, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """A V32_NO_ROPE_RAW KV pool [num_pages, 256, 1, 512] of e4m3 codes on
    `device`, plus the bf16 values the kernel reconstructs, [num_pages * 256,
    512] (exact), on the CPU for the reference.

    The GLM fixtures are drawn on the CPU and uploaded, and the reference runs
    on the CPU, so the device only executes the kernel under test. That keeps
    these cases usable on a simulated GPU, where a 48 MB randn or an fp32
    einsum over the whole batch costs far more than the kernel itself.
    """
    gen = torch.Generator().manual_seed(seed)
    latent = torch.randn((num_pages * GLM53_PAGE_SIZE, RAW_D_QK), generator=gen) * 0.5
    codes = latent.to(torch.float8_e4m3fn)
    pool = codes.view(num_pages, GLM53_PAGE_SIZE, 1, RAW_HEAD_BYTES).to(device)
    return pool, codes.to(torch.bfloat16)


def _make_glm53_q(num_rows: int, h_q: int, device, seed: int) -> torch.Tensor:
    """bf16 queries [num_rows, h_q, 512], drawn on the CPU and uploaded."""
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn((num_rows, h_q, RAW_D_QK), dtype=torch.bfloat16, generator=gen)
    return (q * 0.5).to(device)


def _run_glm53_entry(
    entry: str, q, pool, indices, topk_length, return_softmax_lse=True
):
    """flash_mla_with_kvcache the way the GLM-5.3-Flash integration calls it:
    one query token per row, no block table, no sink, heuristic splits."""
    from deepklox import flash_mla_with_kvcache

    try:
        out, lse = flash_mla_with_kvcache(
            q.unsqueeze(1),
            pool,
            None,
            None,
            D_V,
            softmax_scale=GLM53_SM_SCALE,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
            return_softmax_lse=return_softmax_lse,
            is_prefill=entry == "prefill",
        )
    except RuntimeError as e:
        if "V32_NO_ROPE_RAW" in str(e) and "only supported" in str(e):
            pytest.skip("V32_NO_ROPE_RAW sparse decode needs the XE3P v1 build")
        raise
    return out.squeeze(1), (None if lse is None else lse.squeeze(1))


def _glm53_prefill_chunk_requests(num_rows: int) -> list[list[int]]:
    """A ragged prefill / extend chunk of `num_rows` query tokens: two requests
    prefilled from scratch (visible length rising from 1) and one extend
    request whose rows start after a 6000-token cached prefix."""
    first = max(1, int(num_rows * 0.4))
    second = max(1, int(num_rows * 0.15))
    extend = num_rows - first - second
    assert extend >= 1
    prefix = 6000
    return [
        list(range(1, first + 1)),
        list(range(1, second + 1)),
        list(range(prefix + 1, prefix + extend + 1)),
    ]


def _glm53_case_requests(case: str) -> list[list[int]]:
    """Visible lengths per request for every kpool row pattern. Deployment
    sizes are timed by benchmarks/benchmark_flash_mla.py --case-set
    glm5.3-flash."""
    if case == "sparse_tails":
        # Sparse regime, all four tails: at 2048..2051 every group is still
        # selected (topk_length = L); from 2052 on 512 of the groups are, so
        # topk_length = 2048 + (L mod 4), and 2048 leaves the 65th top-k tile
        # fully beyond the length.
        return [[L] for L in (2048, 2051, 2052, 2053, 2054, 6003)]
    if case == "short_full_width":
        # Short contexts: a few groups in the first tiles, -1 up to column 2048
        # and the tail there, so a row with a tail spans the full width while
        # one without stops at its last group.
        return [[L] for L in (1, 3, 31, 32, 33, 2047, 2050)]
    if case == "history_holes":
        # Unfilled pool slots: -1 inside the prefix, the tail still at column
        # 2048, in the sparse and the dense regime.
        return [[9001, 9002], [3000], [777, 778, 780], [40]]
    if case.startswith("decode_rows_"):
        # Decode with few rows and short lengths: split-KV active with most
        # splits empty; non-power-of-two row counts give uneven split counts.
        num_rows = int(case.rsplit("_", 1)[1])
        return [[L] for L in (5, 17, 1, 40, 9, 3)[:num_rows]]
    if case.startswith("mixed_batch_"):
        # Short-context, sparse and empty rows in one call.
        num_rows = int(case.rsplit("_", 1)[1])
        pattern = (0, 7, 100, 2049, 3000, 2051, 1, 2048, 5000, 0, 33, 2052)
        return [[pattern[i % len(pattern)]] for i in range(num_rows)]
    if case.startswith("mtp_verify_"):
        # 1 + n_draft consecutive rows per request, lengths L, L+1, ...; the
        # tail changes row to row and crosses 2050 -> 2051 (all groups
        # selected -> 512 of 513) inside a request.
        rows_per_request = int(case.rsplit("_", 1)[1])
        starts = (2047, 2049, 2050, 2052, 4000)
        return [[L0 + i for i in range(rows_per_request)] for L0 in starts]
    if case.startswith("prefill_chunk_"):
        return _glm53_prefill_chunk_requests(int(case.rsplit("_", 1)[1]))
    raise ValueError(case)


def _build_glm53_case(case: str, h_q: int, device):
    requests = _glm53_case_requests(case)
    num_rows = sum(len(r) for r in requests)
    num_pages = _glm53_num_pages(requests)
    builder = _KpoolIndexBuilder(
        num_pages,
        device,
        seed=zlib.crc32(case.encode()),
        hole_rate=0.2 if case == "history_holes" else 0.0,
    )
    indices, topk_length = builder.batch(requests)
    pool, kv_bf16 = _make_glm53_raw_pool(num_pages, device, seed=11)
    q = _make_glm53_q(num_rows, h_q, device, seed=num_rows * 131 + h_q)
    return q, pool, kv_bf16, indices, topk_length


def _assert_glm53_matches_reference(out, lse, q, kv_bf16, indices, topk_length):
    ref_out, ref_lse = _reference_sparse_decode(
        q.cpu().unsqueeze(1),
        kv_bf16,
        indices.cpu(),
        GLM53_SM_SCALE,
        None if topk_length is None else topk_length.cpu(),
        None,
    )
    ref_out, ref_lse = ref_out.squeeze(1), ref_lse.squeeze(1)
    out, lse = out.cpu(), lse.cpu()
    assert not torch.isnan(out).any()
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("case", GLM53_ACTIVE_SCOPE_PARAMS["case"])
@pytest.mark.parametrize("h_q", GLM53_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("entry", GLM53_ACTIVE_SCOPE_PARAMS["entry"])
def test_flash_mla_sparse_decode_fp8_glm53_flash_kpool_rows(entry, h_q, case):
    """GLM-5.3-Flash kpool index rows on both entry points, against the
    reference, with the kpool width 2051, 256-token pages, softmax scale 1/16
    and the kernel's split heuristic. Also checks return_softmax_lse=False
    gives the identical output on that default path."""
    device = "xpu"
    q, pool, kv_bf16, indices, topk_length = _build_glm53_case(case, h_q, device)
    assert indices.shape == (q.shape[0], 1, KPOOL_INDEX_WIDTH)

    out, lse = _run_glm53_entry(entry, q, pool, indices, topk_length)
    assert out.shape == (q.shape[0], h_q, D_V)
    assert lse.shape == (q.shape[0], h_q)
    _assert_glm53_matches_reference(out, lse, q, kv_bf16, indices, topk_length)

    out_no_lse, lse_none = _run_glm53_entry(
        entry, q, pool, indices, topk_length, return_softmax_lse=False
    )
    assert lse_none is None
    torch.testing.assert_close(out_no_lse, out, atol=0, rtol=0)


@pytest.mark.parametrize("h_q", GLM53_ACTIVE_SCOPE_PARAMS["h_q"])
@pytest.mark.parametrize("entry", GLM53_ACTIVE_SCOPE_PARAMS["entry"])
def test_flash_mla_sparse_decode_fp8_glm53_flash_padding_rows(entry, h_q):
    """Padding rows (graph-padded batches, idle ranks): topk_length 0, and
    all -1 rows when topk_length is not passed. Output 0, LSE +inf, no NaN, and
    the live rows in the same batch are unaffected."""
    device = "xpu"
    requests = [[0], [2051], [0], [7], [3000], [0], [0], [2048]]
    num_pages = _glm53_num_pages(requests)
    builder = _KpoolIndexBuilder(num_pages, device, seed=5)
    indices, topk_length = builder.batch(requests)
    pool, kv_bf16 = _make_glm53_raw_pool(num_pages, device, seed=11)
    q = _make_glm53_q(len(requests), h_q, device, seed=7)
    padded = topk_length == 0
    assert padded.sum() == 4

    # topk_length marks the padding rows.
    out, lse = _run_glm53_entry(entry, q, pool, indices, topk_length)
    assert not torch.isnan(out).any() and not torch.isnan(lse).any()
    assert (out[padded] == 0).all()
    assert torch.isinf(lse[padded]).all() and (lse[padded] > 0).all()
    _assert_glm53_matches_reference(out, lse, q, kv_bf16, indices, topk_length)

    # Without topk_length the padding rows are all -1.
    assert (indices[padded] == -1).all()
    out, lse = _run_glm53_entry(entry, q, pool, indices, None)
    assert not torch.isnan(out).any() and not torch.isnan(lse).any()
    assert (out[padded] == 0).all()
    assert torch.isinf(lse[padded]).all() and (lse[padded] > 0).all()
    _assert_glm53_matches_reference(out, lse, q, kv_bf16, indices, None)


@pytest.mark.parametrize("h_q", GLM53_ACTIVE_SCOPE_PARAMS["h_q"])
def test_flash_mla_sparse_decode_fp8_glm53_flash_entries_agree(h_q):
    """The decode kernel and is_prefill=True compute the same arithmetic for
    this layout, so they must agree on the kpool MTP verify rows."""
    device = "xpu"
    q, pool, _, indices, topk_length = _build_glm53_case("mtp_verify_3", h_q, device)
    out_decode, lse_decode = _run_glm53_entry("decode", q, pool, indices, topk_length)
    out_prefill, lse_prefill = _run_glm53_entry(
        "prefill", q, pool, indices, topk_length
    )
    torch.testing.assert_close(lse_prefill, lse_decode, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_prefill, out_decode, atol=1e-2, rtol=1e-2)


def test_flash_mla_sparse_decode_fp8_kpool_index_builder():
    """The index generator itself: valid counts and prefix lengths, the
    producer's layout (groups in their pool slots, -1 holes, the tail at
    column 2048), 4-aligned groups inside a page, and page 0 never used. Runs
    on CPU."""
    lengths = (0, 1, 3, 2047, 2048, 2051, 2052, 2053, 2054, 2055, 9000)
    assert [_kpool_topk_length(L) for L in lengths] == [
        0,
        1,
        3,
        2047,
        2048,
        2051,
        2048,
        2049,
        2050,
        2051,
        2048,
    ]
    assert [_kpool_prefix_length(L) for L in lengths] == [
        0,
        2049,
        2051,
        2051,
        2048,
        2051,
        2048,
        2049,
        2050,
        2051,
        2048,
    ]
    T = KPOOL_INDEX_TOPK
    requests = [[2051, 2052], [5], [0]]
    builder = _KpoolIndexBuilder(_glm53_num_pages(requests), "cpu", seed=3)
    indices, topk_length = builder.batch(requests)
    assert indices.shape == (4, 1, KPOOL_INDEX_WIDTH) and indices.dtype == torch.int32
    assert topk_length.tolist() == [2051, 2048, 2049, 0]
    for r, L in enumerate((2051, 2052, 5, 0)):
        row = indices[r, 0]
        valid = row >= 0
        assert int(valid.sum()) == _kpool_topk_length(L)
        assert (row[valid] >= GLM53_PAGE_SIZE).all()  # page 0 reserved
        n = int(topk_length[r])
        assert (row[n:] == -1).all() and (n == 0 or bool(valid[n - 1]))
    # Row 0 sees 2051 tokens: 512 whole groups then a 3-token tail at column
    # 2048; row 1 at 2052 selects 512 of 513 groups and has no tail. Both
    # share a page table.
    for r, n_tail in ((0, 3), (1, 0)):
        row = indices[r, 0]
        groups = row[:T].view(KPOOL_MAX_GROUPS, KPOOL_SIZE)
        assert (groups >= 0).all()
        assert (groups[:, 1:] - groups[:, :-1] == 1).all()  # 4 consecutive slots
        assert (groups[:, 0] % KPOOL_SIZE == 0).all()  # 4-aligned in the page
        assert len(set(groups[:, 0].tolist())) == KPOOL_MAX_GROUPS  # distinct groups
        tail = row[T : T + n_tail]
        assert (tail >= 0).all() and (row[T + n_tail :] == -1).all()
        if n_tail:
            assert (tail - tail[0] == torch.arange(n_tail, dtype=tail.dtype)).all()
    pages0 = set((indices[0, 0, indices[0, 0] >= 0] // GLM53_PAGE_SIZE).tolist())
    pages1 = set((indices[1, 0, :T] // GLM53_PAGE_SIZE).tolist())
    assert pages1 <= pages0  # the request's rows share one page table
    # Row 2 sees 5 tokens: one group in slot 0, -1 up to column 2048, where the
    # newest token sits, all in one page.
    row = indices[2, 0]
    assert (row[:4] - row[0] == torch.arange(4, dtype=row.dtype)).all()
    assert (row[4:T] == -1).all() and row[T] == row[3] + 1
    assert (row[T + 1 :] == -1).all()
    # Holes: dropped pool slots are -1 inside the prefix, the tail keeps
    # column 2048 and the prefix still reaches it.
    holey = _KpoolIndexBuilder(
        _glm53_num_pages([[9001]]), "cpu", seed=4, hole_rate=0.25
    )
    indices, topk_length = holey.batch([[9001]])
    row = indices[0, 0]
    hist = row[:T].view(KPOOL_MAX_GROUPS, KPOOL_SIZE)
    dropped = (hist < 0).all(dim=1)
    assert 0 < int(dropped.sum()) < KPOOL_MAX_GROUPS
    assert ((hist < 0) == dropped[:, None]).all()  # whole slots, never partial
    assert int(topk_length[0]) == T + 1 and row[T] >= 0 and (row[T + 1 :] == -1).all()

def _v4_dispatch_enabled(is_prefill: bool, *, require_splitk: bool = True) -> bool:
    if os.environ.get("DEEPKLOX_SPARSE_PREFILL_V4", "").startswith("0"):
        return False
    if not is_prefill and os.environ.get("DEEPKLOX_SPARSE_DECODE_V4", "").startswith(
        "0"
    ):
        return False
    if require_splitk and os.environ.get(
        "DEEPKLOX_SPARSE_PREFILL_V4_SPLITK", ""
    ).startswith("0"):
        return False
    fused_env = (
        "DEEPKLOX_SPARSE_PREFILL_DISABLE_FUSED"
        if is_prefill
        else "DEEPKLOX_SPARSE_DECODE_DISABLE_FUSED"
    )
    return not os.environ.get(fused_env, "").startswith("1")


def _v4_teams_enabled() -> bool:
    return not os.environ.get("DEEPKLOX_SPARSE_PREFILL_V4_TEAMS", "").startswith("0")


V4_EXTENDED_FULL_SCOPE_PARAMS = {
    "persistent_modes": [
        (b, s_q, topk, has_sink, has_extra, is_prefill)
        for is_prefill in (False, True)
        for has_extra in (False, True)
        for has_sink in (False, True)
        for b, s_q, topk in ((8, 5, 2048), (16, 5, 2048), (25, 5, 512))
    ],
    "large_common_logit": [
        (p, s)
        for p in ("splitk", "intracore32")
        for s in ("none", "equal_to_lse", "dominant")
    ],
    "neg_topk": [32, 64, 512],
    "extreme_neg": ["splitk", "wholetok", "intracore32"],
    "slot_limit_vals": [
        (p, s) for s in (None, math.inf) for p in ("splitk", "wholetok", "intracore32")
    ],
    "pow2_pages": [
        (1, 1, True),
        (16, 64, True),
        (32, 32, True),
        (128, 16, True),
        (256, 64, True),
        (16, 32, False),
        (1, 1, False),
    ],
    "multi_head_groups": [
        (128, 1, 40, True),
        (128, 1, 80, True),
        (256, 1, 20, True),
        (128, 4, 1, False),
        (192, 1, 16, True),
    ],
    "raw512_end": [
        (64, 1, True),
        (128, 1, True),
        (64, 32, True),
        (64, 1, False),
        (128, 32, False),
    ],
    "extra_mxfp4": [
        (64, 1, 40, 64, 64, True),
        (64, 1, 80, 64, 64, True),
        (64, 1, 64, 16, 32, True),
        (128, 1, 40, 64, 32, True),
        (64, 4, 1, 64, 64, False),
        (128, 4, 1, 32, 16, False),
    ],
    "narrow_heads": [
        (16, 4, 1, 512, 32, False, False, False),
        (32, 4, 1, 512, 64, False, False, False),
        (16, 128, 1, 640, 32, False, False, False),
        (32, 128, 1, 640, 64, False, False, True),
        (16, 64, 1, 512, 64, True, True, False),
        (32, 8, 1, 512, 64, True, True, False),
    ],
    "fp8_v32": [
        (16, 4, 1, 512, 64, False, False),
        (32, 4, 1, 512, 64, False, False),
        (64, 4, 1, 512, 64, False, False),
        (128, 4, 1, 512, 64, False, False),
        (16, 160, 1, 512, 64, False, True),
        (32, 120, 1, 512, 64, False, False),
        (64, 96, 1, 512, 64, False, True),
        (64, 64, 1, 512, 64, True, False),
        (128, 40, 1, 256, 64, True, False),
    ],
    "mxfp4_empty_extra": [
        (h_q, is_prefill) for h_q in (16, 64) for is_prefill in (False, True)
    ],
    "midbatch_h64": ["v41", "raw512", "mxfp4", "bf16_512"],
}
V4_EXTENDED_CI_SCOPE_PARAMS = {
    "persistent_modes": [
        (8, 5, 2048, False, False, False),
        (16, 5, 2048, True, True, True),
        (25, 5, 512, True, False, False),
        (25, 5, 512, False, True, True),
    ],
    "large_common_logit": [
        ("splitk", "equal_to_lse"),
        ("intracore32", "dominant"),
    ],
    "neg_topk": [32, 512],
    "extreme_neg": ["splitk", "intracore32"],
    "slot_limit_vals": [("splitk", None), ("intracore32", math.inf)],
    "pow2_pages": [(1, 1, True), (16, 64, True), (16, 32, False)],
    "multi_head_groups": [(128, 1, 40, True), (128, 4, 1, False), (192, 1, 16, True)],
    "raw512_end": [(64, 1, True), (128, 32, False)],
    "extra_mxfp4": [
        (64, 1, 40, 64, 64, True),
        (64, 1, 64, 16, 32, True),
        (128, 4, 1, 32, 16, False),
    ],
    "narrow_heads": [
        (16, 4, 1, 512, 32, False, False, False),
        (32, 128, 1, 640, 64, False, False, True),
        (16, 64, 1, 512, 64, True, True, False),
    ],
    "fp8_v32": [
        (16, 4, 1, 512, 64, False, False),
        (32, 120, 1, 512, 64, False, False),
        (64, 96, 1, 512, 64, False, True),
        (128, 40, 1, 256, 64, True, False),
    ],
    "mxfp4_empty_extra": [(16, False), (64, True)],
    "midbatch_h64": ["mxfp4", "bf16_512"],
}
V4_EXTENDED_ACTIVE_SCOPE_PARAMS = get_scope_params(
    {"default": V4_EXTENDED_FULL_SCOPE_PARAMS},
    {"default": V4_EXTENDED_CI_SCOPE_PARAMS},
)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize(
    "b,s_q,topk,has_sink,has_extra,is_prefill",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["persistent_modes"],
)
def test_flash_mla_v41_persistent_modes(b, s_q, topk, has_sink, has_extra, is_prefill):
    """V4.1 MXFP8 64-head persistent kernel across WholeTok (b=8),
    IntraCore32 (b=16), and multi-segment (b=25) schedules, with optional
    extra_kv, attn_sink, partial/zero topk_length, and return_softmax_lse."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4100 + b * 17 + int(has_sink) * 3 + int(has_extra))
    h_q, block_size = 64, 64
    num_blocks = 64
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.5
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    n_kv = num_blocks * block_size
    indices = torch.randint(0, n_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    indices[0, 0, :3] = -1
    indices[min(1, b - 1), -1, -2:] = n_kv

    topk_length = torch.randint(1, topk + 1, (b,), device=device, dtype=torch.int32)
    topk_length[0] = 0
    topk_length[-1] = topk

    packed_extra = dequant_extra = extra_indices = extra_topk_length = None
    if has_extra:
        extra_blocks, extra_topk = 16, 128
        packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
            _make_logical_kv((extra_blocks, block_size, 1, V41_D_QK), "v41", device)
        )
        n_extra = extra_blocks * block_size
        extra_indices = torch.randint(
            0, n_extra, (b, s_q, extra_topk), device=device, dtype=torch.int32
        )
        extra_indices[0, 0, :2] = -1
        extra_topk_length = torch.randint(
            0, extra_topk + 1, (b,), device=device, dtype=torch.int32
        )
        extra_topk_length[0] = 0

    attn_sink = (
        torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
        if has_sink
        else None
    )

    if not is_prefill:
        q = q.reshape(b * s_q, 1, h_q, V41_D_QK)
        indices = indices.reshape(b * s_q, 1, topk)
        topk_length = topk_length.repeat_interleave(s_q)
        if has_extra:
            extra_indices = extra_indices.reshape(b * s_q, 1, extra_topk)
            extra_topk_length = extra_topk_length.repeat_interleave(s_q)

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    out_no_lse, lse_none = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=topk_length,
        extra_topk_length=extra_topk_length,
        return_softmax_lse=False,
        is_prefill=is_prefill,
    )

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(),
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra,
        extra_indices,
        extra_topk_length,
    )

    assert lse_none is None
    assert not torch.isnan(out).any() and not torch.isnan(lse).any()
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_no_lse, out, atol=0, rtol=0)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("num_rows", [40, 80])
@torch.inference_mode()
def test_flash_mla_v41_decode_graph_replay(num_rows):
    """V4.1 MXFP8 64-head persistent decode under XPUGraph capture/replay
    matches eager bit-exactly after in-place q, indices, and topk_length updates."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4200 + num_rows)
    h_q, block_size, num_blocks, topk = 64, 64, 64, 1024
    sm_scale = V41_D_QK**-0.5

    q = (
        torch.randn((num_rows, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
        * 0.5
    )
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0,
        num_blocks * block_size,
        (num_rows, 1, topk),
        device=device,
        dtype=torch.int32,
    )
    topk_length = torch.randint(
        topk // 2, topk + 1, (num_rows,), device=device, dtype=torch.int32
    )
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25
    out = torch.empty((num_rows, 1, h_q, D_V), device=device, dtype=torch.bfloat16)

    def run():
        flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            out=out,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            return_softmax_lse=False,
            is_prefill=False,
        )
        return out

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)

    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        run()

    q.copy_(torch.randn_like(q) * 0.5)
    indices.copy_(indices.roll(1, dims=0))
    topk_length.copy_(topk_length.roll(1, dims=0))

    graph.replay()
    graph_out = out.clone()
    eager_out = run().clone()
    torch.testing.assert_close(graph_out, eager_out, atol=0, rtol=0)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@torch.inference_mode()
def test_flash_mla_v41_unaligned_q_and_out():
    """Contiguous q / out slices with storage_offset=2 (4-byte aligned, not
    64-byte aligned) fall back cleanly and produce accurate results."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4310)
    b, h_q, block_size, num_blocks, topk = 2, 64, 64, 8, 64
    sm_scale = V41_D_QK**-0.5

    q_buf = (
        torch.randn(b * h_q * V41_D_QK + 2, device=device, dtype=torch.bfloat16) * 0.5
    )
    q_dec = q_buf[2:].view(b, 1, h_q, V41_D_QK)
    out_buf = torch.empty(b * h_q * D_V + 2, device=device, dtype=torch.bfloat16)
    out_dec = out_buf[2:].view(b, 1, h_q, D_V)
    assert q_dec.is_contiguous() and q_dec.data_ptr() % 64 != 0
    assert out_dec.is_contiguous() and out_dec.data_ptr() % 64 != 0

    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, num_blocks * block_size, (b, 1, topk), device=device, dtype=torch.int32
    )

    out_got, lse_got = flash_mla_with_kvcache(
        q_dec,
        packed_kv,
        None,
        None,
        D_V,
        out=out_dec,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=False,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q_dec.float(), dequant_kv, indices, sm_scale, None, None
    )
    assert out_got.data_ptr() == out_dec.data_ptr()
    torch.testing.assert_close(lse_got, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_got, ref_out, atol=2e-2, rtol=2e-2)

    out_pre_buf = torch.empty(b * h_q * D_V + 2, device=device, dtype=torch.bfloat16)
    out_pre = out_pre_buf[2:].view(b, 1, h_q, D_V)
    out_p, lse_p = flash_mla_with_kvcache(
        q_dec,
        packed_kv,
        None,
        None,
        D_V,
        out=out_pre,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=True,
    )
    assert out_p.data_ptr() == out_pre.data_ptr()
    torch.testing.assert_close(lse_p, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_p, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize("is_prefill", [False, True])
@torch.inference_mode()
def test_flash_mla_v41_tiny_sm_scale_fallback(is_prefill):
    """Tiny positive sm_scale (e.g. 1.3e-38, where 8 / (sm_scale * log2(e))
    overflows FP32) bypasses FlashMLAV4 cleanly and matches uniform attention."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    b, h_q, block_size, num_blocks, topk = 2, 64, 64, 2, 64
    sm_scale = 1.3e-38
    q = torch.zeros((b, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    logical_kv = torch.ones(
        (num_blocks, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16
    )
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(logical_kv)
    indices = (
        torch.arange(topk, device=device, dtype=torch.int32)
        .view(1, 1, topk)
        .expand(b, 1, topk)
        .contiguous()
    )
    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q.float(), dequant_kv, indices, sm_scale, None, None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize("path_mode", ["intracore32"])
@torch.inference_mode()
def test_flash_mla_v41_fp32_partial_cancellation(path_mode):
    """IntraCore32 cross-half SLM merges stay in FP32 (num_rows=2*cores+1,
    topk=256 -> 8 tiles) so cancelling half sums (+128 vs -127.875) preserve
    the exact FP32 residual (+8 / topk). Split-K matches main's BF16 partial-O
    buffer."""
    import re
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    cores = torch.xpu.get_device_properties(device).gpu_subslice_count
    # 2 * cores + 1 tokens with 8 tiles (topk=256) satisfies
    # cost_i32 (30) < cost_whole (32) on any XeCore count.
    num_rows, topk = 2 * cores + 1, 256
    h_q, block_size, num_blocks = 64, 64, 1
    # Exact power-of-2 / E4M3-representable rows so KV dequantization is exact.
    logical_kv = torch.zeros(
        (num_blocks, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16
    )
    logical_kv[0, 0, 0, :] = 128.0
    logical_kv[0, 1, 0, :] = -128.0
    logical_kv[0, 2, 0, :] = -120.0
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(logical_kv)

    q = torch.zeros((num_rows, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    sm_scale = V41_D_QK**-0.5
    # First topk/2 keys = +128.0; next (topk/2 - 1) keys = -128.0; last key = -120.0.
    # Exact mean = +8 / topk (+0.03125 for topk=256).
    # BF16 rounding in the K1 SLM merge collapses this to 0.0.
    half = topk // 2
    row_idx = torch.tensor(
        [0] * half + [1] * (half - 1) + [2], device=device, dtype=torch.int32
    )
    indices = row_idx.view(1, 1, topk).expand(num_rows, 1, topk).contiguous()

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            return_softmax_lse=True,
            is_prefill=False,
        )
        torch.xpu.synchronize()
    if _v4_dispatch_enabled(is_prefill=False):
        kernel_names = [e.key for e in p.key_averages()]
        if _v4_teams_enabled():
            i32_re = re.compile(
                r"FlashMla(?:Bf16DSplitKernel<[^,]+,\s*true\b|Bf16HSplitKernel<[^,]+,\s*true\b)"
            )
            assert any(i32_re.search(n) for n in kernel_names), (
                f"Expected IntraCore32/Teams=true persistent kernel to run, got: {kernel_names}"
            )
        else:
            assert any(
                "FlashMlaBf16DSplitKernel" in n or "FlashMlaBf16HSplitKernel" in n
                for n in kernel_names
            ), kernel_names

    ref_out, ref_lse = _reference_sparse_decode(
        q.float(), dequant_kv, indices, sm_scale, None, None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize(
    "path_mode,sink_mode", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["large_common_logit"]
)
@torch.inference_mode()
def test_flash_mla_v41_large_common_logit_normalization(path_mode, sink_mode):
    """At large common logits (>1e8, where lse + ln(2) == lse in FP32), passing
    (m_log2, sum) separately through Split-K and IntraCore32 preserves exact
    closed-form attention output (1.0, topk/(topk+1), or 0.0) independent of
    partitioning."""
    import re
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    cores = torch.xpu.get_device_properties(device).gpu_subslice_count
    if path_mode == "splitk":
        num_rows, topk = 1, 2048
    else:
        num_rows, topk = 2 * cores + 1, 256
    h_q, block_size, num_blocks = 64, 64, 1
    logical_kv = torch.ones(
        (num_blocks, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16
    )
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(logical_kv)

    # q = 1024, k = v = 1 -> q.k = 524,288; sm_scale = 256 -> logit = 2^27 = 134,217,728.
    q = torch.full(
        (num_rows, 1, h_q, V41_D_QK), 1024.0, device=device, dtype=torch.bfloat16
    )
    sm_scale = 256.0
    common_logit = float(V41_D_QK * 1024.0 * sm_scale)
    indices = torch.zeros((num_rows, 1, topk), device=device, dtype=torch.int32)

    if sink_mode == "none":
        attn_sink = None
        expected_val = 1.0
    elif sink_mode == "equal_to_lse":
        # Keep only 2 valid keys (one in each half) so expected output is 2/3
        # instead of ~1.0, ensuring an ignored sink clearly fails tolerance.
        indices.fill_(-1)
        indices[:, :, 0] = 0
        indices[:, :, topk // 2] = 0
        attn_sink = torch.full((h_q,), common_logit, device=device, dtype=torch.float32)
        expected_val = 2.0 / 3.0
    else:
        attn_sink = torch.full(
            (h_q,), common_logit + 64.0, device=device, dtype=torch.float32
        )
        expected_val = 0.0

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            return_softmax_lse=True,
            is_prefill=False,
        )
        torch.xpu.synchronize()
    if _v4_dispatch_enabled(is_prefill=False):
        kernel_names = [e.key for e in p.key_averages()]
        if path_mode == "splitk":
            assert any("FlashMlaSplitK1Kernel" in n for n in kernel_names)
            assert any("FlashMlaSplitK2Kernel" in n for n in kernel_names)
        elif _v4_teams_enabled():
            i32_re = re.compile(
                r"FlashMla(?:Bf16DSplitKernel<[^,]+,\s*true\b|Bf16HSplitKernel<[^,]+,\s*true\b)"
            )
            assert any(i32_re.search(n) for n in kernel_names)
        else:
            assert any(
                "FlashMlaBf16DSplitKernel" in n or "FlashMlaBf16HSplitKernel" in n
                for n in kernel_names
            ), kernel_names

    assert torch.isfinite(out).all() and torch.isfinite(lse).all()
    expected = torch.full_like(out, expected_val)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize("topk", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["neg_topk"])
@torch.inference_mode()
def test_flash_mla_v41_negative_topk_length_and_short_topk(topk):
    """Negative topk_length must clamp to 0, and short topk (<= 64, 1-2 tiles)
    must run race-free."""
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    torch.manual_seed(4201 + topk)
    b, h_q, block_size, num_blocks = 16, 64, 64, 16
    q = torch.randn((b, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(
        0, num_blocks * block_size, (b, 1, topk), device=device, dtype=torch.int32
    )
    topk_length = torch.full((b,), topk // 2, device=device, dtype=torch.int32)
    topk_length[0] = -1
    topk_length[1] = -999
    topk_length[2] = 0
    sm_scale = V41_D_QK**-0.5

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
        return_softmax_lse=True,
        is_prefill=False,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q.float(), dequant_kv, indices, sm_scale, topk_length.clamp(min=0), None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.parametrize("path_mode", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["extreme_neg"])
@torch.inference_mode()
def test_flash_mla_v41_extreme_negative_scores_and_all_masked(path_mode):
    """Finite QK scores below -1e30 (Q=-2**96, K=V=1, default scale) must
    initialize softmax maxima from the first valid tile (out=1, finite lse)
    while preserving all-masked rows (out=0, lse=+inf)."""
    import math
    from deepklox import flash_mla_with_kvcache

    device = "xpu"
    cores = torch.xpu.get_device_properties(device).gpu_subslice_count
    if path_mode == "splitk":
        num_rows, topk = 3, 512
    elif path_mode == "wholetok":
        num_rows, topk = 4 * cores, 256
    else:
        num_rows, topk = 2 * cores + 1, 256
    h_q, block_size, num_blocks = 64, 64, 1
    logical_kv = torch.ones(
        (num_blocks, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16
    )
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(logical_kv)

    q_val = -float(2**96)
    q = torch.full(
        (num_rows, 1, h_q, V41_D_QK), q_val, device=device, dtype=torch.bfloat16
    )
    sm_scale = V41_D_QK**-0.5
    indices = torch.zeros((num_rows, 1, topk), device=device, dtype=torch.int32)
    # Row 0: all valid; Row 1: first 64 keys masked (-1), rest valid; Row 2: all masked.
    indices[1, 0, :64] = -1
    topk_length = torch.full((num_rows,), topk, device=device, dtype=torch.int32)
    topk_length[2] = 0

    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=topk_length,
            return_softmax_lse=True,
            is_prefill=False,
        )
        torch.xpu.synchronize()
    if _v4_dispatch_enabled(is_prefill=False):
        kernel_names = [e.key for e in p.key_averages()]
        if path_mode == "splitk":
            assert any("FlashMlaSplitK1Kernel" in n for n in kernel_names)
            assert any("FlashMlaSplitK2Kernel" in n for n in kernel_names)
        else:
            assert any(
                "FlashMlaBf16DSplitKernel" in n or "FlashMlaBf16HSplitKernel" in n
                for n in kernel_names
            )

    expected_lse = float(V41_D_QK) * q_val * sm_scale + math.log(topk)
    torch.testing.assert_close(out[0], torch.ones_like(out[0]), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(out[1], torch.ones_like(out[1]), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(
        lse[0], torch.full_like(lse[0], expected_lse), atol=0.0, rtol=1e-4
    )
    torch.testing.assert_close(
        lse[1], torch.full_like(lse[1], expected_lse), atol=0.0, rtol=1e-4
    )
    torch.testing.assert_close(out[2], torch.zeros_like(out[2]), atol=0.0, rtol=0.0)
    assert torch.isposinf(lse[2]).all()


@pytest.mark.parametrize(
    "path_mode,sink", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["slot_limit_vals"]
)
@torch.inference_mode()
def test_flash_mla_v41_large_values_at_key_slot_limit(path_mode, sink):
    """Values of 2^110 on all of the 2^17 key slots persistent MLA takes, with
    weights near 1 (the first 32 keys at logit 0, the others 7.9 log2 units
    above, under the softmax headroom of 8): the FP32 sums of P V stay finite
    and the output is 2^110, or 0 under an infinite attention sink. On 32 Xe
    cores the three row counts run Split-K, WholeTok and IntraCore32."""
    import re
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse attention needs an Xe3P device")
    if not _v4_dispatch_enabled(is_prefill=False):
        pytest.skip("V4 sparse decode switched off by env var")
    device = "xpu"
    cores = torch.xpu.get_device_properties(device).gpu_subslice_count
    num_rows = {"splitk": 3, "wholetok": 4 * cores, "intracore32": 2 * cores + 1}[
        path_mode
    ]
    h_q, keys = 64, 2**17
    kv = torch.zeros((1, 64, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
    kv[..., 0] = 2.0**110
    kv[0, 1, 0, 32] = 1.0
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(kv)
    q = torch.zeros((num_rows, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16)
    q[..., 32] = 7.9 * math.log(2.0)
    logit = float(q[0, 0, 0, 32])
    indices = torch.ones((num_rows, 1, keys), device=device, dtype=torch.int32)
    indices[..., :32] = 0
    attn_sink = None
    if sink is not None:
        attn_sink = torch.full((h_q,), sink, device=device, dtype=torch.float32)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=1.0,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            return_softmax_lse=True,
            is_prefill=False,
        )
        torch.xpu.synchronize()
    if _v4_dispatch_enabled(is_prefill=False):
        kernel_names = [e.key for e in p.key_averages()]
        assert any(
            "FlashMlaBf16DSplitKernel" in n
            or "FlashMlaBf16HSplitKernel" in n
            or "FlashMlaSplitK1Kernel" in n
            for n in kernel_names
        ), kernel_names
        if cores == 32:
            i32_re = re.compile(
                r"FlashMla(?:Bf16DSplitKernel<[^,]+,\s*true\b|Bf16HSplitKernel<[^,]+,\s*true\b)"
            )
            ran = "wholetok"
            if any("FlashMlaSplitK1Kernel" in n for n in kernel_names):
                ran = "splitk"
            elif any(i32_re.search(n) for n in kernel_names):
                ran = "intracore32"
            expected_mode = (
                "wholetok"
                if path_mode == "intracore32" and not _v4_teams_enabled()
                else path_mode
            )
            assert ran == expected_mode, kernel_names

    late = math.log(keys - 32) + logit
    expected_lse = late + math.log1p(math.exp(math.log(32) - late))
    torch.testing.assert_close(
        lse, torch.full_like(lse, expected_lse), atol=1e-3, rtol=1e-3
    )
    if sink is None:
        expected_out = torch.zeros_like(out, dtype=torch.float32)
        expected_out[..., 0] = 2.0**110
        expected_out[..., 32] = math.exp(late - expected_lse)
        torch.testing.assert_close(out.float(), expected_out, atol=0, rtol=2e-2)
    else:
        assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize("is_prefill", [False, True])
@torch.inference_mode()
def test_flash_mla_v41_key_slot_limit(is_prefill):
    """More than 2^17 key slots a token are left to the fallback kernels: no
    persistent / Split-K kernel runs, and uniform attention over 2^17 + 64 keys
    is right."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse attention needs an Xe3P device")
    device = "xpu"
    h_q, block_size, keys = 64, 64, 2**17 + 64
    shape = (1, 33, h_q, V41_D_QK) if is_prefill else (3, 1, h_q, V41_D_QK)
    q = torch.zeros(shape, device=device, dtype=torch.bfloat16)
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        torch.ones((1, block_size, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
    )
    indices = (
        (torch.arange(keys, device=device, dtype=torch.int32) % block_size)
        .expand(shape[0], shape[1], keys)
        .contiguous()
    )
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=V41_D_QK**-0.5,
            is_fp8_kvcache=True,
            indices=indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in p.key_averages()]
    assert not any(
        "FlashMlaBf16DSplitKernel" in n
        or "FlashMlaBf16HSplitKernel" in n
        or "FlashMlaSplitK" in n
        for n in kernel_names
    ), kernel_names
    torch.testing.assert_close(
        lse, torch.full_like(lse, math.log(keys)), atol=1e-3, rtol=1e-3
    )
    torch.testing.assert_close(
        out.float(), torch.ones_like(out, dtype=torch.float32), atol=1e-2, rtol=1e-2
    )


@pytest.mark.parametrize(
    "block_size,extra_block_size,is_prefill",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["pow2_pages"],
)
def test_flash_mla_v4_pow2_page_size_and_padded_strides(
    block_size, extra_block_size, is_prefill
):
    """Power-of-2 page sizes (including flat page_size=1), mismatched main vs
    extra page sizes, and padded outer block strides (stride(0) > page_size *
    row_bytes) across prefill and decode."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3101 + block_size * 7 + extra_block_size)
    b = 1 if is_prefill else 4
    s_q = 40 if is_prefill else 1
    h_q, topk, extra_topk = 64, 96, 64
    s_kv = 256
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((s_kv // block_size, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv(
            (s_kv // extra_block_size, extra_block_size, 1, V41_D_QK), "v41", device
        )
    )
    nb = packed_kv.shape[0]
    padded_storage = torch.zeros(
        (nb, block_size + 1, 1, V41_HEAD_BYTES), device=device, dtype=packed_kv.dtype
    )
    padded_storage[:, :block_size] = packed_kv
    kv_padded = padded_storage[:, :block_size]
    assert kv_padded.stride(0) > block_size * V41_HEAD_BYTES

    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        0, s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
    )
    attn_sink = torch.randn((h_q,), device=device, dtype=torch.float32) * 0.25

    out, lse = flash_mla_with_kvcache(
        q,
        kv_padded,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        None,
        attn_sink,
        dequant_extra,
        extra_indices,
        None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "h_q,b,s_q,is_prefill",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["multi_head_groups"],
)
def test_flash_mla_v4_multi_head_groups_with_sink(h_q, b, s_q, is_prefill):
    """Multi-head-group h_q = 64 * 2^k (including IntraCore32 and SplitK) with
    distinct per-head attn_sink, plus clean fallback for non-pow2 h_q=192."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3201 + h_q + s_q)
    num_blocks, block_size, topk, extra_topk = 4, 64, 96, 64
    s_kv = num_blocks * block_size
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        0, s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
    )
    attn_sink = torch.linspace(-2.0, 2.5, h_q, device=device, dtype=torch.float32)

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        None,
        attn_sink,
        dequant_extra,
        extra_indices,
        None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "h_q,block_size,is_prefill",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["raw512_end"],
)
def test_flash_mla_v4_raw512_exact_end_boundary(h_q, block_size, is_prefill):
    """V32_NO_ROPE_RAW (512 B/row, no scales) accessing the final slot s_kv - 1
    of an exact-sized allocation must skip scale loads (no OOB read) and match
    the independent FP32 reference across prefill and decode."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V32_NO_ROPE_RAW sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3301 + h_q + block_size)
    b = 1 if is_prefill else 4
    s_q = 40 if is_prefill else 1
    s_kv, topk = 256, 96
    sm_scale = RAW_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_v32_no_rope_raw(
        _make_logical_kv(
            (s_kv // block_size, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        )
    )
    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    indices[..., 0] = s_kv - 1
    attn_sink = torch.linspace(-1.5, 1.5, h_q, device=device, dtype=torch.float32)

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        attn_sink=attn_sink,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q, dequant_kv, indices, sm_scale, None, attn_sink, None, None, None
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("is_prefill", [False, True])
def test_flash_mla_v4_oversized_page_size_falls_back(is_prefill):
    """A power-of-2 page_block_size above the V4 upper limit (2^16 = 65,536)
    must bypass the V4 persistent/Split-K kernels and match the independent
    reference via the fallback path."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3401)
    block_size = 1 << 17  # 131,072 > 2^16 upper limit (~66 MiB cache)
    b, s_q, h_q, topk = (1, 16, 64, 32) if is_prefill else (2, 1, 64, 32)
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv = torch.zeros(
        (1, block_size, 1, V41_HEAD_BYTES), device=device, dtype=torch.uint8
    )
    packed_kv[..., V41_D_QK:] = 0x7F  # unit UE8M0 scale = 1.0
    active_slots = torch.tensor(
        [0, 17, 65535, 65536, block_size - 2, block_size - 1],
        device=device,
        dtype=torch.int32,
    )
    active_vals = (
        torch.randn((len(active_slots), V41_D_QK), device=device, dtype=torch.float32)
        .clamp(-2.0, 2.0)
        .to(torch.float8_e4m3fn)
    )
    packed_kv[0, active_slots, 0, :V41_D_QK] = active_vals.view(torch.uint8)
    slot_pick = torch.randint(0, len(active_slots), (b, s_q, topk), device=device)
    indices = active_slots[slot_pick].to(torch.int32)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    assert not any(
        "FlashMlaBf16DSplitKernel" in n
        or "FlashMlaBf16HSplitKernel" in n
        or "FlashMlaSplitK" in n
        for n in kernel_names
    ), kernel_names

    kv_active_f32 = active_vals.float()
    k_sel = kv_active_f32[slot_pick]
    scores = torch.einsum("bshd,bskd->bshk", q.float(), k_sel) * sm_scale
    ref_lse = torch.logsumexp(scores, dim=-1)
    weights = torch.exp(scores - ref_lse.unsqueeze(-1))
    ref_out = torch.einsum("bshk,bskd->bshd", weights, k_sel).to(torch.bfloat16)
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "h_q,b,s_q,block_size,extra_block_size,is_prefill",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["extra_mxfp4"],
)
def test_flash_mla_v4_extra_mxfp4_hsplit_and_splitk(
    h_q, b, s_q, block_size, extra_block_size, is_prefill
):
    """V4.1 MXFP8 main + V4.1 MXFP4 extra_kv routed through bf16_hsplit
    (WholeTok / IntraCore32) and bf16_splitk across h_q=64/128, power-of-2
    page sizes, padded outer block strides, and per-head attn_sink."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 MXFP4 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(3501 + h_q + s_q + extra_block_size)
    s_kv, topk, extra_topk = 256, 96, 160
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((s_kv // block_size, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(
        _make_logical_kv(
            (s_kv // extra_block_size, extra_block_size, 1, V41_D_QK), "v41", device
        )
    )
    # Add 16-byte aligned padding between MXFP4 pages to verify stride(0) indexing.
    nb_ex = packed_extra.shape[0]
    padded_ex = torch.zeros(
        (nb_ex, extra_block_size + 1, 1, V41_MXFP4_HEAD_BYTES),
        device=device,
        dtype=packed_extra.dtype,
    )
    padded_ex[:, :extra_block_size] = packed_extra
    extra_padded = padded_ex[:, :extra_block_size]
    assert extra_padded.stride(0) > extra_block_size * V41_MXFP4_HEAD_BYTES

    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        0, s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
    )
    indices[..., -1] = -1
    extra_indices[..., -1] = s_kv
    attn_sink = torch.linspace(-1.5, 2.0, h_q, device=device, dtype=torch.float32)

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            extra_k_cache=extra_padded,
            extra_indices_in_kvcache=extra_indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    if _v4_dispatch_enabled(is_prefill):
        assert any(
            "FlashMlaBf16DSplitKernel" in n
            or "FlashMlaBf16HSplitKernel" in n
            or "FlashMlaBf16HSplitNarrowKernel" in n
            or "FlashMlaSplitK1Kernel" in n
            for n in kernel_names
        ), kernel_names

    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        None,
        attn_sink,
        dequant_extra,
        extra_indices,
        None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "h_q,b,s_q,topk,block_size,raw512,is_prefill,with_extra",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["narrow_heads"],
)
def test_flash_mla_v4_narrow_heads_hsplit_and_splitk(
    h_q, b, s_q, topk, block_size, raw512, is_prefill, with_extra
):
    """Narrow-head h_q in {16, 32} V4.1 MXFP8 and V32_NO_ROPE_RAW decode &
    prefill routed through FlashMlaBf16HSplitNarrowKernel (unsplit and
    Split-K + FlashMlaSplitK2Kernel) with attn_sink and topk_length."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 narrow-head sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(4201 + h_q + b + s_q + int(raw512) + int(with_extra))
    sm_scale = V41_D_QK**-0.5
    s_kv = 1024
    num_blocks = s_kv // block_size

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.35
    if raw512:
        kv_fp8 = (
            torch.randn((s_kv, V41_D_QK), device=device, dtype=torch.float32) * 0.5
        ).to(torch.float8_e4m3fn)
        packed_kv = kv_fp8.view(torch.uint8).view(num_blocks, block_size, 1, 512)
        dequant_kv = kv_fp8.to(torch.bfloat16).view(num_blocks, block_size, 1, V41_D_QK)
    else:
        packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
            _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
        )

    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    indices[:, :, -1] = -1
    topk_length = torch.full((b,), topk, device=device, dtype=torch.int32)
    topk_length[0] = 0  # lonely query check
    attn_sink = torch.linspace(-1.0, 1.5, h_q, device=device, dtype=torch.float32)

    packed_extra = None
    extra_indices = None
    dequant_extra = None
    if with_extra:
        extra_s_kv, extra_topk = 512, 128
        packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v41(
            _make_logical_kv(
                (extra_s_kv // block_size, block_size, 1, V41_D_QK), "v41", device
            )
        )
        extra_indices = torch.randint(
            0, extra_s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
        )

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_k_cache=packed_extra,
            extra_indices_in_kvcache=extra_indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    if _v4_dispatch_enabled(is_prefill):
        assert any("FlashMlaBf16HSplitNarrowKernel" in n for n in kernel_names), (
            kernel_names
        )

    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra,
        extra_indices,
        None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "h_q,b,s_q,topk,block_size,is_prefill,with_extra",
    V4_EXTENDED_ACTIVE_SCOPE_PARAMS["fp8_v32"],
)
def test_flash_mla_v4_fp8_v32_hsplit_and_splitk(
    h_q, b, s_q, topk, block_size, is_prefill, with_extra
):
    """DeepSeek V3.2 fp8_ds_mla (656 B/token, d_qk=576, d_v=512) decode and
    prefill routed through bf16_hsplit + Split-K2 across h_q in {16,32,64,128},
    attn_sink, topk_length (incl. lonely query), and optional extra_kv."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 FP8 V3.2 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(6561 + h_q + b + s_q + int(is_prefill) + int(with_extra))
    sm_scale = V32_D_QK**-0.5
    s_kv = 1024
    num_blocks = s_kv // block_size

    q = torch.randn((b, s_q, h_q, V32_D_QK), device=device, dtype=torch.bfloat16) * 0.35
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v32(
        _make_logical_kv((num_blocks, block_size, 1, V32_D_QK), "v32", device)
    )
    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    indices[:, :, -1] = -1
    topk_length = torch.full((b,), topk, device=device, dtype=torch.int32)
    topk_length[0] = 0
    attn_sink = torch.linspace(-1.0, 1.5, h_q, device=device, dtype=torch.float32)

    packed_extra = None
    extra_indices = None
    dequant_extra = None
    if with_extra:
        extra_s_kv, extra_topk = 512, 128
        packed_extra, dequant_extra = _pack_sparse_fp8_kv_deepseek_v32(
            _make_logical_kv(
                (extra_s_kv // block_size, block_size, 1, V32_D_QK), "v32", device
            )
        )
        extra_indices = torch.randint(
            0, extra_s_kv, (b, s_q, extra_topk), device=device, dtype=torch.int32
        )

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            attn_sink=attn_sink,
            topk_length=topk_length,
            extra_k_cache=packed_extra,
            extra_indices_in_kvcache=extra_indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()
    kernel_names = [e.key for e in prof.key_averages()]
    if _v4_dispatch_enabled(is_prefill):
        assert any("FlashMlaBf16HSplit" in n for n in kernel_names), kernel_names

    ref_out, ref_lse = _reference_sparse_decode(
        q,
        dequant_kv,
        indices,
        sm_scale,
        topk_length,
        attn_sink,
        dequant_extra,
        extra_indices,
        None,
    )
    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _is_xe3p(), reason="Xe3P XPU required")
@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("is_prefill", [True, False])
@torch.inference_mode()
def test_flash_mla_v32_prefetch_graph_replay(is_prefill):
    """Exercise lookahead across single-tile rows, empty rows and a partial tail."""
    from deepklox import flash_mla_with_kvcache

    torch.manual_seed(1701)
    device = "xpu"
    rows, topk, pages, page_size = 256, 1025, 2048, 64
    scale = V32_D_QK**-0.5
    q = torch.randn((rows, 1, 64, V32_D_QK), device=device, dtype=torch.bfloat16) * 0.25
    kv, ref_kv = _pack_sparse_fp8_kv_deepseek_v32(
        _make_logical_kv((pages, page_size, 1, V32_D_QK), "v32", device)
    )
    indices = torch.randint(
        0, pages * page_size, (rows, 1, topk), device=device, dtype=torch.int32
    )
    lengths = torch.full((rows,), topk, device=device, dtype=torch.int32)

    def run():
        return flash_mla_with_kvcache(
            q,
            kv,
            None,
            None,
            D_V,
            softmax_scale=scale,
            is_fp8_kvcache=True,
            indices=indices,
            topk_length=lengths,
            is_prefill=is_prefill,
            return_softmax_lse=True,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run()
    torch.xpu.current_stream().wait_stream(side)
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph):
        out, lse = run()

    indices.copy_(indices.roll(1, dims=0))
    indices[..., 1::7] = -1
    indices[..., 0] = pages * page_size - 1
    lengths[::64] = torch.tensor([1, 0, 33, topk], device=device, dtype=torch.int32)
    graph.replay()
    check = [0, 64, 128, 192, rows - 1]
    ref_out, ref_lse = _reference_sparse_decode(
        q[check], ref_kv, indices[check], scale, lengths[check], None
    )
    torch.testing.assert_close(out[check], ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse[check], ref_lse, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize(
    "h_q,is_prefill", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["mxfp4_empty_extra"]
)
def test_flash_mla_v4_mxfp4_empty_extra_indices(h_q, is_prefill):
    """Supplying an MXFP4 extra_k_cache with zero-width extra_indices
    (extra_topk == 0) must succeed and match main-only attention."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4.1 MXFP4 sparse MLA needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(7101 + h_q + int(is_prefill))
    b, s_q, s_kv, block_size, topk = 4, 1, 256, 64, 96
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    packed_kv, _ = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((s_kv // block_size, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, _ = _pack_sparse_mxfp4_kv_deepseek_v41(
        _make_logical_kv((s_kv // block_size, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(0, s_kv, (b, s_q, topk), device=device, dtype=torch.int32)
    empty_extra_indices = torch.empty((b, s_q, 0), device=device, dtype=torch.int32)

    out_main, lse_main = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    out_ex0, lse_ex0 = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=empty_extra_indices,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    torch.testing.assert_close(lse_ex0, lse_main, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(out_ex0, out_main, atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("kind", V4_EXTENDED_ACTIVE_SCOPE_PARAMS["midbatch_h64"])
def test_flash_mla_v4_midbatch_h64_hsplit_splitk(kind):
    """Mid-batch h_q=64 (cores/4 < total_units <= cores/2, b=16 on 32 cores)
    routes d_qk=512 through 16-SG 3-slot H-split Split-K + Split-K2."""
    from deepklox import flash_mla_sparse_fwd, flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 mid-batch H-split Split-K needs an Xe3P device")
    device = "xpu"
    torch.manual_seed(7201 + hash(kind) % 1000)
    b, h_q, s_kv, block_size, topk = 16, 64, 512, 64, 256
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((b, 1, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.4
    indices = torch.randint(0, s_kv, (b, 1, topk), device=device, dtype=torch.int32)
    indices[:, :, -1] = -1

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        if kind == "bf16_512":
            kv = (
                torch.randn((s_kv, 1, V41_D_QK), device=device, dtype=torch.bfloat16)
                * 0.4
            )
            out, _, lse = flash_mla_sparse_fwd(
                q[:, 0], kv, indices, sm_scale, D_V, return_softmax_lse=True
            )
            out = out.unsqueeze(1)
            lse = lse.unsqueeze(1)
            ref_out, ref_lse = _reference_sparse_decode(
                q.float(), kv.float(), indices, sm_scale, None, None
            )
        else:
            fmt = "v32_no_rope_raw" if kind == "raw512" else "v41"
            packed_kv, dequant_kv = _pack_sparse_fp8_kv(
                _make_logical_kv(
                    (s_kv // block_size, block_size, 1, V41_D_QK), fmt, device
                ),
                fmt,
            )
            extra_kv = None
            dequant_extra = None
            extra_indices = None
            if kind == "mxfp4":
                extra_kv, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(
                    _make_logical_kv(
                        (s_kv // block_size, block_size, 1, V41_D_QK), "v41", device
                    )
                )
                extra_indices = torch.randint(
                    0, s_kv, (b, 1, topk), device=device, dtype=torch.int32
                )
                extra_indices[:, :, -1] = s_kv
            out, lse = flash_mla_with_kvcache(
                q,
                packed_kv,
                None,
                None,
                D_V,
                softmax_scale=sm_scale,
                is_fp8_kvcache=True,
                indices=indices,
                extra_k_cache=extra_kv,
                extra_indices_in_kvcache=extra_indices,
                return_softmax_lse=True,
                is_prefill=False,
            )
            ref_out, ref_lse = _reference_sparse_decode(
                q.float(),
                dequant_kv,
                indices,
                sm_scale,
                None,
                None,
                dequant_extra,
                extra_indices,
                None,
            )
        torch.xpu.synchronize()

    if _v4_dispatch_enabled(is_prefill=(kind == "bf16_512")):
        kernel_names = [e.key for e in prof.key_averages()]
        assert any("FlashMlaBf16HSplitNarrowKernel" in n for n in kernel_names), (
            kernel_names
        )
        assert any("FlashMlaSplitK2Kernel" in n for n in kernel_names), kernel_names

    torch.testing.assert_close(lse, ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("is_prefill", [False, True])
def test_flash_mla_v4_raw512_streaming_l2_bypass(is_prefill):
    """Streaming single-token V32_NO_ROPE_RAW decode (>= 2x LLC pool & read,
    64 B aligned) dispatches BypassL2=true with exact numerics, while the
    same shape with is_prefill=True keeps L2C (BypassL2=false)."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 RAW512 streaming L2 bypass test needs an Xe3P device")
    device = torch.device("xpu")
    torch.manual_seed(2026)

    b, h_q, block_size, topk = 64, 16, 256, 2048
    num_blocks = 512  # 131,072 rows x 512 B = 64 MiB (>= 2x 32 MiB L2)
    s_kv = num_blocks * block_size
    sm_scale = RAW_D_QK**-0.5

    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.25
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_v32_no_rope_raw(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        )
    )
    indices = torch.randint(0, s_kv, (b, 1, topk), device=device, dtype=torch.int32)
    indices[:, :, -1] = -1

    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]
    ) as prof:
        out, lse = flash_mla_with_kvcache(
            q,
            packed_kv,
            None,
            None,
            D_V,
            softmax_scale=sm_scale,
            is_fp8_kvcache=True,
            indices=indices,
            return_softmax_lse=True,
            is_prefill=is_prefill,
        )
        torch.xpu.synchronize()

    if _v4_dispatch_enabled(is_prefill=is_prefill):
        kernel_names = [e.key for e in prof.key_averages()]
        expected_suffix = ", false>" if is_prefill else ", true>"
        assert any(
            "FlashMlaBf16HSplitNarrowKernel" in n and expected_suffix in n
            for n in kernel_names
        ), kernel_names

    # Spot-check reference on a slice of batch rows to keep test memory bounded.
    ref_out, ref_lse = _reference_sparse_decode(
        q[:4].float(), dequant_kv, indices[:4], sm_scale, None, None
    )
    torch.testing.assert_close(lse[:4], ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out[:4], ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("is_prefill", [False, True])
@pytest.mark.parametrize("b", [16, 64])
def test_flash_mla_v4_narrow_ragged_topk_length_splitk(b, is_prefill):
    """Per-token topk_length clamping on narrow-head Split-K (including empty
    splits from length 0 / negative / 1 / 31 / 32 / 33 inside a wide 2051-key
    buffer) must match the reference without NaN or cross-split corruption."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 narrow-head sparse MLA needs an Xe3P device")
    device = torch.device("xpu")
    torch.manual_seed(2027 + b + int(is_prefill))

    h_q, block_size, num_blocks, topk = 16, 256, 32, 2051
    s_kv = num_blocks * block_size
    sm_scale = 1.0 / 16

    q = torch.randn((b, 1, h_q, RAW_D_QK), device=device, dtype=torch.bfloat16) * 0.25
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_v32_no_rope_raw(
        _make_logical_kv(
            (num_blocks, block_size, 1, RAW_D_QK), "v32_no_rope_raw", device
        )
    )
    indices = torch.randint(0, s_kv, (b, 1, topk), device=device, dtype=torch.int32)
    edge_lengths = [0, -5, 1, 31, 32, 33, 64, 512, 1024, 2051]
    topk_length = torch.tensor(
        (edge_lengths * ((b + len(edge_lengths) - 1) // len(edge_lengths)))[:b],
        device=device,
        dtype=torch.int32,
    )

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        topk_length=topk_length,
        return_softmax_lse=True,
        is_prefill=is_prefill,
    )
    n_check = len(edge_lengths)
    ref_out, ref_lse = _reference_sparse_decode(
        q[:n_check].float(),
        dequant_kv,
        indices[:n_check],
        sm_scale,
        topk_length[:n_check],
        None,
    )
    torch.testing.assert_close(lse[:n_check], ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out[:n_check], ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("s_q", [64, 96])
@pytest.mark.parametrize("tl_val,etl_val", [(100, 256), (100, 0), (0, 0), (32, 33)])
def test_flash_mla_v4_wide_h64_partial_lengths_mxfp4(s_q, tl_val, etl_val):
    """Wide H=64 V4.1 MXFP8 + MXFP4 prefill (WholeTok and IntraCore32) with
    partial/zero topk_length and extra_topk_length must clamp trailing tiles
    in lockstep and match the FP32 reference."""
    from deepklox import flash_mla_with_kvcache

    if not _is_xe3p():
        pytest.skip("V4 wide H=64 sparse prefill needs an Xe3P device")
    device = torch.device("xpu")
    torch.manual_seed(2028 + s_q + tl_val * 7 + etl_val)

    h_q, block_size, num_blocks = 64, 64, 16
    s_kv = num_blocks * block_size
    topk, extra_topk = 128, 512
    sm_scale = V41_D_QK**-0.5

    q = torch.randn((1, s_q, h_q, V41_D_QK), device=device, dtype=torch.bfloat16) * 0.25
    packed_kv, dequant_kv = _pack_sparse_fp8_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    packed_extra, dequant_extra = _pack_sparse_mxfp4_kv_deepseek_v41(
        _make_logical_kv((num_blocks, block_size, 1, V41_D_QK), "v41", device)
    )
    indices = torch.randint(0, s_kv, (1, s_q, topk), device=device, dtype=torch.int32)
    extra_indices = torch.randint(
        0, s_kv, (1, s_q, extra_topk), device=device, dtype=torch.int32
    )
    tl = torch.tensor([tl_val], device=device, dtype=torch.int32)
    etl = torch.tensor([etl_val], device=device, dtype=torch.int32)

    out, lse = flash_mla_with_kvcache(
        q,
        packed_kv,
        None,
        None,
        D_V,
        softmax_scale=sm_scale,
        is_fp8_kvcache=True,
        indices=indices,
        extra_k_cache=packed_extra,
        extra_indices_in_kvcache=extra_indices,
        topk_length=tl,
        extra_topk_length=etl,
        return_softmax_lse=True,
        is_prefill=True,
    )
    ref_out, ref_lse = _reference_sparse_decode(
        q[:, :8].float(),
        dequant_kv,
        indices[:, :8],
        sm_scale,
        tl,
        None,
        dequant_extra,
        extra_indices[:, :8],
        etl,
    )
    torch.testing.assert_close(lse[:, :8], ref_lse, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out[:, :8], ref_out, atol=2e-2, rtol=2e-2)
