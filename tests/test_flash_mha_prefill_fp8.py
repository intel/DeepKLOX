# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 full-FP8 chunk-prefill tests."""

from typing import Optional

import pytest
import torch

from deepklox.flash_attn_interface import _flash_attn_forward

from .mha_test_utils import (
    MHA_FP8_PREFILL_CI_SCOPE_PARAMS,
    MHA_FP8_PREFILL_FULL_SCOPE_PARAMS,
    WINDOW_SINK_IDS,
    fp8_attention_ref,
    is_xe3,
    skip_if_page_size_unsupported,
    skip_if_xe3_mha_unsupported,
)
from .utils import get_scope_params

ACTIVE_SCOPE_PARAMS = get_scope_params(
    MHA_FP8_PREFILL_FULL_SCOPE_PARAMS,
    MHA_FP8_PREFILL_CI_SCOPE_PARAMS,
)

pytestmark = pytest.mark.skipif(
    not is_xe3(),
    reason="FP8 MHA prefill tests are XE3-only.",
)


def _run_full_fp8_attention(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_causal: bool,
    query_len: int = 64,
    head_size: int = 128,
    num_query_heads: int = 1,
    num_kv_heads: int = 1,
    kv_len: int = 64,
    block_size: int = 128,
    num_blocks: int = 4,
    window_left: Optional[int] = None,
    use_sink: bool = False,
    per_token_per_head: bool = False,
    atol: float = 1.5e-1,
    rtol: float = 1.5e-1,
    output_mode: str = "provided",
    fast_exp: bool = False,
) -> torch.Tensor:
    """Run one full-FP8 chunk-prefill request and check its output."""
    skip_if_xe3_mha_unsupported(
        out_dtype=o_dtype,
        window_left=window_left,
        use_sink=use_sink,
        per_token_q_scale=per_token_per_head,
    )
    torch.set_default_device("xpu")
    torch.xpu.set_device("xpu:0")
    if not is_xe3():
        pytest.skip("Full fp8 attention is XE3-only.")
    torch.manual_seed(42)

    num_seqs = 1
    scale = head_size**-0.5
    base_dtype = torch.float16
    query = torch.randn(query_len, num_query_heads, head_size, dtype=base_dtype)
    key_cache = torch.randn(
        num_blocks, block_size, num_kv_heads, head_size, dtype=base_dtype
    )
    value_cache = torch.randn_like(key_cache)
    max_num_blocks_per_seq = (kv_len + block_size - 1) // block_size
    block_tables = torch.randint(
        0, num_blocks, (num_seqs, max_num_blocks_per_seq), dtype=torch.int32
    )

    q_descale_flat = (query.float().abs().amax(dim=-1) / 200).clamp(min=1e-6).float()
    if per_token_per_head:
        padded_seq = (query_len + 127) // 128 * 128
        q_descale = torch.zeros(
            num_seqs, num_query_heads, padded_seq, dtype=torch.float32
        )
        q_descale[0, :, :query_len] = q_descale_flat.t()
        q_fp8 = (query / q_descale_flat.unsqueeze(-1).to(base_dtype)).to(fp8_dtype)
    else:
        q_descale = (torch.abs(query).max() / 200).float()
        q_fp8 = (query / q_descale).to(fp8_dtype)
    k_descale = (torch.abs(key_cache).max() / 200).float()
    v_descale = (torch.abs(value_cache).max() / 200).float()
    k_fp8 = (key_cache / k_descale).to(fp8_dtype)
    v_fp8 = (value_cache / v_descale).to(fp8_dtype)
    out = (
        None
        if output_mode == "auto"
        else torch.empty(
            query_len,
            num_query_heads,
            head_size,
            dtype=torch.float16 if output_mode == "invalid" else o_dtype,
        )
    )

    window_size = (-1, -1) if window_left is None else (window_left, -1)
    s_aux = None
    if use_sink:
        s_aux = (torch.randn(num_query_heads) * 0.5).to(fp8_dtype)

    block_indices = block_tables[0].cpu().tolist()
    k_gathered = (
        k_fp8[block_indices].reshape(-1, num_kv_heads, head_size)[:kv_len].cpu()
    )
    v_gathered = (
        v_fp8[block_indices].reshape(-1, num_kv_heads, head_size)[:kv_len].cpu()
    )
    if per_token_per_head:
        ref_q = (q_fp8.cpu().float() * q_descale_flat.cpu().unsqueeze(-1)).unsqueeze(0)
    else:
        ref_q = (q_fp8.cpu().float() * q_descale.cpu()).unsqueeze(0)
    ref_k = (k_gathered.float() * k_descale.cpu()).unsqueeze(0)
    ref_v = (v_gathered.float() * v_descale.cpu()).unsqueeze(0)
    ref_output = fp8_attention_ref(
        ref_q,
        ref_k,
        ref_v,
        causal=is_causal,
        window_size=(window_left, None),
        learnable_sink=(s_aux.cpu().float() if s_aux is not None else None),
        intermediate_dtype=fp8_dtype,
    )[0]

    output, _, _, _ = _flash_attn_forward(
        q_fp8.unsqueeze(0),
        k_fp8,
        v_fp8,
        out_=out.unsqueeze(0) if out is not None else None,
        page_table=block_tables,
        max_seqlen_q=query_len,
        max_seqlen_k=kv_len,
        softmax_scale=scale,
        causal=is_causal,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        sinks=s_aux,
        fast_exp=fast_exp,
    )

    assert output.dtype == o_dtype
    if out is not None:
        assert output.data_ptr() == out.data_ptr()
    torch.testing.assert_close(
        output[0].float().cpu(), ref_output.float().cpu(), atol=atol, rtol=rtol
    )
    torch.xpu.empty_cache()
    return output


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("output_mode", ["auto", "provided", "invalid"])
@torch.inference_mode()
def test_chunk_prefill_fp8_output_buffer(
    fp8_dtype: torch.dtype, output_mode: str
) -> None:
    kwargs = dict(
        fp8_dtype=fp8_dtype,
        o_dtype=torch.bfloat16,
        is_causal=True,
        query_len=17,
        kv_len=257,
        num_query_heads=4,
        num_kv_heads=2,
        block_size=256,
        output_mode=output_mode,
    )
    if output_mode == "invalid":
        with pytest.raises(RuntimeError, match="writes bfloat16 output"):
            _run_full_fp8_attention(**kwargs)
    else:
        _run_full_fp8_attention(**kwargs)


@pytest.mark.parametrize("fp8_dtype", [torch.float8_e4m3fn, torch.float8_e5m2],
                         ids=lambda x: str(x).split(".")[-1])
@torch.inference_mode()
def test_chunk_prefill_fp8_fast_exp(fp8_dtype: torch.dtype) -> None:
    kwargs = dict(
        fp8_dtype=fp8_dtype,
        o_dtype=torch.bfloat16,
        is_causal=True,
        query_len=256,
        kv_len=256,
        atol=2.0e-1,
        rtol=2.0e-1,
    )
    out_native = _run_full_fp8_attention(fast_exp=False, **kwargs)
    out_fast = _run_full_fp8_attention(fast_exp=True, **kwargs)
    assert not torch.equal(
        out_native.view(torch.uint8), out_fast.view(torch.uint8)
    ), "fast_exp=True is bit-identical to False; approximation not applied"

@pytest.mark.parametrize(
    "fp8_dtype", ACTIVE_SCOPE_PARAMS["fp8_dtype"], ids=lambda x: str(x).split(".")[-1]
)
@pytest.mark.parametrize(
    "o_dtype", ACTIVE_SCOPE_PARAMS["o_dtype"], ids=lambda x: str(x).split(".")[-1]
)
@pytest.mark.parametrize("is_causal", ACTIVE_SCOPE_PARAMS["is_causal"])
@pytest.mark.parametrize(
    "window_left,use_sink",
    ACTIVE_SCOPE_PARAMS["window_left,use_sink"],
    ids=WINDOW_SINK_IDS[: len(ACTIVE_SCOPE_PARAMS["window_left,use_sink"])],
)
@pytest.mark.parametrize("block_size", ACTIVE_SCOPE_PARAMS["block_size"])
@torch.inference_mode()
def test_chunk_prefill_full_fp8(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_causal: bool,
    window_left: Optional[int],
    use_sink: bool,
    block_size: int,
) -> None:
    with skip_if_page_size_unsupported():
        _run_full_fp8_attention(
            fp8_dtype=fp8_dtype,
            o_dtype=o_dtype,
            is_causal=is_causal,
            block_size=block_size,
            window_left=window_left,
            use_sink=use_sink,
        )


@torch.inference_mode()
def test_chunk_prefill_full_fp8_rejects_page16() -> None:
    with pytest.raises(
        RuntimeError, match=r"Invalid page_size 16: must be \d+ times a power of two"
    ):
        _run_full_fp8_attention(
            fp8_dtype=torch.float8_e4m3fn,
            o_dtype=torch.bfloat16,
            is_causal=False,
            block_size=16,
        )


@pytest.mark.parametrize(
    "fp8_dtype", ACTIVE_SCOPE_PARAMS["fp8_dtype"], ids=lambda x: str(x).split(".")[-1]
)
@pytest.mark.parametrize(
    "o_dtype", ACTIVE_SCOPE_PARAMS["o_dtype"], ids=lambda x: str(x).split(".")[-1]
)
@pytest.mark.parametrize("is_causal", ACTIVE_SCOPE_PARAMS["is_causal"])
@pytest.mark.parametrize("block_size", ACTIVE_SCOPE_PARAMS["block_size"])
@torch.inference_mode()
def test_chunk_prefill_fp8_pertoken_perhead(
    fp8_dtype: torch.dtype,
    o_dtype: torch.dtype,
    is_causal: bool,
    block_size: int,
) -> None:
    _run_full_fp8_attention(
        fp8_dtype=fp8_dtype,
        o_dtype=o_dtype,
        is_causal=is_causal,
        block_size=block_size,
        num_query_heads=2,
        per_token_per_head=True,
    )


if __name__ == "__main__":
    test_chunk_prefill_fp8_pertoken_perhead(
        torch.float8_e4m3fn, torch.float16, False, 64
    )
