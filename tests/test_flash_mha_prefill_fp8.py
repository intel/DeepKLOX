# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3 full-FP8 chunk-prefill tests."""

import math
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


def _check_peak_weights(
    fp8_dtype: torch.dtype,
    queries: int,
    keys: int,
    heads: int,
    dot: int,
    causal: bool,
    fast_exp: bool,
    subsequent_tile_dot: int = 0,
    peak_keys: int = 1,
) -> None:
    """Q rows of ones score `dot` on the peak keys (`subsequent_tile_dot` on the first key of
    every later 64-key tile); V column 0 marks the other keys, columns >= 2 the scored ones.
    The output must give their exact softmax weight (abs error <= 0.01). Head 0 is all
    active, other heads one row in 16 (the rest attend uniformly)."""
    head_dim, keys_per_tile, rows_per_half = 128, 64, 16
    scale = 1.0 / math.sqrt(head_dim)
    rows = torch.arange(queries)
    active = torch.ones(queries, heads, dtype=torch.bool)
    sub_row = rows // rows_per_half % rows_per_half
    active[:, 1:] = (rows % rows_per_half == sub_row)[:, None]
    q = (
        active.float()[..., None]
        .expand(queries, heads, head_dim)
        .contiguous()
        .to(fp8_dtype)
        .unsqueeze(0)
        .to("xpu")
    )
    unit = torch.ones((), dtype=torch.float32, device="xpu")
    key_rows = torch.arange(keys)
    cols = torch.arange(head_dim)

    for peak in (0, keys - peak_keys):
        if peak != 0 and (causal or subsequent_tile_dot):
            continue
        score = torch.zeros(keys, dtype=torch.int64)
        score[key_rows % keys_per_tile == 0] = subsequent_tile_dot
        score[(key_rows >= peak) & (key_rows < peak + peak_keys)] = dot
        k = (cols[None, :] < (score // 2)[:, None]).float() * 2.0
        v = (score != 0).float()[:, None].expand(keys, head_dim).clone()
        v[:, 0] = (score == 0).float()
        v[:, 1] = 1.0
        k, v = (x.to(fp8_dtype).view(1, keys, 1, head_dim).to("xpu") for x in (k, v))

        out, _, _, _ = _flash_attn_forward(
            q,
            k,
            v,
            max_seqlen_q=queries,
            max_seqlen_k=keys,
            softmax_scale=scale,
            causal=causal,
            q_descale=unit,
            k_descale=unit,
            v_descale=unit,
            fast_exp=fast_exp,
        )

        visible = torch.full((queries,), keys)
        if causal:
            visible = keys - queries + rows + 1
        visible = visible.double()
        repeated = (
            torch.div(visible - 1, keys_per_tile, rounding_mode="floor")
            if subsequent_tile_dot
            else torch.zeros(queries, dtype=torch.float64)
        )
        background = visible - peak_keys - repeated
        peaks = peak_keys * math.exp(dot * scale) + repeated * math.exp(
            subsequent_tile_dot * scale
        )
        peak_weight = torch.where(
            active,
            (peaks / (peaks + background))[:, None],
            ((peak_keys + repeated) / visible)[:, None],
        )
        expected = peak_weight[..., None].expand(queries, heads, head_dim).clone()
        expected[..., 0] = 1.0 - peak_weight
        expected[..., 1] = 1.0
        torch.testing.assert_close(
            out[0].double().cpu(),
            expected.cpu(),
            atol=0.01,
            rtol=0.0,
            msg=lambda m: f"peak={peak}: {m}",
        )
    torch.xpu.empty_cache()


# (fp8_dtype, queries, keys, heads, dot, causal, fast_exp, subsequent_tile_dot, peak_keys).
# 512 queries run the Q16xK64 FP8 mainloop, 32768 queries x 2 heads the monolithic prefill.
_E4M3, _E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
PEAK_WEIGHT_CASES = {
    "q16_small_probabilities-e4m3": (_E4M3, 512, 4096, 1, 80, True, False, 0, 1),
    "q16_small_probabilities-64k": (_E4M3, 512, 65536, 1, 144, True, False, 0, 1),
    "q16_small_probabilities-e5m2": (_E5M2, 512, 4096, 1, 80, True, False, 0, 1),
    "mono_key_permutation": (_E4M3, 32768, 32768, 2, 96, False, False, 0, 1),
    "mono_key_permutation-fast": (_E4M3, 32768, 32768, 2, 96, False, True, 0, 1),
    "mono_masked_first_tile": (_E4M3, 32768, 32768, 2, 10, True, True, 0, 1),
    "repeated_tile_peaks-q16": (_E4M3, 512, 65536, 1, 126, True, False, 80, 1),
    "repeated_tile_peaks-mono": (_E4M3, 32768, 32768, 2, 126, False, False, 80, 1),
    "repeated_tile_peaks-fast56": (_E4M3, 32768, 32768, 2, 102, False, True, 56, 1),
    "repeated_tile_peaks-fast88": (_E4M3, 32768, 32768, 2, 134, False, True, 88, 1),
    "dense_peak_tile": (_E4M3, 32768, 32768, 2, 96, False, False, 0, 64),
    "dense_peak_tile-fast": (_E4M3, 32768, 32768, 2, 96, False, True, 0, 64),
}


@pytest.mark.parametrize(
    "case", list(PEAK_WEIGHT_CASES.values()), ids=list(PEAK_WEIGHT_CASES)
)
@torch.inference_mode()
def test_prefill_fp8_peak_weights(case) -> None:
    with torch.device("cpu"):
        _check_peak_weights(*case)


@torch.inference_mode()
def test_prefill_fp8_mono_extreme_negative_logits() -> None:
    with torch.device("cpu"):
        queries, keys, heads, head_dim = 4096, 4096, 16, 128
        q = torch.full((1, queries, heads, head_dim), -1.0, dtype=torch.float32).to(_E4M3).to("xpu")
        k = torch.full((1, keys, 1, head_dim), 1.0, dtype=torch.float32).to(_E4M3).to("xpu")
        v = torch.full((1, keys, 1, head_dim), 1.0, dtype=torch.float32).to(_E4M3).to("xpu")
        big = torch.tensor(2.0**50, dtype=torch.float32, device="xpu")
        unit = torch.ones((), dtype=torch.float32, device="xpu")
        out, _, _, _ = _flash_attn_forward(
            q,
            k,
            v,
            max_seqlen_q=queries,
            max_seqlen_k=keys,
            softmax_scale=head_dim**-0.5,
            causal=True,
            q_descale=big,
            k_descale=big,
            v_descale=unit,
            fast_exp=False,
        )
        torch.testing.assert_close(
            out[0, 0].float().cpu(),
            torch.ones(heads, head_dim, dtype=torch.float32),
            atol=1e-2,
            rtol=0.0,
        )
    torch.xpu.empty_cache()


@torch.inference_mode()
def test_prefill_fp8_requires_descales() -> None:
    q = torch.ones((1, 64, 4, 128), dtype=torch.float32, device="xpu").to(_E4M3)
    k = torch.ones((1, 64, 1, 128), dtype=torch.float32, device="xpu").to(_E4M3)
    v = torch.ones((1, 64, 1, 128), dtype=torch.float32, device="xpu").to(_E4M3)
    with pytest.raises(RuntimeError, match="descale"):
        _flash_attn_forward(
            q,
            k,
            v,
            max_seqlen_q=64,
            max_seqlen_k=64,
            softmax_scale=128**-0.5,
            causal=True,
        )
    torch.xpu.empty_cache()


if __name__ == "__main__":
    test_chunk_prefill_fp8_pertoken_perhead(
        torch.float8_e4m3fn, torch.float16, False, 64
    )
