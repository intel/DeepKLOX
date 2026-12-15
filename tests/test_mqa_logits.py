# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import torch
import random
import pytest

from .utils import get_scope_params, get_test_scope


CI_TEST_FP8_MQA_LOGITS_XPU_PARAMS = {
    "seq_len_qkv": [(24, 24), (512, 1024),(6, 16500)],
    "disable_cp": [True],
}

CI_TEST_FP8_PAGED_MQA_LOGITS_XPU_PARAMS = {
    "bs_nextn": [(1, 1), (1, 2)],
    "avg_kv, max_model_len": [(64, 128)],
    "blocksize": [64],
    "clean_logits": [True, False],
    "heads": [32, 64],
    "block_layout": ["shuffled"],
}

CI_TEST_FP4_PAGED_MQA_LOGITS_XPU_PARAMS = {
    "is_fp4, paged_shape": [
        (True, (1, 1, 64, 64, 1)),
    ],
    "blocksize": [64],
    "clean_logits": [False],
}

CI_TEST_FP4_MQA_LOGITS_XPU_PARAMS = {
    "seq_len_qkv, disable_cp": [
        ((24, 24), True),
    ],
}

CI_SCOPE_PARAMS = {
    "test_fp8_mqa_logits_xpu": CI_TEST_FP8_MQA_LOGITS_XPU_PARAMS,
    "test_fp8_paged_mqa_logits_xpu": CI_TEST_FP8_PAGED_MQA_LOGITS_XPU_PARAMS,
    "test_fp4_paged_mqa_logits_xpu": CI_TEST_FP4_PAGED_MQA_LOGITS_XPU_PARAMS,
    "test_fp4_mqa_logits_xpu": CI_TEST_FP4_MQA_LOGITS_XPU_PARAMS,
    "test_fp8_paged_mqa_logits_small_heads": {
        "batch_size, context_len, next_n": [
            pytest.param(1, 256, 1, id="decode"),
            pytest.param(2, 256, 2, id="prefill"),
        ],
        "repeats": 3,
    },
    "test_fp4_mqa_logits_small_heads": {
        "seq_len, seq_len_kv": [(1, 1), (7, 129), (24, 1025), (257, 4097)],
    },
    "test_fp4_paged_mqa_logits_small_heads": {
        "batch_size, next_n, avg_kv, max_model_len": [
            (1, 1, 1, 64),
            (1, 1, 200, 256),
            (1, 4, 1000, 1024),
            (3, 2, 777, 1024),
        ],
    },
}

DEVICES = ["xpu:0"]
FP8_PAGED_MQA_BS_NEXTN = [(4, 1), (4, 2), (2, 2)]
FP8_PAGED_MQA_CONTEXT_CASES = [(2048, 4096)]


@pytest.mark.skipif(get_test_scope() == "ci", reason="Skipped in CI to save time")
@pytest.mark.parametrize("num_blocks", [1, 256, 257])
def test_benchmark_paged_fp4_chunked_quantization(num_blocks):
    """Chunked preparation must preserve every packed value and scale byte."""
    import importlib.util
    from pathlib import Path

    # benchmarks is a source directory, not an installed package. Resolve it
    # relative to this test instead of depending on cwd or sys.path entries.
    benchmark_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_mqa_logits.py"
    )
    spec = importlib.util.spec_from_file_location("_mqa_logits_benchmark_test", benchmark_path)
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    benchmark_cast = benchmark._cast_to_bdpas_mxfp4
    benchmark_cache_cast = benchmark.kv_cache_cast_to_mxfp4

    generator = torch.Generator().manual_seed(20260909)
    block_size, dim = 64, 128
    x = torch.randn(
        num_blocks, block_size, 1, dim,
        dtype=torch.bfloat16, device="cpu", generator=generator,
    )
    packed, scales = benchmark_cast(x)
    expected = torch.cat(
        (packed.reshape(num_blocks, -1), scales.reshape(num_blocks, -1)), dim=1
    ).view(num_blocks, block_size, 1, dim // 2 + dim // 32)
    actual = benchmark_cache_cast(x)
    assert actual.dtype == torch.uint8
    assert actual.is_contiguous()
    assert torch.equal(actual, expected)


def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp8[:, : block_size * head_dim] = x_scaled.view(
        num_blocks, block_size * head_dim
    ).view(dtype=torch.uint8)
    x_fp8[:, block_size * head_dim :] = sf.view(num_blocks, block_size).view(
        dtype=torch.uint8
    )
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)


@pytest.mark.parametrize("block_size", [64, 128])
def test_hc_ple_mqa_benchmark_fp8_cache_layout(block_size):
    """The benchmark must use the same per-page values/scales layout as the API."""
    import importlib.util
    from pathlib import Path

    benchmark_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "benchmark_hc_ple_mqa.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_hc_ple_mqa_benchmark", benchmark_path
    )
    assert spec is not None and spec.loader is not None
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    source = torch.randn(
        2,
        block_size,
        1,
        128,
        dtype=torch.bfloat16,
        generator=torch.Generator().manual_seed(20261012),
    )
    actual = benchmark.pack_fp8_cache(source)
    expected = kv_cache_cast_to_fp8(source)
    assert actual.is_contiguous()
    assert actual.dtype == torch.uint8
    assert torch.equal(actual, expected)


def kv_cache_cast_to_mxfp4(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    packed, scale_bytes = _cast_to_bdpas_mxfp4(x)
    num_blocks, block_size, num_heads, packed_dim = packed.shape
    assert num_heads == 1
    scale_groups = scale_bytes.size(-1)

    fused = torch.empty(
        (num_blocks, block_size * (packed_dim + scale_groups)),
        device=x.device,
        dtype=torch.uint8,
    )
    fused[:, : block_size * packed_dim] = packed.view(
        num_blocks, block_size * packed_dim
    )
    fused[:, block_size * packed_dim :] = scale_bytes.view(
        num_blocks, block_size * scale_groups
    )
    fused = fused.view(num_blocks, block_size, num_heads, packed_dim + scale_groups)
    return packed, scale_bytes, fused


def _pack_scale_bytes_to_int32(scale_bytes: torch.Tensor) -> torch.Tensor:
    return scale_bytes.contiguous().view(torch.int32).squeeze(-1).contiguous()


def cdiv(a: int, b: int) -> int:
    return -(a // -b)


def calc_diff(x: torch.Tensor, y: torch.Tensor):
    x, y = x.double(), y.double()
    denominator = (x * x + y * y).sum()
    if denominator == 0:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    sim = 2 * (x * y).sum() / denominator
    return 1 - sim


def _ceil_to_ue8m0(x: torch.Tensor):
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def per_custom_dims_cast_to_fp8(
    x: torch.Tensor, dims: tuple, use_ue8m0: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    excluded_dims = tuple([i for i in range(x.dim()) if i not in set(dims)])
    x_amax = x.abs().float().amax(dim=excluded_dims, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    sf = _ceil_to_ue8m0(sf) if use_ue8m0 else sf
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
    return x_scaled, sf.squeeze()


def _quantize_to_fp4_e2m1(x: torch.Tensor) -> torch.Tensor:
    ax = x.abs().clamp_max(6.0)
    boundaries = torch.tensor(
        [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
        device=x.device,
        dtype=ax.dtype,
    )
    idx = torch.bucketize(ax, boundaries)
    code = idx.to(torch.uint8)
    sign = (x < 0) & (idx != 0)
    code = code | (sign.to(torch.uint8) << 3)
    return code.view(torch.int8)


def per_token_cast_to_fp4(
    x: torch.Tensor,
    gran_k: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    assert n % 2 == 0
    padded_n = ((n + gran_k - 1) // gran_k) * gran_k
    x_padded = torch.zeros((m, padded_n), dtype=x.dtype, device=x.device)
    x_padded[:, :n] = x
    x_view = x_padded.view(m, -1, gran_k)
    x_amax = x_view.abs().float().amax(dim=2).clamp_min(1e-4)
    sf = x_amax / 6.0
    sf = _ceil_to_ue8m0(sf)
    x_scaled = x_view * (1.0 / sf.unsqueeze(2))

    codes = _quantize_to_fp4_e2m1(x_scaled).view(m, padded_n)
    codes2 = codes.view(m, padded_n // 2, 2)
    packed = (codes2[:, :, 0] & 0x0F) | ((codes2[:, :, 1] & 0x0F) << 4)
    sf_packed = (sf.view(torch.int32) >> 23).to(torch.int32)
    return packed[:, : n // 2].contiguous(), sf_packed.contiguous()


def _generate_cp_test_data(seq_len: int, seq_len_kv: int, device):
    assert seq_len_kv % seq_len == 0 and seq_len % 2 == 0
    chunk_size = seq_len // 2
    cp_size = seq_len_kv // seq_len
    cp_id = cp_size // 3
    ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
    ke = torch.zeros(seq_len, dtype=torch.int32, device=device)
    for i in range(chunk_size):
        ke[i] = cp_id * chunk_size + i
        ke[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i
    return ks, ke


def _pytorch_mqa_logits(
    q: torch.Tensor,
    kv: torch.Tensor,
    scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    seq_len_kv = kv.shape[0]
    k = kv.to(torch.bfloat16)
    q = q.to(torch.bfloat16)

    mask_lo = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=q.device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    logits = logits.masked_fill(~mask, float("-inf"))
    return logits


def fp8_paged_mqa_logits_torch(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
):
    fp8_dtype = torch.float8_e4m3fn
    batch_size, next_n, _, dim = q.size()
    num_blocks, block_size, _, _ = kv_cache.size()

    kv_cache = kv_cache.view(num_blocks, -1)
    kv_cache_value = kv_cache[:, : block_size * dim].view(num_blocks, block_size, 1, dim)
    kv_cache_scale = kv_cache[:, block_size * dim :].view(num_blocks, block_size, 1, 4).view(torch.float32)

    q = q.float()
    kv_cache_value = kv_cache_value.view(fp8_dtype).float() * kv_cache_scale

    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    context_lens = context_lens.tolist()
    for i in range(batch_size):
        context_len = context_lens[i]
        q_offsets = torch.arange(context_len - next_n, context_len, device=q.device)
        weight_slice = (
            weights[i * next_n : (i + 1) * next_n, :].transpose(0, 1).contiguous()
        )
        for block_rk in range(cdiv(context_len, block_size)):
            block_idx = block_tables[i][block_rk]
            qx, kx = q[i], kv_cache_value[block_idx]
            k_offsets = torch.arange(
                block_rk * block_size, (block_rk + 1) * block_size, device=q.device
            )
            mask = (k_offsets[None, :] < context_len) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            s = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            logits[
                i * next_n : (i + 1) * next_n,
                block_rk * block_size : (block_rk + 1) * block_size,
            ] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float("-inf"))
    return logits


def enumerate_paged_mqa_logits():
    paged_shapes = [
        (1, 1, 64, 64, 1),
        (1, 1, 128, 128, 4),
        (1, 2, 128, 128, 16),
        (1, 2, 256, 512, 64),
        (2, 2, 1024, 1024, 64),
        (1, 4, 1024, 1024, 128),
    ]

    for paged_shape in paged_shapes:
        batch_size, next_n, avg_kv, max_model_len, num_blocks = paged_shape
        for is_fp4 in (False, True):
            kernel = "fp4" if is_fp4 else "fp8"
            yield pytest.param(
                is_fp4,
                paged_shape,
                id=(
                    f"{kernel}-"
                    f"bs{batch_size}-n{next_n}-kv{avg_kv}-max{max_model_len}-blk{num_blocks}"
                ),
            )


def enumerate_mqa_logits():
    seq_shapes = [
        (24, 24),
        (64, 128),
        (512, 1024),
        (1024, 1024),
    ]

    for seq_shape in seq_shapes:
        seq_len, seq_len_kv = seq_shape
        for disable_cp in (True, False):
            cp_tag = "nocp" if disable_cp else "cp"
            yield pytest.param(
                seq_shape,
                disable_cp,
                id=f"fp4-q{seq_len}-kv{seq_len_kv}-{cp_tag}",
            )


def _fp4_paged_case_id(param):
    if hasattr(param, "values"):
        param = param.values
    is_fp4, paged_shape = param
    batch_size, next_n, avg_kv, max_model_len, num_blocks = paged_shape
    kernel = "fp4" if is_fp4 else "fp8"
    return (
        f"{kernel}-"
        f"bs{batch_size}-n{next_n}-kv{avg_kv}-max{max_model_len}-blk{num_blocks}"
    )


def _fp4_mqa_case_id(param):
    if hasattr(param, "values"):
        param = param.values
    seq_len_qkv, disable_cp = param
    seq_len, seq_len_kv = seq_len_qkv
    cp_tag = "nocp" if disable_cp else "cp"
    return f"fp4-q{seq_len}-kv{seq_len_kv}-{cp_tag}"


FULL_SCOPE_PARAMS = {
    "test_fp8_paged_mqa_logits_small_heads": {
        "batch_size, context_len, next_n": [
            pytest.param(1, 32768, 1, id="long-decode"),
            pytest.param(8, 8192, 1, id="batched-decode"),
            pytest.param(4, 4096, 4, id="prefill"),
        ],
        "repeats": 10,
        "device": DEVICES,
    },
    "test_fp8_mqa_logits_xpu": {
        # The last three split the KV range across work-groups (few queries,
        # long KV); (385, 9000) also takes the two-token H32 kernel.
        "seq_len_qkv": [(512, 1024), (24, 24), (385, 1540), (1022, 4088),
                        (1, 8192), (6, 16500), (385, 9000)],
        "disable_cp": [True, False],
        "device": DEVICES,
    },
    "test_fp8_paged_mqa_logits_xpu": {
        "bs_nextn": [(4, 1), (4, 2), (2, 2), (2, 3)],
        "avg_kv, max_model_len": [(2048, 4096), (16384, 20480), (40960, 49152)],
        "blocksize": [64, 128],
        "clean_logits": [True, False],
        "heads": [32, 64],
        "block_layout": ["shuffled", "contiguous"],
        "device": DEVICES,
    },
    "test_fp4_paged_mqa_logits_xpu": {
        "is_fp4, paged_shape": [
            param for param in enumerate_paged_mqa_logits() if param.values[0] is True
        ],
        "blocksize": [64, 128],
        "clean_logits": [True, False],
        "device": DEVICES,
    },
    "test_get_paged_mqa_logits_metadata_fake": {
        "device": DEVICES,
    },
    "test_fp4_mqa_logits_xpu": {
        "seq_len_qkv, disable_cp": list(enumerate_mqa_logits()),
        "device": DEVICES,
    },
    # Few heads per card (e.g. a 32-head indexer TP-sharded 8 ways -> 4 heads).
    "test_fp4_mqa_logits_small_heads": {
        # causal, end-aligned like the indexer prefill
        "seq_len, seq_len_kv": [
            (1, 1),
            (20, 128),
            (7, 129),
            (24, 1025),
            (257, 4097),
            (2048, 4096),
            (2458, 8192),
        ],
    },
    "test_fp4_paged_mqa_logits_small_heads": {
        "batch_size, next_n, avg_kv, max_model_len": [
            (1, 1, 1, 64),
            (1, 1, 200, 256),
            (1, 4, 1000, 1024),
            (3, 2, 777, 1024),
            (8, 1, 4096, 4096),
            (8, 4, 4100, 8192),
            (2, 4, 16384, 16384),
        ],
    },
}

FP8_MQA_LOGITS_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp8_mqa_logits_xpu",
)
FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp8_paged_mqa_logits_xpu",
)
SMALL_HEAD_MQA_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp8_paged_mqa_logits_small_heads",
)
FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp4_paged_mqa_logits_xpu",
)
PAGED_MQA_METADATA_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_get_paged_mqa_logits_metadata_fake",
)
FP4_MQA_LOGITS_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp4_mqa_logits_xpu",
)
FP4_SMALL_HEAD_MQA_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp4_mqa_logits_small_heads",
)
FP4_SMALL_HEAD_PAGED_MQA_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_fp4_paged_mqa_logits_small_heads",
)


@pytest.mark.parametrize("seq_len_qkv", FP8_MQA_LOGITS_SCOPE_PARAMS["seq_len_qkv"])
@pytest.mark.parametrize("disable_cp", FP8_MQA_LOGITS_SCOPE_PARAMS["disable_cp"])
@pytest.mark.parametrize("num_heads", [32, 64])
@pytest.mark.parametrize("device", FP8_MQA_LOGITS_SCOPE_PARAMS["device"])
def test_fp8_mqa_logits_xpu(seq_len_qkv, disable_cp, num_heads, device):
    from deepklox.mqa_logits_interface import fp8_fp4_mqa_logits

    torch.manual_seed(0)
    random.seed(0)
    head_dim = 128

    seq_len, seq_len_kv = seq_len_qkv
    if not disable_cp and seq_len % 2 != 0:
        pytest.skip("CP test data requires an even seq_len")

    q = torch.randn(
        seq_len,
        num_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    kv = torch.randn(
        seq_len_kv, head_dim, device=device, dtype=torch.bfloat16
    )
    weights = torch.randn(
        seq_len, num_heads, device=device, dtype=torch.float32
    )

    if disable_cp:
        ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
        ke = torch.arange(seq_len, dtype=torch.int32, device=device) + (
            seq_len_kv - seq_len
        )
    else:
        ks, ke = _generate_cp_test_data(seq_len, seq_len_kv, device=device)

    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8, kv_scales = per_custom_dims_cast_to_fp8(kv, (0,), False)

    ref_logits = _pytorch_mqa_logits(
        q=q_fp8,
        kv=kv_fp8,
        scale=kv_scales,
        weights=weights,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )
    logits = fp8_fp4_mqa_logits(
        q=(q_fp8, None),
        kv=(kv_fp8, kv_scales),
        weights=weights,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )

    ref_neginf_mask = ref_logits == float("-inf")
    neginf_mask = logits == float("-inf")
    assert torch.equal(neginf_mask, ref_neginf_mask)

    ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
    logits = logits.masked_fill(neginf_mask, 0)
    diff = calc_diff(logits, ref_logits)
    assert diff < 1e-3, f"{diff=}"


@pytest.mark.parametrize("bs_nextn", FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["bs_nextn"])
@pytest.mark.parametrize(
    ("avg_kv", "max_model_len"),
    FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["avg_kv, max_model_len"],
    ids=[
        f"avgkv{avg_kv}-max{max_model_len}"
        for avg_kv, max_model_len in FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["avg_kv, max_model_len"]
    ],
)
@pytest.mark.parametrize(
    "blocksize",
    FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["blocksize"],
    ids=[f"blk{b}" for b in FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["blocksize"]],
)
@pytest.mark.parametrize("device", FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["device"])
@pytest.mark.parametrize("clean_logits", FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["clean_logits"])
@pytest.mark.parametrize("heads", FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["heads"])
@pytest.mark.parametrize("block_layout", FP8_PAGED_MQA_LOGITS_SCOPE_PARAMS["block_layout"])
def test_fp8_paged_mqa_logits_xpu(
    bs_nextn, avg_kv, max_model_len, blocksize, device, clean_logits, heads, block_layout
):
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    torch.manual_seed(0)
    random.seed(0)

    batch_size, next_n = bs_nextn

    for heads, index_dim in [(heads, 128)]:
        num_blocks = batch_size * cdiv(max_model_len, blocksize)

        q = torch.randn(
            (batch_size, next_n, heads, index_dim),
            device=device,
            dtype=torch.bfloat16,
        )
        kv_cache = torch.randn(
            (num_blocks, blocksize, 1, index_dim),
            device=device,
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, heads),
            device=device,
            dtype=torch.float32,
        )

        context_lens = (
            torch.randint(int(0.8 * avg_kv), int(1.2 * avg_kv), (batch_size,))
            .xpu()
            .to(torch.int32)
        )
        max_block_len = (
            (context_lens.max().item() + blocksize - 1) // blocksize * blocksize
        )
        block_tables = torch.zeros(
            (batch_size, max_block_len),
            device=device,
            dtype=torch.int32,
        )

        counter = 0
        block_idx_pool = list(range(num_blocks))
        if block_layout == "shuffled":
            random.shuffle(block_idx_pool)
        for i in range(batch_size):
            ctx_len = int(context_lens[i].item())
            for j in range((ctx_len + blocksize - 1) // blocksize):
                block_tables[i][j] = block_idx_pool[counter]
                counter += 1

        q_fp8 = q.to(torch.float8_e4m3fn)
        kv_cache_fp8 = kv_cache_cast_to_fp8(kv_cache)
        num_sms = 16
        schedule_metadata = get_paged_mqa_logits_metadata(
            context_lens,
            blocksize,
            num_sms,
            None,
        )

        ref_logits = fp8_paged_mqa_logits_torch(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            max_model_len,
        )

        logits = fp8_fp4_paged_mqa_logits(
            q=(q_fp8, None),
            kv_cache=kv_cache_fp8,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_tables,
            schedule_metadata=schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )

        ref_neginf_mask = ref_logits == float("-inf")
        if clean_logits:
            assert torch.equal(logits == float("-inf"), ref_neginf_mask)

        positions = (
            torch.arange(max_model_len, device=device)
            .unsqueeze(0)
            .expand(batch_size * next_n, -1)
        )
        row_indices = torch.arange(batch_size * next_n, device=device) // next_n
        next_n_offset = (
            torch.arange(batch_size * next_n, device=device) % next_n
        )
        mask = positions <= (
            context_lens[row_indices] - next_n + next_n_offset
        ).unsqueeze(1)

        assert torch.isfinite(logits[mask]).all().item()
        logits = logits.masked_fill(~mask, 0)
        ref_logits = ref_logits.masked_fill(~mask, 0)
        diff = calc_diff(logits, ref_logits)
        assert diff < 1e-3, f"{diff=}"


@pytest.mark.parametrize("heads", [2, 4])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("device", SMALL_HEAD_MQA_SCOPE_PARAMS["device"])
@pytest.mark.parametrize(
    ("batch_size", "context_len", "next_n"),
    SMALL_HEAD_MQA_SCOPE_PARAMS["batch_size, context_len, next_n"],
)
def test_fp8_paged_mqa_logits_small_heads(
    heads, block_size, device, batch_size, context_len, next_n
):
    """Qwen decode/prefill H=4 and TP2-local H=2 must be repeatable."""
    from deepklox.mqa_logits_interface import fp8_fp4_paged_mqa_logits

    torch.manual_seed(20260922 + heads)
    index_dim = 128
    blocks_per_sequence = context_len // block_size
    num_blocks = batch_size * blocks_per_sequence

    q = torch.randn(
        batch_size,
        next_n,
        heads,
        index_dim,
        device=device,
        dtype=torch.bfloat16,
    ).to(torch.float8_e4m3fn)
    kv_cache = kv_cache_cast_to_fp8(
        torch.randn(
            num_blocks,
            block_size,
            1,
            index_dim,
            device=device,
            dtype=torch.bfloat16,
        )
    )
    weights = torch.randn(
        batch_size * next_n,
        heads,
        device=device,
        dtype=torch.float32,
    )
    context_lens = torch.full(
        (batch_size,),
        context_len,
        device=device,
        dtype=torch.int32,
    )
    block_tables = torch.randperm(
        num_blocks,
        device=device,
        dtype=torch.int32,
    ).view(batch_size, blocks_per_sequence)
    reference = fp8_paged_mqa_logits_torch(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        context_len,
    )

    first = None
    for _ in range(SMALL_HEAD_MQA_SCOPE_PARAMS["repeats"]):
        actual = fp8_fp4_paged_mqa_logits(
            q=(q, None),
            kv_cache=kv_cache,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_tables,
            schedule_metadata=None,
            max_model_len=context_len,
        )
        finite = torch.isfinite(reference)
        assert torch.equal(torch.isneginf(actual), torch.isneginf(reference))
        diff = calc_diff(actual[finite], reference[finite])
        assert diff < 1e-3, f"{heads=}, {next_n=}, {diff=}"
        if first is None:
            first = actual.clone()
        else:
            assert torch.equal(actual, first)


@pytest.mark.parametrize("heads", [1, 2, 4, 5])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("clean_logits", [False, True])
def test_fp8_paged_mqa_logits_small_heads_partial_pages(
    heads, block_size, clean_logits
):
    """Each query row must respect its own causal limit in mixed-length batches."""
    from deepklox.mqa_logits_interface import fp8_fp4_paged_mqa_logits

    # H=4 uses the scalar kernel; H=5 crosses into the tiled kernel with a
    # partial head tile, covering both sides of the dispatch boundary.
    torch.manual_seed(20261011 + heads)
    device = DEVICES[0]
    batch_size, next_n, index_dim = 3, 3, 128
    # Include an output tail beyond every sequence's active context pages.
    max_model_len = 4 * block_size + 7
    blocks_per_sequence = cdiv(max_model_len, block_size)
    num_blocks = batch_size * blocks_per_sequence
    context_lens = torch.tensor(
        [block_size - 1, block_size + 1, 2 * block_size + 3],
        device=device,
        dtype=torch.int32,
    )
    q = torch.randn(
        batch_size, next_n, heads, index_dim, device=device, dtype=torch.bfloat16
    ).to(torch.float8_e4m3fn)
    kv_cache = kv_cache_cast_to_fp8(
        torch.randn(
            num_blocks, block_size, 1, index_dim, device=device, dtype=torch.bfloat16
        )
    )
    weights = torch.randn(
        batch_size * next_n, heads, device=device, dtype=torch.float32
    )
    block_tables = torch.randperm(num_blocks, device=device, dtype=torch.int32).view(
        batch_size, blocks_per_sequence
    )
    reference = fp8_paged_mqa_logits_torch(
        q, kv_cache, weights, context_lens, block_tables, max_model_len
    )
    query_limits = (
        context_lens[:, None] - next_n + torch.arange(1, next_n + 1, device=device)
    ).flatten()
    valid = torch.arange(max_model_len, device=device)[None, :] < query_limits[:, None]
    assert torch.equal(torch.isfinite(reference), valid)

    first_valid = None
    for _ in range(3):
        actual = fp8_fp4_paged_mqa_logits(
            q=(q, None),
            kv_cache=kv_cache,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_tables,
            schedule_metadata=None,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )
        assert actual.shape == (batch_size * next_n, max_model_len)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(
            actual[valid], reference[valid], atol=1e-3, rtol=1e-3
        )
        if clean_logits:
            assert torch.equal(torch.isneginf(actual), ~valid)
        if first_valid is None:
            first_valid = actual[valid].clone()
        else:
            assert torch.equal(actual[valid], first_valid)


@pytest.mark.skipif(get_test_scope() == "ci", reason="FP4 skipped in CI")
@pytest.mark.parametrize(
    ("is_fp4", "paged_shape"),
    FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["is_fp4, paged_shape"],
    ids=[
        _fp4_paged_case_id(param)
        for param in FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["is_fp4, paged_shape"]
    ],
)
@pytest.mark.parametrize(
    "blocksize",
    FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["blocksize"],
    ids=[f"blk{b}" for b in FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["blocksize"]],
)
@pytest.mark.parametrize("device", FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["device"])
@pytest.mark.parametrize("clean_logits", FP4_PAGED_MQA_LOGITS_SCOPE_PARAMS["clean_logits"])
def test_fp4_paged_mqa_logits_xpu(is_fp4, paged_shape, blocksize, device, clean_logits):
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    torch.manual_seed(0)
    random.seed(0)

    batch_size, next_n, avg_kv, max_model_len, num_blocks = paged_shape
    for heads, index_dim in [(64, 128)]:
        max_context_capacity = min(max_model_len, num_blocks * blocksize)
        context_low = min(int(0.8 * avg_kv), max_context_capacity)
        context_high = min(int(1.2 * avg_kv), max_context_capacity)

        q = torch.randn(
            (batch_size, next_n, heads, index_dim),
            device=device,
            dtype=torch.bfloat16,
        )
        kv_cache = torch.randn(
            (num_blocks, blocksize, 1, index_dim),
            device=device,
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, heads),
            device=device,
            dtype=torch.float32,
        )

        if avg_kv == 1:
            context_lens = torch.full(
                (batch_size,),
                avg_kv,
                device=device,
                dtype=torch.int32,
            )
        elif (
            avg_kv % blocksize == 0
            and max_model_len >= avg_kv
            and num_blocks >= batch_size * (avg_kv // blocksize)
        ):
            context_lens = torch.full(
                (batch_size,),
                avg_kv,
                device=device,
                dtype=torch.int32,
            )
        else:
            while True:
                if context_high <= context_low:
                    context_lens = torch.full(
                        (batch_size,),
                        context_high,
                        device=device,
                        dtype=torch.int32,
                    )
                else:
                    context_lens = torch.randint(
                        context_low,
                        context_high + 1,
                        (batch_size,),
                        device=device,
                    ).to(torch.int32)

                required_blocks = sum(
                    (int(ctx_len.item()) + blocksize - 1) // blocksize
                    for ctx_len in context_lens
                )
                if required_blocks <= num_blocks:
                    break

        max_block_len = (
            (context_lens.cpu().max().item() + blocksize - 1) // blocksize * blocksize
        )
        block_tables = torch.zeros(
            (batch_size, max_block_len),
            device=device,
            dtype=torch.int32,
        )

        counter = 0
        block_idx_pool = list(range(num_blocks))
        random.shuffle(block_idx_pool)
        for batch_idx in range(batch_size):
            ctx_len = int(context_lens[batch_idx].item())
            for block_idx in range((ctx_len + blocksize - 1) // blocksize):
                block_tables[batch_idx][block_idx] = block_idx_pool[counter]
                counter += 1

        num_sms = 16
        schedule_metadata = get_paged_mqa_logits_metadata(
            context_lens,
            blocksize,
            num_sms,
            None,
        )

        q_packed, q_scales_u8 = _cast_to_bdpas_mxfp4(q)
        kv_packed, kv_scales_u8, kv_cache_fused = kv_cache_cast_to_mxfp4(kv_cache)
        q_scales_packed = _pack_scale_bytes_to_int32(q_scales_u8)

        assert torch.equal(
            q_scales_packed.contiguous().view(torch.uint8).view_as(q_scales_u8),
            q_scales_u8,
        )
        assert torch.equal(
            kv_cache_fused.view(
                num_blocks, blocksize * (kv_packed.size(-1) + kv_scales_u8.size(-1))
            )[:, : blocksize * kv_packed.size(-1)].view_as(kv_packed),
            kv_packed,
        )
        assert torch.equal(
            kv_cache_fused.view(
                num_blocks, blocksize * (kv_packed.size(-1) + kv_scales_u8.size(-1))
            )[:, blocksize * kv_packed.size(-1) :].view_as(kv_scales_u8),
            kv_scales_u8,
        )

        ref_logits = fp4_paged_mqa_logits_torch(
            q_packed.cpu(),
            q_scales_u8.cpu(),
            kv_packed.cpu(),
            kv_scales_u8.cpu(),
            weights.cpu(),
            context_lens.cpu(),
            block_tables.cpu(),
            max_model_len,
        ).to(device)

        logits = fp8_fp4_paged_mqa_logits(
            q=(q_packed, q_scales_u8),
            kv_cache=kv_cache_fused,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_tables,
            schedule_metadata=schedule_metadata,
            max_model_len=max_model_len,
            clean_logits=clean_logits,
        )

        print(f"paged_mqa_logits kernel=fp4 shape={paged_shape} clean={clean_logits}")

        ref_neginf_mask = ref_logits == float("-inf")
        if clean_logits:
            assert torch.equal(logits == float("-inf"), ref_neginf_mask)

        positions = (
            torch.arange(max_model_len, device=device)
            .unsqueeze(0)
            .expand(batch_size * next_n, -1)
        )
        row_indices = torch.arange(batch_size * next_n, device=device) // next_n
        next_n_offset = torch.arange(batch_size * next_n, device=device) % next_n
        mask = positions <= (
            context_lens[row_indices] - next_n + next_n_offset
        ).unsqueeze(1)
        # Never hide an invalid computed value by excluding it from comparison.
        assert torch.isfinite(logits[mask]).all().item()
        assert torch.isfinite(ref_logits[mask]).all().item()

        logits_masked = logits.masked_fill(~mask, 0)
        ref_masked = ref_logits.masked_fill(~mask, 0)
        diff = calc_diff(logits_masked, ref_masked)
        assert diff < 1e-3, f"{diff=}, {is_fp4=}"


@pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(),
    reason="Xe3P XPU required",
)
@pytest.mark.skipif(
    get_test_scope() == "ci",
    reason="FP4 paged clean-logits boundary coverage is for full/hardware runs only",
)
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("max_blocks", [2, 3])
# (4, 1) / (4, 4) hit the native H4 decode kernels with fused output init.
@pytest.mark.parametrize("heads, next_n", [(64, 2), (4, 1), (4, 4)])
def test_fp4_paged_clean_logits_boundaries(clean_logits, max_blocks, heads, next_n):
    """Cover empty rows, causal/page tails and absent/invalid physical pages."""
    from deepklox.mqa_logits_interface import fp8_fp4_paged_mqa_logits

    device = "xpu:0"
    batch_size, dim = 6, 128
    block_size, num_blocks, max_model_len = 64, 3, 129
    # E2M1 code 2 is 1.0; UE8M0 byte 127 is scale 1.0. Every valid
    # dot product is exactly dim, and the all-one head weights sum to heads.
    q = torch.full(
        (batch_size, next_n, heads, dim // 2), 0x22,
        device=device, dtype=torch.uint8,
    )
    q_scales = torch.full(
        (batch_size, next_n, heads, dim // 32), 127,
        device=device, dtype=torch.uint8,
    )
    cache = torch.full(
        (num_blocks, block_size * (dim // 2 + dim // 32)), 0x22,
        device=device, dtype=torch.uint8,
    )
    cache[:, block_size * (dim // 2):] = 127
    cache = cache.view(num_blocks, block_size, 1, dim // 2 + dim // 32)
    weights = torch.ones(batch_size * next_n, heads, device=device)
    contexts = torch.tensor([0, 1, 65, 129, 129, 129], dtype=torch.int32)
    tables = torch.tensor([
        [-1, -1, -1], [0, -1, -1], [0, 1, -1],
        [0, 1, 2], [-1, 1, 2], [0, num_blocks, 2],
    ], dtype=torch.int32)[:, :max_blocks].contiguous()
    logits = fp8_fp4_paged_mqa_logits(
        (q, q_scales), cache, weights, contexts.to(device), tables.to(device),
        schedule_metadata=None, max_model_len=max_model_len,
        clean_logits=clean_logits,
    ).cpu().view(batch_size, next_n, max_model_len)

    positions = torch.arange(max_model_len)
    logical_pages = positions // block_size
    physical_pages = tables[:, logical_pages.clamp(max=max_blocks - 1)]
    page_valid = (
        (logical_pages[None, :] < max_blocks)
        & (physical_pages >= 0) & (physical_pages < num_blocks)
    )
    q_offsets = contexts[:, None] - next_n + torch.arange(next_n)[None, :]
    mask = (positions[None, None, :] <= q_offsets[:, :, None]) & page_valid[:, None, :]
    assert torch.equal(logits[mask], torch.full_like(logits[mask], float(heads * dim)))
    if clean_logits:
        assert torch.isneginf(logits[~mask]).all().item()


@pytest.mark.parametrize("device", PAGED_MQA_METADATA_SCOPE_PARAMS["device"])
def test_get_paged_mqa_logits_metadata_fake(device):
    from deepklox.mqa_logits_interface import get_paged_mqa_logits_metadata

    context_lens = torch.randint(128, 256, (8,), device=device, dtype=torch.int32)
    num_sms = 20
    meta = get_paged_mqa_logits_metadata(
        context_lens=context_lens,
        block_kv=64,
        num_sms=num_sms,
        indices=None,
    )

    assert meta.dtype == torch.int32
    assert meta.shape == (num_sms + 1, 2)

def _ue8m0_byte_to_float(scale_bytes: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, scale_bytes.float() - 127.0)


def _float_to_ue8m0_byte(scales: torch.Tensor) -> torch.Tensor:
    exponents = torch.ceil(torch.log2(scales.abs().clamp(1e-8)))
    return (exponents + 127.0).clamp(1, 254).to(torch.uint8)


def _e2m1_values(device) -> torch.Tensor:
    return torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0],
        device=device,
        dtype=torch.float32,
    )


def _cast_to_bdpas_mxfp4(tensor: torch.Tensor):
    *prefix_shape, index_dim = tensor.shape
    assert index_dim % 32 == 0

    scale_groups = index_dim // 32
    grouped = tensor.float().view(*prefix_shape, scale_groups, 32)
    amax = grouped.abs().amax(dim=-1).clamp(1e-8)
    scale_bytes = _float_to_ue8m0_byte(amax / 6.0).contiguous()
    scales = _ue8m0_byte_to_float(scale_bytes).unsqueeze(-1)

    normalized = grouped / scales
    fp4_values = _e2m1_values(tensor.device)
    fp4_indices = (normalized.abs().unsqueeze(-1) - fp4_values).abs().argmin(dim=-1)
    signs = (normalized < 0).to(torch.uint8) << 3
    codes = (fp4_indices.to(torch.uint8) | signs).view(*prefix_shape, index_dim)

    packed = (
        codes[..., 0::2].to(torch.int16)
        | (codes[..., 1::2].to(torch.int16) << 4)
    ).to(torch.uint8)
    return packed.contiguous(), scale_bytes


def _unpack_bdpas_mxfp4(packed: torch.Tensor, scale_bytes: torch.Tensor) -> torch.Tensor:
    *prefix_shape, packed_dim = packed.shape
    index_dim = packed_dim * 2
    scale_groups = index_dim // 32

    codes = torch.empty(*prefix_shape, index_dim, device=packed.device, dtype=torch.uint8)
    codes[..., 0::2] = packed & 0x0F
    codes[..., 1::2] = (packed >> 4) & 0x0F

    fp4_values = _e2m1_values(packed.device)
    values = fp4_values[(codes & 0x07).long()]
    signs = torch.where((codes & 0x08) != 0, -1.0, 1.0)
    scales = _ue8m0_byte_to_float(scale_bytes).unsqueeze(-1)
    values = (values * signs).view(*prefix_shape, scale_groups, 32)
    return (values * scales).view(*prefix_shape, index_dim).to(torch.bfloat16)


def fp4_paged_mqa_logits_torch(
    q: torch.Tensor,
    q_scales: torch.Tensor,
    kv_cache: torch.Tensor,
    kv_scales: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
):
    q = _unpack_bdpas_mxfp4(q, q_scales).float()
    kv_cache = _unpack_bdpas_mxfp4(kv_cache, kv_scales).float()

    batch_size, next_n, _, _ = q.size()
    _, block_size, _, _ = kv_cache.size()

    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    context_lens_list = context_lens.tolist()
    for batch_idx in range(batch_size):
        context_len = context_lens_list[batch_idx]
        q_offsets = torch.arange(context_len - next_n, context_len, device=q.device)
        weight_slice = (
            weights[
                batch_idx * next_n : (batch_idx + 1) * next_n, :
            ].transpose(0, 1).contiguous()
        )
        for block_rk in range(cdiv(context_len, block_size)):
            block_idx = block_tables[batch_idx][block_rk]
            qx, kx = q[batch_idx], kv_cache[block_idx]
            block_start = block_rk * block_size
            block_end = min(block_start + block_size, max_model_len)
            if block_start >= max_model_len:
                break
            k_offsets = torch.arange(
                block_start,
                block_start + block_size,
                device=q.device,
            )
            mask = (k_offsets[None, :] < context_len) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            scores = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            scores = torch.relu(scores) * weight_slice[..., None]
            scores = scores.sum(dim=0)
            logits[
                batch_idx * next_n : (batch_idx + 1) * next_n,
                block_start:block_end,
            ] = torch.where(
                k_offsets[None, :] <= q_offsets[:, None], scores, float("-inf")
            )[:, : block_end - block_start]
    return logits


def _generate_cp_test_data_mxfp4(seq_len: int, seq_len_kv: int, device):
    assert seq_len_kv % seq_len == 0 and seq_len % 2 == 0
    chunk_size = seq_len // 2
    cp_size = seq_len_kv // seq_len
    cp_id = max(1, cp_size // 3)
    ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
    ke = torch.zeros(seq_len, dtype=torch.int32, device=device)
    for i in range(chunk_size):
        ks[i] = cp_id * chunk_size
        ke[i] = cp_id * chunk_size + i
        ks[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size
        ke[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i
    return ks, ke


def _pytorch_mxfp4_mqa_logits_ref(
    q_packed: torch.Tensor,
    q_scale_bytes: torch.Tensor,
    kv_packed: torch.Tensor,
    kv_scale_bytes: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    seq_len = q_packed.size(0)
    num_heads = q_packed.size(1)
    seq_len_kv = kv_packed.size(0)
    compute_device = q_packed.device

    # Decode on CPU to avoid large-tensor XPU indexing assertions in reference path.
    q_cpu = _unpack_bdpas_mxfp4(q_packed.cpu(), q_scale_bytes.cpu())
    kv_cpu = _unpack_bdpas_mxfp4(kv_packed.cpu(), kv_scale_bytes.cpu())

    q = q_cpu.to(device=compute_device, dtype=torch.float32)
    kv = kv_cpu.to(device=compute_device, dtype=torch.float32)
    weights_f = weights.to(device=compute_device, dtype=torch.float32)

    mask_lo = (
        torch.arange(0, seq_len_kv, device=compute_device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=compute_device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    logits = torch.zeros((seq_len, seq_len_kv), device=compute_device, dtype=torch.float32)
    kv_t = kv.transpose(0, 1).contiguous()
    head_chunk = 4
    for h0 in range(0, num_heads, head_chunk):
        h1 = min(h0 + head_chunk, num_heads)
        qh = q[:, h0:h1, :].permute(1, 0, 2).contiguous()
        kv_batch = kv_t.unsqueeze(0).expand(h1 - h0, -1, -1)
        score_chunk = torch.bmm(qh, kv_batch)
        score_chunk = score_chunk.relu()
        weight_chunk = weights_f[:, h0:h1].transpose(0, 1).unsqueeze(-1)
        logits += (score_chunk * weight_chunk).sum(dim=0)

    logits = logits.masked_fill(~mask, float("-inf"))
    return logits


@pytest.mark.skipif(get_test_scope() == "ci", reason="FP4 skipped in CI")
@pytest.mark.parametrize(
    ("seq_len_qkv", "disable_cp"),
    FP4_MQA_LOGITS_SCOPE_PARAMS["seq_len_qkv, disable_cp"],
    ids=[
        _fp4_mqa_case_id(param)
        for param in FP4_MQA_LOGITS_SCOPE_PARAMS["seq_len_qkv, disable_cp"]
    ],
)
@pytest.mark.parametrize("device", FP4_MQA_LOGITS_SCOPE_PARAMS["device"])
def test_fp4_mqa_logits_xpu(seq_len_qkv, disable_cp, device):
    from deepklox.mqa_logits_interface import fp8_fp4_mqa_logits

    torch.manual_seed(0)
    random.seed(0)
    num_heads, head_dim = 64, 128

    seq_len, seq_len_kv = seq_len_qkv

    q = torch.randn(
        seq_len,
        num_heads,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    kv = torch.randn(
        seq_len_kv,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    weights = torch.randn(
        seq_len, num_heads, device=device, dtype=torch.float32
    )

    if disable_cp:
        ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
        ke = torch.arange(seq_len, dtype=torch.int32, device=device) + (
            seq_len_kv - seq_len
        )
    else:
        ks, ke = _generate_cp_test_data_mxfp4(seq_len, seq_len_kv, device=device)

    q_packed, q_scales_u8 = _cast_to_bdpas_mxfp4(q)
    kv_packed, kv_scales_u8 = _cast_to_bdpas_mxfp4(kv)
    q_scales_packed = _pack_scale_bytes_to_int32(q_scales_u8)
    kv_scales_packed = _pack_scale_bytes_to_int32(kv_scales_u8)

    ref_logits = _pytorch_mxfp4_mqa_logits_ref(
        q_packed.cpu(),
        q_scales_u8.cpu(),
        kv_packed.cpu(),
        kv_scales_u8.cpu(),
        weights.cpu(),
        ks.cpu(),
        ke.cpu(),
    ).to(device)

    logits = fp8_fp4_mqa_logits(
        q=(q_packed, q_scales_packed),
        kv=(kv_packed, kv_scales_packed),
        weights=weights,
        cu_seqlen_ks=ks,
        cu_seqlen_ke=ke,
    )

    ref_neginf_mask = ref_logits == float("-inf")
    neginf_mask = logits == float("-inf")
    assert torch.equal(neginf_mask, ref_neginf_mask)

    ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
    logits = logits.masked_fill(neginf_mask, 0)
    diff = calc_diff(logits, ref_logits)
    print(
        f"[fp4-mqa-logits] seq_len_qkv={seq_len_qkv} disable_cp={disable_cp} "
        f"diff={diff.item():.3e}"
    )
    assert diff < 1e-3, f"{diff=}"


@pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(),
    reason="Xe3P XPU required",
)
@pytest.mark.skipif(
    get_test_scope() == "ci",
    reason="Resident-Q coverage is for real hardware debug only",
)
@pytest.mark.parametrize("kind, seq_len_qkv, heads", [
    ("fp8", (24, 1025), 32),
    ("fp8", (2048, 4097), 32),
    ("fp8", (24, 1025), 64),
    ("fp8", (2048, 4097), 64),
    ("fp4", (24, 1025), 32),
    ("fp4", (2048, 4097), 32),
    ("fp4", (24, 1025), 64),
    ("fp4", (2048, 4097), 64),
    ("fp4", (24, 1025), 128),  # Non-resident fallback: two head tiles.
])
@pytest.mark.parametrize("clean_logits", [True, False])
def test_nonpaged_resident_q_matches_reference(kind, seq_len_qkv, heads, clean_logits):
    """Check resident-Q sweeps and the FP4 fallback with both clean modes.

    H32/H64 D128 select residency regardless of Q/KV length; H128 exercises
    the fallback. Validate valid values against a CPU reference in both modes,
    and require invalid positions to be -inf only when cleaning is enabled.
    """
    from deepklox.mqa_logits_interface import fp8_fp4_mqa_logits

    device = "xpu:0"

    q_len, kv_len = seq_len_qkv
    dim = 128
    generator = torch.Generator().manual_seed(20260909)
    weights_cpu = torch.randn(q_len, heads, generator=generator)
    # Empty, reversed, full, unaligned, multi-tile, first/last-only and clipped
    # windows; repeated across tokens to catch packed Q/scale offset mistakes.
    windows = [
        (0, kv_len), (0, 0), (17, 18), (17, 1041),
        (513, kv_len - 1), (1025, 3073), (kv_len - 1, kv_len),
        (700, 600), (512, 1024), (1024, kv_len),
        (-7, 513), (kv_len, kv_len + 9),
        (511, 513), (511, 512), (512, 513),
        (-20, -1), (kv_len - 1, kv_len + 9),
    ]
    bounds = torch.tensor(
        [windows[i % len(windows)] for i in range(q_len)], dtype=torch.int32
    )
    ks_cpu, ke_cpu = bounds[:, 0].contiguous(), bounds[:, 1].contiguous()
    mask_cpu = (
        (torch.arange(kv_len)[None, :] >= ks_cpu[:, None])
        & (torch.arange(kv_len)[None, :] < ke_cpu[:, None])
    )
    sample_rows = torch.tensor(
        list(range(q_len)) if q_len <= 32
        else list(range(len(windows))) + [511, 512, 1023, q_len - 2, q_len - 1]
    )

    if kind == "fp8":
        q_cpu = torch.randn(q_len, heads, dim, generator=generator).to(torch.float8_e4m3fn)
        kv_cpu = torch.randn(kv_len, dim, generator=generator).to(torch.float8_e4m3fn)
        kv_scale_cpu = torch.pow(2.0, (torch.arange(kv_len) % 5 - 2).float())
        q_scale_cpu = None
        # Index bytes so CPU advanced indexing need not support FP8 kernels.
        q_ref = q_cpu.view(torch.uint8)[sample_rows].view(torch.float8_e4m3fn).float()
        kv_ref = kv_cpu.float()
    else:
        q_cpu = torch.randint(0, 256, (q_len, heads, dim // 2), generator=generator, dtype=torch.uint8)
        kv_cpu = torch.randint(0, 256, (kv_len, dim // 2), generator=generator, dtype=torch.uint8)
        q_scale_bytes = torch.randint(125, 130, (q_len, heads, 4), generator=generator, dtype=torch.uint8)
        kv_scale_bytes = torch.randint(125, 130, (kv_len, 4), generator=generator, dtype=torch.uint8)
        # Reuse the existing CPU decoder and scale packing helpers. E2M1
        # values scaled by these bounded powers of two are BF16-exact.
        q_ref = _unpack_bdpas_mxfp4(q_cpu[sample_rows], q_scale_bytes[sample_rows]).float()
        kv_ref = _unpack_bdpas_mxfp4(kv_cpu, kv_scale_bytes).float()
        q_scale_cpu = _pack_scale_bytes_to_int32(q_scale_bytes)
        kv_scale_cpu = _pack_scale_bytes_to_int32(kv_scale_bytes)

    scores = torch.einsum("rhd,nd->rhn", q_ref, kv_ref)
    reference = (scores.relu() * weights_cpu[sample_rows, :, None]).sum(dim=1)
    if kind == "fp8":
        reference *= kv_scale_cpu[None, :]

    q = q_cpu.to(device)
    q_scales = q_scale_cpu.to(device) if q_scale_cpu is not None else None
    kv = kv_cpu.to(device)
    kv_scales = kv_scale_cpu.to(device)
    weights, ks, ke = weights_cpu.to(device), ks_cpu.to(device), ke_cpu.to(device)
    logits = fp8_fp4_mqa_logits(
        (q, q_scales), (kv, kv_scales), weights, ks, ke,
        clean_logits=clean_logits,
    ).cpu()

    assert logits.shape == (q_len, kv_len)
    assert logits.dtype == torch.float32
    # Both formats leave invalid output unspecified when cleaning is disabled.
    if clean_logits:
        assert torch.isneginf(logits[~mask_cpu]).all().item()
    assert torch.isfinite(logits[mask_cpu]).all().item()
    sample_mask = mask_cpu[sample_rows]
    torch.testing.assert_close(
        logits[sample_rows][sample_mask], reference[sample_mask],
        rtol=5e-3, atol=1e-2,
    )


@pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(),
    reason="Xe3P XPU required",
)
@pytest.mark.parametrize("heads, next_n", [(4, 4), (64, 1), (64, 4)])
def test_fp4_paged_mqa_logits_deterministic(heads, next_n):
    """Regression: weights_smem was overwritten while other threads still read it
    (several next_n tokens or head tiles per WG), giving run-to-run garbage."""
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    device = "xpu:0"
    torch.manual_seed(0)
    batch_size, ctx_len, block_size, index_dim = 2, 16384, 64, 128
    context_lens = torch.full((batch_size,), ctx_len, dtype=torch.int32, device=device)
    num_blocks = batch_size * ctx_len // block_size
    block_tables = torch.arange(num_blocks, dtype=torch.int32, device=device).view(
        batch_size, -1
    )
    q = torch.randn(
        (batch_size, next_n, heads, index_dim), device=device, dtype=torch.bfloat16
    )
    kv_cache = torch.randn(
        (num_blocks, block_size, 1, index_dim), device=device, dtype=torch.bfloat16
    )
    weights = torch.randn(
        (batch_size * next_n, heads), device=device, dtype=torch.float32
    )
    q_packed, q_scales_u8 = _cast_to_bdpas_mxfp4(q)
    kv_packed, kv_scales_u8, kv_cache_fused = kv_cache_cast_to_mxfp4(kv_cache)
    schedule_metadata = get_paged_mqa_logits_metadata(
        context_lens, block_size, 16, None
    )

    def run():
        return fp8_fp4_paged_mqa_logits(
            q=(q_packed, q_scales_u8),
            kv_cache=kv_cache_fused,
            weights=weights,
            context_lens=context_lens,
            block_tables=block_tables,
            schedule_metadata=schedule_metadata,
            max_model_len=ctx_len,
            clean_logits=True,
        )

    first = run().clone()
    for _ in range(20):
        assert torch.equal(run(), first)

    ref_logits = fp4_paged_mqa_logits_torch(
        q_packed.cpu(),
        q_scales_u8.cpu(),
        kv_packed.cpu(),
        kv_scales_u8.cpu(),
        weights.cpu(),
        context_lens.cpu(),
        block_tables.cpu(),
        ctx_len,
    ).to(device)
    mask = torch.isfinite(ref_logits)
    torch.testing.assert_close(first[mask], ref_logits[mask], rtol=5e-3, atol=1e-2)

# ---------------------------------------------------------------------------
# MXFP4 with few heads per card (e.g. a 32-head indexer TP-sharded 8 ways ->
# 4 native heads): fp8_fp4_mqa_logits (prefill), fp8_fp4_paged_mqa_logits
# (decode / MTP). Unlike the FP4 tests above these also run in CI.
# ---------------------------------------------------------------------------

SMALL_HEADS = [4]
SMALL_HEADS_DIM = 128
SMALL_HEADS_DEVICE = "xpu:0"
_REQUIRES_XPU = pytest.mark.skipif(
    not hasattr(torch, "xpu") or not torch.xpu.is_available(),
    reason="Xe3P XPU required",
)


def _small_heads_nonpaged_inputs(seq_len, seq_len_kv, heads, seed):
    gen = torch.Generator().manual_seed(seed)
    q = torch.randn(seq_len, heads, SMALL_HEADS_DIM, generator=gen).to(torch.bfloat16)
    kv = torch.randn(seq_len_kv, SMALL_HEADS_DIM, generator=gen).to(torch.bfloat16)
    weights = torch.randn(seq_len, heads, generator=gen)
    q_packed, q_sf = _cast_to_bdpas_mxfp4(q)
    kv_packed, kv_sf = _cast_to_bdpas_mxfp4(kv)
    return q_packed, q_sf, kv_packed, kv_sf, weights


def _small_heads_nonpaged_reference(q_packed, q_sf, kv_packed, kv_sf, weights, ks, ke, rows):
    q = _unpack_bdpas_mxfp4(q_packed[rows], q_sf[rows]).float()
    kv = _unpack_bdpas_mxfp4(kv_packed, kv_sf).float()
    scores = torch.einsum("rhd,nd->rhn", q, kv).relu()
    ref = (scores * weights[rows, :, None]).sum(dim=1)
    pos = torch.arange(kv.size(0))[None, :]
    mask = (pos >= ks[rows, None]) & (pos < ke[rows, None])
    return ref, mask


def _check_small_heads_nonpaged(q_packed, q_sf, kv_packed, kv_sf, weights, ks, ke, clean_logits):
    from deepklox import fp8_fp4_mqa_logits

    seq_len, seq_len_kv = q_packed.size(0), kv_packed.size(0)
    logits = fp8_fp4_mqa_logits(
        (q_packed.to(SMALL_HEADS_DEVICE), _pack_scale_bytes_to_int32(q_sf).to(SMALL_HEADS_DEVICE)),
        (kv_packed.to(SMALL_HEADS_DEVICE), _pack_scale_bytes_to_int32(kv_sf).to(SMALL_HEADS_DEVICE)),
        weights.to(SMALL_HEADS_DEVICE),
        ks.to(SMALL_HEADS_DEVICE),
        ke.to(SMALL_HEADS_DEVICE),
        clean_logits=clean_logits,
    ).cpu()
    assert logits.shape == (seq_len, seq_len_kv) and logits.dtype == torch.float32

    # Check every row for small problems, otherwise a spread of rows incl. both ends.
    if seq_len <= 64:
        rows = torch.arange(seq_len)
    else:
        picks = {0, 1, 15, 16, 17, 63, 64, seq_len // 2, seq_len - 2, seq_len - 1}
        picks |= set(random.Random(seq_len).sample(range(seq_len), 16))
        rows = torch.tensor(sorted(p for p in picks if 0 <= p < seq_len))
    ref, mask = _small_heads_nonpaged_reference(
        q_packed, q_sf, kv_packed, kv_sf, weights, ks, ke, rows
    )
    got = logits[rows]
    assert torch.isfinite(got[mask]).all()
    if clean_logits:
        assert torch.isneginf(got[~mask]).all()
    if mask.any():
        diff = calc_diff(got.masked_fill(~mask, 0), ref.masked_fill(~mask, 0))
        assert diff < 1e-3, f"{diff=}"
        torch.testing.assert_close(got[mask], ref[mask], rtol=5e-3, atol=1e-2)


@_REQUIRES_XPU
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("heads", SMALL_HEADS)
@pytest.mark.parametrize(
    "seq_len, seq_len_kv", FP4_SMALL_HEAD_MQA_SCOPE_PARAMS["seq_len, seq_len_kv"]
)
def test_fp4_mqa_logits_small_heads_causal(seq_len, seq_len_kv, heads, clean_logits):
    inputs = _small_heads_nonpaged_inputs(
        seq_len, seq_len_kv, heads, seed=seq_len * 31 + seq_len_kv
    )
    ks = torch.zeros(seq_len, dtype=torch.int32)
    ke = torch.arange(seq_len, dtype=torch.int32) + (seq_len_kv - seq_len + 1)
    _check_small_heads_nonpaged(*inputs, ks, ke, clean_logits)


@_REQUIRES_XPU
@pytest.mark.parametrize("clean_logits", [True, False])
@pytest.mark.parametrize("heads", SMALL_HEADS)
@pytest.mark.parametrize("seq_len, seq_len_kv", [(40, 1025), (300, 4097)])
def test_fp4_mqa_logits_small_heads_windows(seq_len, seq_len_kv, heads, clean_logits):
    """Empty, reversed, unaligned, clipped and out-of-range [ks, ke) windows."""
    kv_len = seq_len_kv
    windows = [
        (0, kv_len),
        (0, 0),
        (17, 18),
        (17, 1041),
        (513, kv_len - 1),
        (kv_len - 1, kv_len),
        (700, 600),
        (512, 1024),
        (-7, 513),
        (kv_len, kv_len + 9),
        (511, 513),
        (-20, -1),
        (kv_len - 1, kv_len + 9),
    ]
    bounds = torch.tensor(
        [windows[i % len(windows)] for i in range(seq_len)], dtype=torch.int32
    )
    ks, ke = bounds[:, 0].contiguous(), bounds[:, 1].contiguous()
    inputs = _small_heads_nonpaged_inputs(seq_len, seq_len_kv, heads, seed=seq_len + 7)
    _check_small_heads_nonpaged(*inputs, ks, ke, clean_logits)


@_REQUIRES_XPU
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("heads", SMALL_HEADS)
@pytest.mark.parametrize(
    "batch_size, next_n, avg_kv, max_model_len",
    FP4_SMALL_HEAD_PAGED_MQA_SCOPE_PARAMS["batch_size, next_n, avg_kv, max_model_len"],
)
def test_fp4_paged_mqa_logits_small_heads(
    batch_size, next_n, avg_kv, max_model_len, heads, block_size, clean_logits
):
    from deepklox import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    rng = random.Random(batch_size * 131 + next_n * 17 + avg_kv)
    torch.manual_seed(rng.randint(0, 1 << 30))

    # Unaligned per-request context lengths (>= next_n), capped by max_model_len.
    lo, hi = (
        max(next_n, int(avg_kv * 0.8)),
        min(max_model_len, max(next_n, int(avg_kv * 1.2))),
    )
    ctx = [
        min(max_model_len, max(next_n, rng.randint(lo, max(lo, hi))))
        for _ in range(batch_size)
    ]
    context_lens = torch.tensor(ctx, dtype=torch.int32, device=SMALL_HEADS_DEVICE)
    pages = [-(-c // block_size) for c in ctx]
    num_blocks = sum(pages) + 3
    max_pages = max(pages)

    pool = list(range(num_blocks))
    rng.shuffle(pool)
    block_tables = torch.zeros((batch_size, max_pages), dtype=torch.int32)
    p0 = 0
    for b, n in enumerate(pages):
        block_tables[b, :n] = torch.tensor(pool[p0 : p0 + n], dtype=torch.int32)
        p0 += n
    block_tables = block_tables.to(SMALL_HEADS_DEVICE)

    q = torch.randn(
        (batch_size, next_n, heads, SMALL_HEADS_DIM), device=SMALL_HEADS_DEVICE, dtype=torch.bfloat16
    )
    kv_cache = torch.randn(
        (num_blocks, block_size, 1, SMALL_HEADS_DIM), device=SMALL_HEADS_DEVICE, dtype=torch.bfloat16
    )
    weights = torch.randn(
        (batch_size * next_n, heads), device=SMALL_HEADS_DEVICE, dtype=torch.float32
    )

    q_packed, q_sf = _cast_to_bdpas_mxfp4(q)
    kv_packed, kv_sf, kv_fused = kv_cache_cast_to_mxfp4(kv_cache)
    metadata = get_paged_mqa_logits_metadata(context_lens, block_size, 16, None)

    logits = fp8_fp4_paged_mqa_logits(
        q=(q_packed, q_sf),
        kv_cache=kv_fused,
        weights=weights,
        context_lens=context_lens,
        block_tables=block_tables,
        schedule_metadata=metadata,
        max_model_len=max_model_len,
        clean_logits=clean_logits,
    )
    ref = fp4_paged_mqa_logits_torch(
        q_packed.cpu(),
        q_sf.cpu(),
        kv_packed.cpu(),
        kv_sf.cpu(),
        weights.cpu(),
        context_lens.cpu(),
        block_tables.cpu(),
        max_model_len,
    ).to(SMALL_HEADS_DEVICE)

    assert logits.shape == (batch_size * next_n, max_model_len)
    rows = torch.arange(batch_size * next_n, device=SMALL_HEADS_DEVICE)
    q_pos = context_lens[rows // next_n] - next_n + rows % next_n
    mask = torch.arange(max_model_len, device=SMALL_HEADS_DEVICE)[None, :] <= q_pos[:, None]
    assert torch.isfinite(logits[mask]).all()
    if clean_logits:
        assert torch.isneginf(logits[~mask]).all()
    diff = calc_diff(logits.masked_fill(~mask, 0), ref.masked_fill(~mask, 0))
    assert diff < 1e-3, f"{diff=}"
    torch.testing.assert_close(logits[mask], ref[mask], rtol=5e-3, atol=1e-2)


@_REQUIRES_XPU
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize(
    "ctx_list, max_model_len, invalid_first_block",
    [
        ([], 128, False),
        ([1], 128, False),
        ([0, 1, 129, 2000], 1024, True),
        ([300 + i * 73 for i in range(16)], 2048, False),
        ([0] * 62 + [7000, 8192], 8192, True),
    ],
)
def test_fp4_paged_mqa_logits_resident_q(
    ctx_list, max_model_len, invalid_first_block, heads, block_size, clean_logits
):
    from deepklox import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    batch_size = len(ctx_list)
    index_dim, next_n = 128, 1
    rng = random.Random(batch_size * 97 + max_model_len + block_size + heads)
    torch.manual_seed(rng.randint(0, 1 << 30))

    context_lens = torch.tensor(ctx_list, dtype=torch.int32, device=SMALL_HEADS_DEVICE)
    pages = [-(-c // block_size) for c in ctx_list]
    num_blocks = max(sum(pages) + 4, 4)
    max_pages = max(max(pages, default=0), -(-max_model_len // block_size))

    pool = list(range(num_blocks))
    rng.shuffle(pool)
    block_tables = torch.full((batch_size, max_pages), -1, dtype=torch.int32)
    p0 = 0
    for b, n in enumerate(pages):
        for j in range(n):
            if invalid_first_block and b == batch_size - 1 and j == 0 and n > 1:
                block_tables[b, j] = -1
            else:
                block_tables[b, j] = pool[p0]
                p0 += 1
    block_tables = block_tables.to(SMALL_HEADS_DEVICE)

    q = torch.randn(
        (batch_size, next_n, heads, index_dim),
        device=SMALL_HEADS_DEVICE,
        dtype=torch.bfloat16,
    )
    kv_cache = torch.randn(
        (num_blocks, block_size, 1, index_dim),
        device=SMALL_HEADS_DEVICE,
        dtype=torch.bfloat16,
    )
    weights = torch.randn(
        (batch_size * next_n, heads), device=SMALL_HEADS_DEVICE, dtype=torch.float32
    )

    q_packed, q_sf = _cast_to_bdpas_mxfp4(q)
    kv_packed, kv_sf, kv_fused = kv_cache_cast_to_mxfp4(kv_cache)
    metadata = get_paged_mqa_logits_metadata(context_lens, block_size, 16, None)

    logits = fp8_fp4_paged_mqa_logits(
        q=(q_packed, q_sf),
        kv_cache=kv_fused,
        weights=weights,
        context_lens=context_lens,
        block_tables=block_tables,
        schedule_metadata=metadata,
        max_model_len=max_model_len,
        clean_logits=clean_logits,
    )
    ref = fp4_paged_mqa_logits_torch(
        q_packed.cpu(),
        q_sf.cpu(),
        kv_packed.cpu(),
        kv_sf.cpu(),
        weights.cpu(),
        context_lens.cpu(),
        block_tables.cpu(),
        max_model_len,
    ).to(SMALL_HEADS_DEVICE)

    assert logits.shape == (batch_size, max_model_len)
    cols = torch.arange(max_model_len, device=SMALL_HEADS_DEVICE)[None, :]
    valid_col = cols < context_lens[:, None]
    pb = block_tables[
        torch.arange(batch_size, device=SMALL_HEADS_DEVICE)[:, None],
        cols // block_size,
    ]
    valid_mask = valid_col & (pb >= 0)

    if valid_mask.any():
        assert torch.isfinite(logits[valid_mask]).all()
        diff = calc_diff(
            logits.masked_fill(~valid_mask, 0), ref.masked_fill(~valid_mask, 0)
        )
        assert diff < 1e-3, f"{diff=}"
        torch.testing.assert_close(
            logits[valid_mask], ref[valid_mask], rtol=5e-3, atol=1e-2
        )
    if clean_logits and (~valid_mask).any():
        assert torch.isneginf(logits[~valid_mask]).all()


# Per-dtype numerical tolerances for FP32-accumulated MQA logits (D=128, H<=64).
# FP8 DPAS accumulates E4M3 products in FP32; MXFP4 BDPAS applies per-32 UE8M0
# scales (up to 2^2) across K=128, producing larger FP32 reduction magnitudes.
_MQA_LOGITS_TOL = {
    "fp8": {"rtol": 1e-3, "atol": 1e-3},
    "fp4": {"rtol": 5e-3, "atol": 5e-3},
}


@_REQUIRES_XPU
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("seq_len_qkv", [(16, 4097), (128, 8193)])
def test_fp4_mqa_logits_resident_q_kv_split(seq_len_qkv, heads, clean_logits):
    from deepklox import fp8_fp4_mqa_logits

    q_len, kv_len = seq_len_qkv
    dim = 128
    generator = torch.Generator().manual_seed(20261203 + q_len + heads)
    weights_cpu = torch.randn(q_len, heads, generator=generator)
    windows = [
        (0, kv_len),
        (0, 0),
        (17, 18),
        (513, kv_len - 1),
        (700, 600),
        (-7, 513),
        (kv_len - 1, kv_len + 9),
    ]
    bounds = torch.tensor(
        [windows[i % len(windows)] for i in range(q_len)], dtype=torch.int32
    )
    ks_cpu, ke_cpu = bounds[:, 0].contiguous(), bounds[:, 1].contiguous()
    mask_cpu = (torch.arange(kv_len)[None, :] >= ks_cpu[:, None]) & (
        torch.arange(kv_len)[None, :] < ke_cpu[:, None]
    )
    sample_rows = torch.tensor(list(range(min(q_len, len(windows) * 2))))

    q_cpu = torch.randint(0, 256, (q_len, heads, dim // 2), generator=generator, dtype=torch.uint8)
    kv_cpu = torch.randint(0, 256, (kv_len, dim // 2), generator=generator, dtype=torch.uint8)
    q_scale_bytes = torch.randint(125, 130, (q_len, heads, 4), generator=generator, dtype=torch.uint8)
    kv_scale_bytes = torch.randint(125, 130, (kv_len, 4), generator=generator, dtype=torch.uint8)

    q_ref = _unpack_bdpas_mxfp4(q_cpu[sample_rows], q_scale_bytes[sample_rows]).float()
    kv_ref = _unpack_bdpas_mxfp4(kv_cpu, kv_scale_bytes).float()
    reference = (
        torch.einsum("rhd,nd->rhn", q_ref, kv_ref).relu()
        * weights_cpu[sample_rows, :, None]
    ).sum(dim=1)

    q_scale_cpu = _pack_scale_bytes_to_int32(q_scale_bytes)
    kv_scale_cpu = _pack_scale_bytes_to_int32(kv_scale_bytes)

    logits = fp8_fp4_mqa_logits(
        (q_cpu.to(SMALL_HEADS_DEVICE), q_scale_cpu.to(SMALL_HEADS_DEVICE)),
        (kv_cpu.to(SMALL_HEADS_DEVICE), kv_scale_cpu.to(SMALL_HEADS_DEVICE)),
        weights_cpu.to(SMALL_HEADS_DEVICE),
        ks_cpu.to(SMALL_HEADS_DEVICE),
        ke_cpu.to(SMALL_HEADS_DEVICE),
        clean_logits=clean_logits,
    ).cpu()

    assert logits.shape == (q_len, kv_len)
    if clean_logits:
        assert torch.isneginf(logits[~mask_cpu]).all().item()
    assert torch.isfinite(logits[mask_cpu]).all().item()
    sample_mask = mask_cpu[sample_rows]
    torch.testing.assert_close(
        logits[sample_rows][sample_mask], reference[sample_mask], **_MQA_LOGITS_TOL["fp4"]
    )


@_REQUIRES_XPU
@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("clean_logits", [False, True])
@pytest.mark.parametrize("heads", [32, 64])
def test_mqa_logits_resident_q_stream_out(kind, heads, clean_logits):
    from deepklox import fp8_fp4_mqa_logits

    # 1025 x 16384 x 4B = 67.2 MB > 64 MB threshold, kv_len > 8192 so H32 FP8
    # hits the resident-Q 2-token/WG kStreamOut=true path (with an odd-Q tail).
    q_len, kv_len, dim = 1025, 16384, 128
    generator = torch.Generator().manual_seed(20261204 + heads + int(clean_logits))
    weights_cpu = torch.randn(q_len, heads, generator=generator)
    windows = [
        (0, kv_len),
        (0, kv_len),
        (513, kv_len - 1),
        (256, kv_len - 256),
        (0, 0),
        (17, 18),
        (700, 600),
        (-7, 513),
        (kv_len - 1, kv_len + 9),
    ]
    bounds = torch.tensor(
        [windows[i % len(windows)] for i in range(q_len)], dtype=torch.int32
    )
    ks_cpu, ke_cpu = bounds[:, 0].contiguous(), bounds[:, 1].contiguous()
    mask_cpu = (torch.arange(kv_len)[None, :] >= ks_cpu[:, None]) & (
        torch.arange(kv_len)[None, :] < ke_cpu[:, None]
    )
    sample_rows = torch.tensor(list(range(len(windows))) + [511, 512, q_len - 1])

    if kind == "fp8":
        q_cpu = torch.randn(q_len, heads, dim, generator=generator).to(torch.float8_e4m3fn)
        kv_cpu = torch.randn(kv_len, dim, generator=generator).to(torch.float8_e4m3fn)
        kv_scale_cpu = torch.pow(2.0, (torch.arange(kv_len) % 5 - 2).float())
        q_ref = q_cpu.view(torch.uint8)[sample_rows].view(torch.float8_e4m3fn).float()
        kv_ref = kv_cpu.float()
        reference = (
            torch.einsum("rhd,nd->rhn", q_ref, kv_ref).relu()
            * weights_cpu[sample_rows, :, None]
        ).sum(dim=1) * kv_scale_cpu[None, :]
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), None)
        kv_in = (kv_cpu.to(SMALL_HEADS_DEVICE), kv_scale_cpu.to(SMALL_HEADS_DEVICE))
    else:
        q_cpu = torch.randint(0, 256, (q_len, heads, dim // 2), generator=generator, dtype=torch.uint8)
        kv_cpu = torch.randint(0, 256, (kv_len, dim // 2), generator=generator, dtype=torch.uint8)
        qs_b = torch.randint(125, 130, (q_len, heads, 4), generator=generator, dtype=torch.uint8)
        ks_b = torch.randint(125, 130, (kv_len, 4), generator=generator, dtype=torch.uint8)
        q_ref = _unpack_bdpas_mxfp4(q_cpu[sample_rows], qs_b[sample_rows]).float()
        kv_ref = _unpack_bdpas_mxfp4(kv_cpu, ks_b).float()
        reference = (
            torch.einsum("rhd,nd->rhn", q_ref, kv_ref).relu()
            * weights_cpu[sample_rows, :, None]
        ).sum(dim=1)
        q_in = (
            q_cpu.to(SMALL_HEADS_DEVICE),
            _pack_scale_bytes_to_int32(qs_b).to(SMALL_HEADS_DEVICE),
        )
        kv_in = (
            kv_cpu.to(SMALL_HEADS_DEVICE),
            _pack_scale_bytes_to_int32(ks_b).to(SMALL_HEADS_DEVICE),
        )

    logits = fp8_fp4_mqa_logits(
        q_in,
        kv_in,
        weights_cpu.to(SMALL_HEADS_DEVICE),
        ks_cpu.to(SMALL_HEADS_DEVICE),
        ke_cpu.to(SMALL_HEADS_DEVICE),
        clean_logits=clean_logits,
    ).cpu()

    assert logits.shape == (q_len, kv_len)
    if clean_logits:
        assert torch.isneginf(logits[~mask_cpu]).all().item()
    assert torch.isfinite(logits[mask_cpu]).all().item()
    sample_mask = mask_cpu[sample_rows]
    torch.testing.assert_close(
        logits[sample_rows][sample_mask], reference[sample_mask], **_MQA_LOGITS_TOL[kind]
    )


@_REQUIRES_XPU
@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("heads", [32, 64])
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("next_n", [2, 3, 4, 5, 6])
def test_paged_mqa_logits_spec_decode(kind, heads, block_size, next_n):
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    batch_size = 4
    blocks_per_req = 4
    max_len = blocks_per_req * block_size
    num_blocks = batch_size * blocks_per_req
    gen = torch.Generator().manual_seed(20261205 + heads + block_size + next_n)
    ctx_lens = torch.tensor(
        [block_size + 7, max_len, next_n + 2, block_size * 2 + 13], dtype=torch.int32
    )
    block_tables = torch.randperm(num_blocks, generator=gen, dtype=torch.int32).view(
        batch_size, blocks_per_req
    )
    weights = torch.randn(batch_size * next_n, heads, generator=gen)

    if kind == "fp8":
        q_cpu = (torch.randn(batch_size, next_n, heads, 128, generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        kv_fp8 = (
            torch.randn(num_blocks, block_size, 1, 128, generator=gen) * 0.5
        ).to(torch.float8_e4m3fn)
        kv_sc = torch.pow(
            2.0, (torch.arange(num_blocks * block_size) % 5 - 2).float()
        ).view(num_blocks, block_size, 1, 1)
        kv_raw = torch.empty((num_blocks, block_size * 132), dtype=torch.uint8)
        kv_raw[:, : block_size * 128] = kv_fp8.view(torch.uint8).reshape(
            num_blocks, block_size * 128
        )
        kv_raw[:, block_size * 128 :] = kv_sc.view(torch.uint8).reshape(
            num_blocks, block_size * 4
        )
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), None)
        kv_in = kv_raw.view(num_blocks, block_size, 1, 132).to(SMALL_HEADS_DEVICE)
    else:
        q_cpu = torch.randint(
            0, 256, (batch_size, next_n, heads, 64), generator=gen, dtype=torch.uint8
        )
        qs_cpu = torch.randint(
            125, 130, (batch_size, next_n, heads, 4), generator=gen, dtype=torch.uint8
        )
        kv_d = torch.randint(
            0, 256, (num_blocks, block_size, 1, 64), generator=gen, dtype=torch.uint8
        )
        kv_s = torch.randint(
            125, 130, (num_blocks, block_size, 1, 4), generator=gen, dtype=torch.uint8
        )
        kv_raw = torch.empty((num_blocks, block_size * 68), dtype=torch.uint8)
        kv_raw[:, : block_size * 64] = kv_d.reshape(num_blocks, block_size * 64)
        kv_raw[:, block_size * 64 :] = kv_s.reshape(num_blocks, block_size * 4)
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), qs_cpu.to(SMALL_HEADS_DEVICE))
        kv_in = kv_raw.view(num_blocks, block_size, 1, 68).to(SMALL_HEADS_DEVICE)

    meta = get_paged_mqa_logits_metadata(ctx_lens.to(SMALL_HEADS_DEVICE), block_size, 64)
    out = fp8_fp4_paged_mqa_logits(
        q_in,
        kv_in,
        weights.to(SMALL_HEADS_DEVICE),
        ctx_lens.to(SMALL_HEADS_DEVICE),
        block_tables.to(SMALL_HEADS_DEVICE),
        meta,
        max_len,
        clean_logits=True,
    ).cpu()

    for b in range(batch_size):
        c = int(ctx_lens[b])
        phys = block_tables[b]
        if kind == "fp8":
            k_seq = kv_fp8[phys].reshape(max_len, 128).float()
            s_seq = kv_sc[phys].reshape(max_len)
            ref = (
                torch.einsum("nhd,md->nhm", q_cpu[b].float(), k_seq).relu()
                * weights[b * next_n : (b + 1) * next_n, :, None]
            ).sum(dim=1) * s_seq[None, :]
        else:
            k_seq = _unpack_bdpas_mxfp4(
                kv_d[phys].reshape(max_len, 64), kv_s[phys].reshape(max_len, 4)
            ).float()
            q_b = _unpack_bdpas_mxfp4(q_cpu[b], qs_cpu[b]).float()
            ref = (
                torch.einsum("nhd,md->nhm", q_b, k_seq).relu()
                * weights[b * next_n : (b + 1) * next_n, :, None]
            ).sum(dim=1)
        for t in range(next_n):
            lim = c - next_n + t + 1
            row = out[b * next_n + t]
            torch.testing.assert_close(row[:lim], ref[t, :lim], **_MQA_LOGITS_TOL[kind])
            assert torch.isneginf(row[lim:]).all().item()


@_REQUIRES_XPU
@pytest.mark.parametrize("block_size", [64, 128])
@pytest.mark.parametrize("next_n", [7, 8])
def test_fp8_paged_mqa_logits_spec_fallback(block_size, next_n):
    """Covers the H32 FP8 kTokensPerTile==2 KV-resident fallback (next_n > 6)."""
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    batch_size, heads, blocks_per_req = 3, 32, 4
    max_len = blocks_per_req * block_size
    num_blocks = batch_size * blocks_per_req
    gen = torch.Generator().manual_seed(20261206 + block_size + next_n)
    ctx_lens = torch.tensor([block_size + 9, max_len, next_n + 3], dtype=torch.int32)
    block_tables = torch.randperm(num_blocks, generator=gen, dtype=torch.int32).view(
        batch_size, blocks_per_req
    )
    weights = torch.randn(batch_size * next_n, heads, generator=gen)
    q_cpu = (torch.randn(batch_size, next_n, heads, 128, generator=gen) * 0.5).to(
        torch.float8_e4m3fn
    )
    kv_fp8 = (
        torch.randn(num_blocks, block_size, 1, 128, generator=gen) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_sc = torch.pow(
        2.0, (torch.arange(num_blocks * block_size) % 5 - 2).float()
    ).view(num_blocks, block_size, 1, 1)
    kv_raw = torch.empty((num_blocks, block_size * 132), dtype=torch.uint8)
    kv_raw[:, : block_size * 128] = kv_fp8.view(torch.uint8).reshape(
        num_blocks, block_size * 128
    )
    kv_raw[:, block_size * 128 :] = kv_sc.view(torch.uint8).reshape(
        num_blocks, block_size * 4
    )

    meta = get_paged_mqa_logits_metadata(ctx_lens.to(SMALL_HEADS_DEVICE), block_size, 64)
    out = fp8_fp4_paged_mqa_logits(
        (q_cpu.to(SMALL_HEADS_DEVICE), None),
        kv_raw.view(num_blocks, block_size, 1, 132).to(SMALL_HEADS_DEVICE),
        weights.to(SMALL_HEADS_DEVICE),
        ctx_lens.to(SMALL_HEADS_DEVICE),
        block_tables.to(SMALL_HEADS_DEVICE),
        meta,
        max_len,
        clean_logits=True,
    ).cpu()

    for b in range(batch_size):
        c = int(ctx_lens[b])
        phys = block_tables[b]
        k_seq = kv_fp8[phys].reshape(max_len, 128).float()
        s_seq = kv_sc[phys].reshape(max_len)
        ref = (
            torch.einsum("nhd,md->nhm", q_cpu[b].float(), k_seq).relu()
            * weights[b * next_n : (b + 1) * next_n, :, None]
        ).sum(dim=1) * s_seq[None, :]
        for t in range(next_n):
            lim = c - next_n + t + 1
            row = out[b * next_n + t]
            torch.testing.assert_close(row[:lim], ref[t, :lim], **_MQA_LOGITS_TOL["fp8"])
            assert torch.isneginf(row[lim:]).all().item()


@_REQUIRES_XPU
@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("block_size", [64, 128])
def test_paged_mqa_logits_spec_decode_multipage(kind, block_size):
    """Forces pages_per_wg > 1 with shuffled pages and a partial final page."""
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    batch_size, heads, next_n = 4, 32, 6
    blocks_per_req = 200  # > target_wgs / batch_size so pages_per_wg >= 2
    max_len = blocks_per_req * block_size
    num_blocks = batch_size * blocks_per_req
    gen = torch.Generator().manual_seed(20261207 + block_size + int(kind == "fp4"))
    ctx_lens = torch.tensor(
        [max_len - 17, max_len, (blocks_per_req - 5) * block_size + 11, max_len - block_size + 3],
        dtype=torch.int32,
    )
    block_tables = torch.randperm(num_blocks, generator=gen, dtype=torch.int32).view(
        batch_size, blocks_per_req
    )
    weights = torch.randn(batch_size * next_n, heads, generator=gen)

    if kind == "fp8":
        q_cpu = (torch.randn(batch_size, next_n, heads, 128, generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        kv_fp8 = (
            torch.randn(num_blocks, block_size, 1, 128, generator=gen) * 0.5
        ).to(torch.float8_e4m3fn)
        kv_sc = torch.pow(
            2.0, (torch.arange(num_blocks * block_size) % 5 - 2).float()
        ).view(num_blocks, block_size, 1, 1)
        kv_raw = torch.empty((num_blocks, block_size * 132), dtype=torch.uint8)
        kv_raw[:, : block_size * 128] = kv_fp8.view(torch.uint8).reshape(
            num_blocks, block_size * 128
        )
        kv_raw[:, block_size * 128 :] = kv_sc.view(torch.uint8).reshape(
            num_blocks, block_size * 4
        )
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), None)
        kv_in = kv_raw.view(num_blocks, block_size, 1, 132).to(SMALL_HEADS_DEVICE)
    else:
        q_cpu = torch.randint(
            0, 256, (batch_size, next_n, heads, 64), generator=gen, dtype=torch.uint8
        )
        qs_cpu = torch.randint(
            125, 130, (batch_size, next_n, heads, 4), generator=gen, dtype=torch.uint8
        )
        kv_d = torch.randint(
            0, 256, (num_blocks, block_size, 1, 64), generator=gen, dtype=torch.uint8
        )
        kv_s = torch.randint(
            125, 130, (num_blocks, block_size, 1, 4), generator=gen, dtype=torch.uint8
        )
        kv_raw = torch.empty((num_blocks, block_size * 68), dtype=torch.uint8)
        kv_raw[:, : block_size * 64] = kv_d.reshape(num_blocks, block_size * 64)
        kv_raw[:, block_size * 64 :] = kv_s.reshape(num_blocks, block_size * 4)
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), qs_cpu.to(SMALL_HEADS_DEVICE))
        kv_in = kv_raw.view(num_blocks, block_size, 1, 68).to(SMALL_HEADS_DEVICE)

    meta = get_paged_mqa_logits_metadata(ctx_lens.to(SMALL_HEADS_DEVICE), block_size, 64)
    out = fp8_fp4_paged_mqa_logits(
        q_in,
        kv_in,
        weights.to(SMALL_HEADS_DEVICE),
        ctx_lens.to(SMALL_HEADS_DEVICE),
        block_tables.to(SMALL_HEADS_DEVICE),
        meta,
        max_len,
        clean_logits=True,
    ).cpu()

    # Check chunk boundaries, first/middle/last pages, and partial tail mask.
    sample_blocks = [0, 1, 63, 64, 127, 128, blocks_per_req - 6, blocks_per_req - 2, blocks_per_req - 1]
    for b in range(batch_size):
        c = int(ctx_lens[b])
        for lb in sample_blocks:
            pb = int(block_tables[b, lb])
            start = lb * block_size
            end = start + block_size
            if kind == "fp8":
                k_blk = kv_fp8[pb].reshape(block_size, 128).float()
                s_blk = kv_sc[pb].reshape(block_size)
                ref_blk = (
                    torch.einsum("nhd,md->nhm", q_cpu[b].float(), k_blk).relu()
                    * weights[b * next_n : (b + 1) * next_n, :, None]
                ).sum(dim=1) * s_blk[None, :]
            else:
                k_blk = _unpack_bdpas_mxfp4(
                    kv_d[pb].reshape(block_size, 64), kv_s[pb].reshape(block_size, 4)
                ).float()
                q_b = _unpack_bdpas_mxfp4(q_cpu[b], qs_cpu[b]).float()
                ref_blk = (
                    torch.einsum("nhd,md->nhm", q_b, k_blk).relu()
                    * weights[b * next_n : (b + 1) * next_n, :, None]
                ).sum(dim=1)
            for t in range(next_n):
                lim = c - next_n + t + 1
                row_slice = out[b * next_n + t, start:end]
                valid_cnt = max(0, min(block_size, lim - start))
                if valid_cnt > 0:
                    torch.testing.assert_close(
                        row_slice[:valid_cnt], ref_blk[t, :valid_cnt], **_MQA_LOGITS_TOL[kind]
                    )
                if valid_cnt < block_size:
                    assert torch.isneginf(row_slice[valid_cnt:]).all().item()


@_REQUIRES_XPU
@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("block_size", [64, 128])
def test_paged_mqa_logits_empty_batch(kind, block_size):
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    heads, next_n, max_len = 32, 6, block_size * 4
    ctx_lens = torch.empty((0,), dtype=torch.int32, device=SMALL_HEADS_DEVICE)
    block_tables = torch.empty((0, 4), dtype=torch.int32, device=SMALL_HEADS_DEVICE)
    weights = torch.empty((0, heads), dtype=torch.float32, device=SMALL_HEADS_DEVICE)
    if kind == "fp8":
        q_in = (
            torch.empty((0, next_n, heads, 128), dtype=torch.float8_e4m3fn, device=SMALL_HEADS_DEVICE),
            None,
        )
        kv_in = torch.empty((1, block_size, 1, 132), dtype=torch.uint8, device=SMALL_HEADS_DEVICE)
    else:
        q_in = (
            torch.empty((0, next_n, heads, 64), dtype=torch.uint8, device=SMALL_HEADS_DEVICE),
            torch.empty((0, next_n, heads, 4), dtype=torch.uint8, device=SMALL_HEADS_DEVICE),
        )
        kv_in = torch.empty((1, block_size, 1, 68), dtype=torch.uint8, device=SMALL_HEADS_DEVICE)
    meta = get_paged_mqa_logits_metadata(ctx_lens, block_size, 64)
    out = fp8_fp4_paged_mqa_logits(
        q_in, kv_in, weights, ctx_lens, block_tables, meta, max_len, clean_logits=True
    )
    assert out.shape == (0, max_len)


@_REQUIRES_XPU
@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("block_size", [64, 128])
def test_paged_mqa_logits_spec_decode_xpugraph(kind, block_size):
    """Verifies XPUGraph capture/replay for multi-page spec-decode kernels."""
    from deepklox.mqa_logits_interface import (
        fp8_fp4_paged_mqa_logits,
        get_paged_mqa_logits_metadata,
    )

    batch_size, heads, next_n = 4, 32, 6
    blocks_per_req = 200  # forces pages_per_wg > 1
    max_len = blocks_per_req * block_size
    num_blocks = batch_size * blocks_per_req
    gen = torch.Generator().manual_seed(20261208 + block_size + int(kind == "fp4"))

    ctx_cpu_1 = torch.tensor(
        [max_len - 13, max_len, (blocks_per_req - 3) * block_size + 7, max_len - block_size + 5],
        dtype=torch.int32,
    )
    ctx_cpu_2 = torch.tensor(
        [block_size * 2 + 9, max_len - 29, max_len, (blocks_per_req - 7) * block_size + 19],
        dtype=torch.int32,
    )
    bt_cpu_1 = torch.randperm(num_blocks, generator=gen, dtype=torch.int32).view(
        batch_size, blocks_per_req
    )
    bt_cpu_2 = torch.randperm(num_blocks, generator=gen, dtype=torch.int32).view(
        batch_size, blocks_per_req
    )
    w_cpu_1 = torch.randn(batch_size * next_n, heads, generator=gen)
    w_cpu_2 = torch.randn(batch_size * next_n, heads, generator=gen)

    if kind == "fp8":
        q_cpu = (torch.randn(batch_size, next_n, heads, 128, generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
        kv_fp8 = (
            torch.randn(num_blocks, block_size, 1, 128, generator=gen) * 0.5
        ).to(torch.float8_e4m3fn)
        kv_sc = torch.pow(
            2.0, (torch.arange(num_blocks * block_size) % 5 - 2).float()
        ).view(num_blocks, block_size, 1, 1)
        kv_raw = torch.empty((num_blocks, block_size * 132), dtype=torch.uint8)
        kv_raw[:, : block_size * 128] = kv_fp8.view(torch.uint8).reshape(
            num_blocks, block_size * 128
        )
        kv_raw[:, block_size * 128 :] = kv_sc.view(torch.uint8).reshape(
            num_blocks, block_size * 4
        )
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), None)
        kv_in = kv_raw.view(num_blocks, block_size, 1, 132).to(SMALL_HEADS_DEVICE)
    else:
        q_cpu = torch.randint(
            0, 256, (batch_size, next_n, heads, 64), generator=gen, dtype=torch.uint8
        )
        qs_cpu = torch.randint(
            125, 130, (batch_size, next_n, heads, 4), generator=gen, dtype=torch.uint8
        )
        kv_d = torch.randint(
            0, 256, (num_blocks, block_size, 1, 64), generator=gen, dtype=torch.uint8
        )
        kv_s = torch.randint(
            125, 130, (num_blocks, block_size, 1, 4), generator=gen, dtype=torch.uint8
        )
        kv_raw = torch.empty((num_blocks, block_size * 68), dtype=torch.uint8)
        kv_raw[:, : block_size * 64] = kv_d.reshape(num_blocks, block_size * 64)
        kv_raw[:, block_size * 64 :] = kv_s.reshape(num_blocks, block_size * 4)
        q_in = (q_cpu.to(SMALL_HEADS_DEVICE), qs_cpu.to(SMALL_HEADS_DEVICE))
        kv_in = kv_raw.view(num_blocks, block_size, 1, 68).to(SMALL_HEADS_DEVICE)

    ctx_dev = ctx_cpu_1.to(SMALL_HEADS_DEVICE)
    bt_dev = bt_cpu_1.to(SMALL_HEADS_DEVICE)
    w_dev = w_cpu_1.to(SMALL_HEADS_DEVICE)
    meta = get_paged_mqa_logits_metadata(ctx_dev, block_size, 64)

    # Warmup before graph capture.
    _ = fp8_fp4_paged_mqa_logits(
        q_in, kv_in, w_dev, ctx_dev, bt_dev, meta, max_len, clean_logits=True
    )
    torch.xpu.synchronize()

    g = torch.xpu.XPUGraph()
    with torch.xpu.graph(g):
        out_dev = fp8_fp4_paged_mqa_logits(
            q_in, kv_in, w_dev, ctx_dev, bt_dev, meta, max_len, clean_logits=True
        )

    sample_blocks = [0, 2, 64, 128, blocks_per_req - 4, blocks_per_req - 1]

    def check_output(ctx_cpu, bt_cpu, w_cpu):
        torch.xpu.synchronize()
        out_cpu = out_dev.cpu()
        for b in range(batch_size):
            c = int(ctx_cpu[b])
            for lb in sample_blocks:
                pb = int(bt_cpu[b, lb])
                start = lb * block_size
                end = start + block_size
                if kind == "fp8":
                    k_blk = kv_fp8[pb].reshape(block_size, 128).float()
                    s_blk = kv_sc[pb].reshape(block_size)
                    ref_blk = (
                        torch.einsum("nhd,md->nhm", q_cpu[b].float(), k_blk).relu()
                        * w_cpu[b * next_n : (b + 1) * next_n, :, None]
                    ).sum(dim=1) * s_blk[None, :]
                else:
                    k_blk = _unpack_bdpas_mxfp4(
                        kv_d[pb].reshape(block_size, 64), kv_s[pb].reshape(block_size, 4)
                    ).float()
                    q_b = _unpack_bdpas_mxfp4(q_cpu[b], qs_cpu[b]).float()
                    ref_blk = (
                        torch.einsum("nhd,md->nhm", q_b, k_blk).relu()
                        * w_cpu[b * next_n : (b + 1) * next_n, :, None]
                    ).sum(dim=1)
                for t in range(next_n):
                    lim = c - next_n + t + 1
                    row_slice = out_cpu[b * next_n + t, start:end]
                    valid_cnt = max(0, min(block_size, lim - start))
                    if valid_cnt > 0:
                        torch.testing.assert_close(
                            row_slice[:valid_cnt], ref_blk[t, :valid_cnt], **_MQA_LOGITS_TOL[kind]
                        )
                    if valid_cnt < block_size:
                        assert torch.isneginf(row_slice[valid_cnt:]).all().item()

    g.replay()
    check_output(ctx_cpu_1, bt_cpu_1, w_cpu_1)

    # Mutate inputs in-place and verify second replay reflects the new inputs.
    ctx_dev.copy_(ctx_cpu_2)
    bt_dev.copy_(bt_cpu_2)
    w_dev.copy_(w_cpu_2)
    g.replay()
    check_output(ctx_cpu_2, bt_cpu_2, w_cpu_2)



