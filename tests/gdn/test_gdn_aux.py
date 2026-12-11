# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

from contextlib import contextmanager

import pytest
import torch
import torch.nn.functional as F

from deepklox.gdn_interface import (
    causal_conv1d_fn,
    causal_conv1d_update,
    fused_gdn_gating,
    prepack_causal_conv1d_weight,
)

from ..utils import get_scope_params, get_test_scope
from .reference_delta_rule import causal_conv1d_ref, qk_l2norm
from deepklox import _C

# Skip, rather than fail, in a deepklox build without the gdn kernel group.
pytestmark = pytest.mark.skipif(
    not hasattr(_C, "causal_conv1d_fn"),
    reason="causal_conv1d_fn needs a deepklox build with the gdn kernel group",
)


@contextmanager
def _conv_call_context(op, states, unsupported=True):
    """Unsupported Xe3p calls must raise without changing the state pool."""
    reject = bool(_C.is_xe3p()) and unsupported
    if reject:
        original = states.clone()
        with pytest.raises(RuntimeError, match=f"{op} on Xe3p supports"):
            yield True
        assert torch.equal(states, original)
    else:
        yield False


# ============================================================================
# Test scope parameters
#
# ``full`` scope runs the complete case matrix below. ``ci`` scope is a minimal
# smoke subset (one runnable case per test). Select the scope with the
# DEEPKLOX_KERNEL_TEST_SCOPE=ci|full environment variable.
# ============================================================================

_CONV_PREFILL_HEADS = [
    # nq != nk -> falls back to the scalar launch_prefill kernel.
    (2, 1, 2, 32, 32, 16),
    # Qwen3.5 geometry: each 128-channel q/k head is one SLM channel tile;
    # v contributes two additional tiles per k head.
    (1, 1, 2, 128, 128, 128),
]

# The tile search tests 16 candidate sequences per round: batches of 17 and 33
# put owners past the first 16; over 256 sequences need a second round.
_SUB_GROUP_SIZE = 16
_PAST_ONE_ROUND_BATCHES = [
    _SUB_GROUP_SIZE + 1,
    2 * _SUB_GROUP_SIZE + 1,
    _SUB_GROUP_SIZE * (_SUB_GROUP_SIZE + 3),
]

# (nq, nk, nv, dq, dk, dv) of the single-token option tests: the GDN heads, and
# the smallest, which put every channel block in its own output.
_SINGLE_TOKEN_HEADS = {"gdn": (2, 2, 6, 128, 128, 128), "one_block_per_output": (1, 1, 1, 32, 32, 32)}
# As many tokens as sequences, but not one each.
_NOT_ALL_ONE_TOKEN_LENGTHS = {"empty_and_two": [1] * 6 + [0, 2] + [1] * 13,
                              "one_long": [0] * 20 + [21]}


FULL_SCOPE_PARAMS = {
    "test_fused_gdn_gating": {
        "dtype": [torch.float32, torch.float16, torch.bfloat16],
        "param_dtype": [torch.float32, torch.float16, torch.bfloat16],
        "shape": [(1, 1), (17, 8), (513, 32)],
        "softplus_beta,softplus_threshold": [(1.0, 20.0), (0.5, 8.0)],
    },
    "test_causal_conv1d_prefill": {
        "dtype": [torch.float32, torch.bfloat16],
        "activation": [None, "silu"],
        "normalize": [False, True],
        "x_layout": ["channel_major", "feature_contig"],
        "states_layout": ["contig", "strided"],
        "heads": _CONV_PREFILL_HEADS,
    },
    "test_causal_conv1d_prefill_nosplit": {
        "dtype": [torch.float32, torch.bfloat16],
        "activation": [None, "silu"],
        "normalize": [False, True],
        "x_layout": ["channel_major", "feature_contig"],
        "states_layout": ["contig", "strided"],
        "heads": _CONV_PREFILL_HEADS,
    },
    "test_causal_conv1d_prefill_chunk_aligned": {
        "width": [2, 4, 8],
        "activation": [None, "silu"],
        "normalize": [False, True],
        "x_layout": ["feature_contig", "row_slice"],
        "indexed": [True, False],
        "prepacked": [True, False],
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_prefill_state_edges": {
        "width": [2, 4, 5, 6, 7, 8],
        "normalize": [False, True],
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_prefill_batch_past_one_lookup_round": {
        "batch": _PAST_ONE_ROUND_BATCHES,
        "normalize": [False, True],
        "carry": [False, True],
    },
    "test_causal_conv1d_prefill_initial_state_and_slots": {
        "initial": ["none", "all", "mixed"],
        "slots": ["sequence", "indexed", "indexed_pad"],
        "normalize": [False, True],
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_prefill_single_tokens": {
        "batch": [1, 7, 64, 256],
        "initial": ["none", "mixed"],
        "slots": ["sequence", "indexed", "indexed_pad"],
        "pool_layout": ["packed", "padded"],
    },
    "test_causal_conv1d_prefill_single_token_options": {
        "heads": list(_SINGLE_TOKEN_HEADS),
        "activation": ["silu", None],
        "use_bias": [True, False],
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_prefill_single_token_batch_not_all_one_token": {
        "lengths": list(_NOT_ALL_ONE_TOKEN_LENGTHS),
        "initial": ["none", "mixed"],
    },
    "test_causal_conv1d_prefill_single_tokens_kernel": {
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_update": {
        "rank": [2, 3],
        "normalize": [False, True],
        "states_layout": ["contig", "strided"],
    },
    "test_causal_conv1d_update_spec": {
        "normalize": [False, True],
        "num_accepted": [[1, 1, 1], [1, 3, 4], [4, 2, 1]],
    },
    "test_causal_conv1d_update_spec_varlen": {
        "normalize": [False, True],
        "seq_lens": [[1, 4, 2], [4, 1, 3], [2, 2, 2]],
    },
}

CI_SCOPE_PARAMS = {
    "test_fused_gdn_gating": {
        "dtype": [torch.bfloat16],
        "param_dtype": [torch.float32],
        "shape": [(17, 8)],
        "softplus_beta,softplus_threshold": [(1.0, 20.0)],
    },
    "test_causal_conv1d_prefill": {
        "dtype": [torch.bfloat16],
        "activation": ["silu"],
        "normalize": [True],
        "x_layout": ["channel_major"],
        "states_layout": ["contig"],
        "heads": [(1, 1, 2, 128, 128, 128)],
    },
    "test_causal_conv1d_prefill_nosplit": {
        "dtype": [torch.bfloat16],
        "activation": ["silu"],
        "normalize": [True],
        "x_layout": ["channel_major"],
        "states_layout": ["contig"],
        "heads": [(1, 1, 2, 128, 128, 128)],
    },
    # The served vLLM case: silu, fused q/k L2 norm, x a view of a wider
    # in_proj row, indexed state slots, and the weight prepacked at load.
    "test_causal_conv1d_prefill_chunk_aligned": {
        "width": [4],
        "activation": ["silu"],
        "normalize": [True],
        "x_layout": ["row_slice"],
        "indexed": [True],
        "prepacked": [True],
        "state_dtype": [torch.bfloat16, torch.float32],
    },
    "test_causal_conv1d_prefill_state_edges": {
        "width": [4],
        "normalize": [True],
        "state_dtype": [torch.float32],
    },
    # Batch 33 with the norm and a carried state; full scope adds round two.
    "test_causal_conv1d_prefill_batch_past_one_lookup_round": {
        "batch": [_PAST_ONE_ROUND_BATCHES[1]],
        "normalize": [True],
        "carry": [True],
    },
    # Mixed has_initial_state through an indexed table with a pad slot, both
    # pool dtypes.
    "test_causal_conv1d_prefill_initial_state_and_slots": {
        "initial": ["mixed"],
        "slots": ["indexed_pad"],
        "normalize": [True],
    },
    # A batch of 64 single tokens with and without has_initial_state, in a
    # padded pool through an indexed table with pad slots.
    "test_causal_conv1d_prefill_single_tokens": {
        "batch": [64],
        "slots": ["indexed_pad"],
        "pool_layout": ["padded"],
    },
    "test_causal_conv1d_prefill_single_token_options": {
        "activation": ["silu"],
        "use_bias": [True],
        "state_dtype": [torch.bfloat16],
    },
    "test_causal_conv1d_prefill_single_token_batch_not_all_one_token": {
        "initial": ["mixed"],
    },
    "test_causal_conv1d_update": {
        "rank": [3],
        "normalize": [True],
        "states_layout": ["contig"],
    },
    "test_causal_conv1d_update_spec": {
        "normalize": [True],
        "num_accepted": [[1, 3, 4]],
    },
    "test_causal_conv1d_update_spec_varlen": {
        "normalize": [True],
        "seq_lens": [[1, 4, 2]],
    },
}

SCOPE_PARAMS = {
    name: get_scope_params(FULL_SCOPE_PARAMS, CI_SCOPE_PARAMS, name)
    for name in FULL_SCOPE_PARAMS
}


def _split_conv_output(y, nq, nk, nv, dq, dk, dv, normalize, eps):
    q_size = nq * dq
    k_size = nk * dk
    v_size = nv * dv
    q = y[..., :q_size].reshape(*y.shape[:-1], nq, dq)
    k = y[..., q_size:q_size + k_size].reshape(*y.shape[:-1], nk, dk)
    v = y[..., q_size + k_size:q_size + k_size + v_size].reshape(
        *y.shape[:-1], nv, dv
    )
    if normalize:
        q = qk_l2norm(q.float(), eps)
        k = qk_l2norm(k.float(), eps)
    return q, k, v


def _make_states(pool, dim, state_len, dtype, layout):
    # Logical shape is always [pool, dim, state_len].
    if layout == "contig":
        # Fully contiguous: strides (dim*state_len, state_len, 1).
        return torch.randn(pool, dim, state_len, dtype=dtype, device="xpu")
    # Non-contiguous view mimicking vLLM's real paged ``as_strided`` conv-state
    # cache. That cache is not a simple transpose: it is a slice into a larger
    # KV pool where every axis carries padding, so the three strides are
    # mutually independent and none equals the dense value. We reproduce that by
    # over-allocating a padded buffer laid out as
    #   [pool + pad_pool, state_len + pad_pos, dim + pad_dim]
    # then slicing to the logical extents and transposing the last two axes to
    # land on the logical [pool, dim, state_len]. The result has:
    #   stride(0) = (state_len + pad_pos) * (dim + pad_dim)  <- padded page pitch
    #               (rows are NOT tightly packed; there is a gap between slots)
    #   stride(1) = 1                                        <- old dim axis
    #   stride(2) = dim + pad_dim                            <- padded, != 1
    # The arbitrary/sparse ``cache_indices`` used by the tests then jump across
    # these padded page pitches, exercising exactly the addressing the kernel
    # must do for the paged cache.
    pad_pool, pad_dim, pad_pos = 2, 5, 3
    buf = torch.randn(
        pool + pad_pool, state_len + pad_pos, dim + pad_dim,
        dtype=dtype, device="xpu",
    )
    states = buf[:pool, :state_len, :dim].transpose(1, 2)
    assert states.shape == (pool, dim, state_len)
    assert not states.is_contiguous()
    assert states.stride(1) == 1 and states.stride(2) == dim + pad_dim
    assert states.stride(0) == (state_len + pad_pos) * (dim + pad_dim)
    return states


def _reference_conv_sequence(x, state, weight, bias, activation):
    # x: [T, D], state: [D, W-1]; returns y [T, D] and the final state [D, W-1].
    y, history = causal_conv1d_ref(
        x.float(), state.float().transpose(0, 1), weight.float(),
        None if bias is None else bias.float(), silu=activation is not None,
    )
    return y, history.transpose(0, 1)


_SP = SCOPE_PARAMS["test_fused_gdn_gating"]


@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("param_dtype", _SP["param_dtype"])
@pytest.mark.parametrize("shape", _SP["shape"])
@pytest.mark.parametrize(
    "softplus_beta,softplus_threshold", _SP["softplus_beta,softplus_threshold"]
)
def test_fused_gdn_gating(dtype, param_dtype, shape, softplus_beta, softplus_threshold):
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(0)
    num_heads = shape[1]
    # A_log / dt_bias may be passed as fp32/fp16/bf16; the op upcasts internally.
    A_log = (torch.randn(num_heads, dtype=torch.float32, device="xpu") * 0.2).to(
        param_dtype
    )
    dt_bias = (torch.randn(num_heads, dtype=torch.float32, device="xpu") * 0.2).to(
        param_dtype
    )
    a = torch.randn(shape, dtype=dtype, device="xpu") * 4.0
    b = torch.randn(shape, dtype=dtype, device="xpu") * 4.0

    g, beta = fused_gdn_gating(
        A_log, a, b, dt_bias, softplus_beta, softplus_threshold
    )

    x = a.float() + dt_bias.float()
    softplus = F.softplus(
        x, beta=softplus_beta, threshold=softplus_threshold
    )
    expected_g = torch.exp(-torch.exp(A_log.float()) * softplus)
    expected_beta = torch.sigmoid(b.float())

    assert g.dtype == torch.float32
    assert beta.dtype == torch.float32
    torch.testing.assert_close(g, expected_g, atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(beta, expected_beta, atol=2e-6, rtol=2e-5)


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill"]


@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("activation", _SP["activation"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("x_layout", _SP["x_layout"])
@pytest.mark.parametrize("states_layout", _SP["states_layout"])
@pytest.mark.parametrize(
    "heads",
    _SP["heads"],
    ids=["fallback", "tiled"],
)
def test_causal_conv1d_prefill(
    dtype, activation, normalize, x_layout, states_layout, heads
):
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(1)
    nq, nk, nv, dq, dk, dv = heads
    dim = nq * dq + nk * dk + nv * dv
    lengths = [2, 5, 1]
    starts = torch.tensor([0, 2, 7, 8], dtype=torch.int32, device="xpu")
    cache_indices = torch.tensor([3, 0, 2], dtype=torch.int32, device="xpu")
    has_state = torch.tensor([True, False, True], dtype=torch.bool, device="xpu")
    if x_layout == "channel_major":
        # Contiguous [dim, tokens] (strides [tokens, 1]).
        x = torch.randn(dim, sum(lengths), dtype=dtype, device="xpu")
    else:
        # Transposed feature-contiguous view [dim, tokens] (strides [1, dim]),
        # matching how vLLM passes mixed_qkv.transpose(0, 1) into the kernel.
        x = torch.randn(
            sum(lengths), dim, dtype=dtype, device="xpu"
        ).transpose(0, 1)
    weight = torch.randn(dim, 4, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    states = _make_states(4, dim, 3, dtype, states_layout)
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_fn", states, True) as reject:
        actual = causal_conv1d_fn(
            x, weight, bias, activation, states, cache_indices, has_state, starts,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )
    if reject:
        return

    expected_y = []
    expected_states = original_states.float().clone()
    offset = 0
    for seq, length in enumerate(lengths):
        slot = int(cache_indices[seq])
        initial = original_states[slot].float()
        if not bool(has_state[seq]):
            initial = torch.zeros_like(initial)
        y, final_state = _reference_conv_sequence(
            x[:, offset:offset + length].transpose(0, 1),
            initial, weight, bias, activation,
        )
        expected_y.append(y)
        if length:
            expected_states[slot] = final_state
        offset += length
    expected = _split_conv_output(
        torch.cat(expected_y), nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    atol = 2e-5 if dtype == torch.float32 else 1.5e-2
    rtol = 2e-5 if dtype == torch.float32 else 1.5e-2
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.float(), want.float(), atol=atol, rtol=rtol)
    torch.testing.assert_close(
        states.float(), expected_states, atol=atol, rtol=rtol
    )


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_chunk_aligned"]


@pytest.mark.parametrize("width", _SP["width"])
@pytest.mark.parametrize("activation", _SP["activation"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("x_layout", _SP["x_layout"])
@pytest.mark.parametrize("indexed", _SP["indexed"])
@pytest.mark.parametrize("prepacked", _SP["prepacked"])
@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("lengths", [[128, 64, 192], [61, 128, 200], [1, 1, 1],
                                      [64, 0, 91], [126, 3660, 2], [16] * 3])
def test_causal_conv1d_prefill_chunk_aligned(
    width, activation, normalize, x_layout, indexed, prepacked, state_dtype, lengths
):
    """Split prefill in the layout Xe3p serves from the sycl-tla conv front-end.

    bf16, arbitrary sequence lengths, 32-channel-aligned heads with
    kv_ratio 3 (Qwen3.8 per card), and vLLM's conv state: the transpose of a
    dense [pool, W - 1, dim] allocation, in bf16 or in float32 (the serving
    layout that keeps the conv cache in fp32; Xe3p reads that history rounded
    to bf16, within the tolerance below, and writes the inputs back exactly).
    ``row_slice`` reads x out of a wider projection row, as mixed_qkv is when
    it is a view of in_proj output.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if state_dtype is not torch.bfloat16 and not _C.is_xe3p():
        pytest.skip("a float32 conv state next to bf16 x is served on Xe3p only")

    torch.manual_seed(7)
    nq = nk = 2
    nv, dq, dk, dv = 6, 128, 128, 128
    dim = nq * dq + nk * dk + nv * dv
    dtype = torch.bfloat16
    total = sum(lengths)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    starts = torch.tensor(bounds, dtype=torch.int32, device="xpu")
    pool, taps = 5, width - 1
    if indexed:
        cache_indices = torch.tensor([4, 0, 2], dtype=torch.int32, device="xpu")
        has_state = torch.tensor([True, False, True], dtype=torch.bool, device="xpu")
    else:
        cache_indices = has_state = None
    if x_layout == "feature_contig":
        x = torch.randn(total, dim, dtype=dtype, device="xpu").transpose(0, 1)
    else:
        proj = torch.randn(total, dim + 256, dtype=dtype, device="xpu")
        x = proj[:, :dim].transpose(0, 1)
    weight = torch.randn(dim, width, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    states = torch.randn(pool, taps, dim, dtype=state_dtype, device="xpu").transpose(1, 2)
    assert states.stride(1) == 1
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_fn", states, width == 8 and normalize) as reject:
        actual = causal_conv1d_fn(
            x, weight, bias, activation, states, cache_indices, has_state, starts,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
            weight_tap_major=prepack_causal_conv1d_weight(weight) if prepacked else None,
        )
    if reject:
        return

    # The reference runs on the host: its per-token loop would be a few
    # small kernels per token on the device, slow in CI.
    x_host, weight_host, bias_host = x.cpu(), weight.cpu(), bias.cpu()
    expected_y = []
    states_host = original_states.float().cpu()
    expected_states = states_host.clone()
    offset = 0
    for seq, length in enumerate(lengths):
        slot = int(cache_indices[seq]) if indexed else seq
        initial = states_host[slot]
        if indexed and not bool(has_state[seq]):
            initial = torch.zeros_like(initial)
        y, final_state = _reference_conv_sequence(
            x_host[:, offset:offset + length].transpose(0, 1),
            initial, weight_host, bias_host, activation,
        )
        expected_y.append(y)
        if length:
            expected_states[slot] = final_state
        offset += length
    expected = _split_conv_output(
        torch.cat(expected_y), nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(
            got.float().cpu(), want.float(), atol=1.5e-2, rtol=1.5e-2
        )
    # The write-back is exact in either pool dtype: each sequence's last taps
    # are its bf16 inputs, and a sequence shorter than the taps carries its old
    # taps forward unrounded (the [1, 1, 1] lengths are that case).
    assert torch.equal(states.float().cpu(), expected_states)
    if indexed:
        # Slots 1 and 3 are not in cache_indices and must survive bit-exact.
        for slot in (1, 3):
            assert torch.equal(states[slot], original_states[slot])


def _padded_conv_pool(pool, dim, taps, dtype):
    """A legal paged pool [pool, dim, taps] (channel stride 1): taps 32 elements
    and slots 64 elements further apart than packed, both 16 B / 64 B multiples."""
    tap = dim + 32
    slot = taps * tap + 64
    buf = torch.randn(pool * slot, dtype=torch.float32, device="xpu").to(dtype)
    return buf.as_strided((pool, dim, taps), (slot, 1, tap)), buf


def _check_conv_fn_slots(lengths, slot_ids, init_mask, pool, normalize, state_dtype,
                         heads=(2, 2, 6, 128, 128, 128), pool_layout="packed",
                         activation="silu", use_bias=True, tol=1.5e-2):
    """Runs causal_conv1d_fn on a packed batch and checks q/k/v, every slot and
    (for a padded pool) the padding against an independent reference."""
    torch.manual_seed(5)
    nq, nk, nv, dq, dk, dv = heads
    dim = nq * dq + nk * dk + nv * dv
    width, dtype = 4, torch.bfloat16
    taps = width - 1
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    starts = torch.tensor(bounds, dtype=torch.int32, device="xpu")
    cache_indices = (None if slot_ids is None
                     else torch.tensor(slot_ids, dtype=torch.int32, device="xpu"))
    has_state = (None if init_mask is None
                 else torch.tensor(init_mask, dtype=torch.bool, device="xpu"))
    x = torch.randn(bounds[-1], dim, dtype=dtype, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1 if use_bias else None
    buf = None
    if pool_layout == "padded":
        states, buf = _padded_conv_pool(pool, dim, taps, state_dtype)
    else:
        states = torch.randn(pool, taps, dim, dtype=state_dtype, device="xpu").transpose(1, 2)
    original_states = states.clone()
    original_buf = None if buf is None else buf.clone()

    actual = causal_conv1d_fn(
        x, weight, bias, activation, states, cache_indices, has_state, starts,
        apply_qkv_split=True,
        num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
        head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
    )

    x_host, weight_host = x.cpu(), weight.cpu()
    bias_host = None if bias is None else bias.cpu()
    states_host = original_states.float().cpu()
    expected_states = states_host.clone()
    expected_y = []
    for seq, length in enumerate(lengths):
        offset = bounds[seq]
        slot = seq if slot_ids is None else slot_ids[seq]
        if slot == -1:
            expected_y.append(torch.zeros(length, dim))
            continue
        start = states_host[slot]
        if init_mask is not None and not init_mask[seq]:
            start = torch.zeros_like(start)
        y, final_state = _reference_conv_sequence(
            x_host[:, offset:offset + length].transpose(0, 1),
            start, weight_host, bias_host, activation,
        )
        expected_y.append(y)
        if length > 0:
            expected_states[slot] = final_state
    expected = _split_conv_output(
        torch.cat(expected_y), nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(got.float().cpu(), want.float(), atol=tol, rtol=tol)
    # Exact in either pool dtype: the new taps are bf16 inputs or old taps
    # carried forward; unused and pad slots keep their old values.
    assert torch.equal(states.float().cpu(), expected_states)
    if buf is not None:
        in_pool = torch.zeros(buf.numel(), dtype=torch.bool, device="xpu")
        in_pool.as_strided(states.shape, states.stride()).fill_(True)
        assert torch.equal(buf[~in_pool], original_buf[~in_pool]), "pool padding was written"


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_initial_state_and_slots"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("slots", _SP["slots"])
@pytest.mark.parametrize("initial", _SP["initial"])
def test_causal_conv1d_prefill_initial_state_and_slots(initial, slots, normalize, state_dtype):
    """Which history each sequence starts from, and which slot it writes.

    has_initial_state=None reads every sequence's slot history (``initial=none``);
    a mask zero-pads the start of the sequences it marks False. Without
    cache_indices sequence s uses slot s. A slot of -1 is a padded sequence: its
    rows are zero and no slot is written. A length-2 sequence (fewer inputs than
    the 3 taps) carries part of its start history into the new state.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p() and (state_dtype is not torch.bfloat16 or slots == "indexed_pad"):
        pytest.skip("a float32 pool and the -1 pad slot are served on Xe3p only")
    slot_ids = {"sequence": None, "indexed": [4, 0, 5, 2],
                "indexed_pad": [4, -1, 5, 2]}[slots]
    init_mask = {"none": None, "all": [True] * 4,
                 "mixed": [True, False, False, True]}[initial]
    _check_conv_fn_slots([61, 2, 128, 9], slot_ids, init_mask, 6, normalize, state_dtype)


def _single_token_slots(batch, slots):
    """Slot ids of a batch: None (slot s), a permutation of 2 .. batch + 1, or
    the same with every third sequence (from the second) a -1 pad."""
    if slots == "sequence":
        return None
    ids = [batch + 1 - s for s in range(batch)]
    if slots == "indexed_pad":
        ids = [-1 if s % 3 == 1 else i for s, i in enumerate(ids)]
    return ids


def _single_token_mask(batch, initial):
    return None if initial == "none" else [s % 2 == 0 for s in range(batch)]


# Output tolerance of the single-token tests.
SINGLE_TOKEN_TOL = 2e-2


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_single_tokens"]


@pytest.mark.parametrize("pool_layout", _SP["pool_layout"])
@pytest.mark.parametrize("slots", _SP["slots"])
@pytest.mark.parametrize("initial", _SP["initial"])
@pytest.mark.parametrize("batch", _SP["batch"])
def test_causal_conv1d_prefill_single_tokens(batch, initial, slots, pool_layout):
    """One token per sequence, no fused norm: q, k and v come from the
    single-token kernel. has_initial_state=None reads every slot's history."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3p only")
    _check_conv_fn_slots([1] * batch, _single_token_slots(batch, slots),
                         _single_token_mask(batch, initial), batch + 2, False,
                         torch.bfloat16, pool_layout=pool_layout, tol=SINGLE_TOKEN_TOL)


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_single_token_options"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize("use_bias", _SP["use_bias"])
@pytest.mark.parametrize("activation", _SP["activation"])
@pytest.mark.parametrize("heads", _SP["heads"])
def test_causal_conv1d_prefill_single_token_options(heads, activation, use_bias, state_dtype):
    """Activation, bias and pool dtype on a batch of single tokens; the smallest
    heads put every channel block in its own output. A float32 pool runs the
    general kernel."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3p only")
    batch = 21
    _check_conv_fn_slots([1] * batch, _single_token_slots(batch, "indexed_pad"), None,
                         batch + 2, False, state_dtype, heads=_SINGLE_TOKEN_HEADS[heads], pool_layout="padded",
                         activation=activation, use_bias=use_bias, tol=SINGLE_TOKEN_TOL)


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_single_token_batch_not_all_one_token"]


@pytest.mark.parametrize("initial", _SP["initial"])
@pytest.mark.parametrize("lengths", _SP["lengths"])
def test_causal_conv1d_prefill_single_token_batch_not_all_one_token(lengths, initial):
    """As many tokens as sequences, but not one each: the per-row path, with
    has_initial_state=None reading every history and a pad slot."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3p only")
    lengths = _NOT_ALL_ONE_TOKEN_LENGTHS[lengths]
    batch = len(lengths)
    _check_conv_fn_slots(lengths, _single_token_slots(batch, "indexed_pad"),
                         _single_token_mask(batch, initial), batch + 2, False,
                         torch.bfloat16, pool_layout="padded", tol=SINGLE_TOKEN_TOL)


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_single_tokens_kernel"]


@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
def test_causal_conv1d_prefill_single_tokens_kernel(state_dtype):
    """A bf16 pool runs the single-token kernel, a float32 pool the general one."""
    if not torch.xpu.is_available() or not _C.is_xe3p():
        pytest.skip("Xe3p only")
    from torch.profiler import ProfilerActivity, profile

    nq = nk = 2
    nv, d = 6, 128
    dim, batch = (nq + nk + nv) * d, 64
    x = torch.randn(batch, dim, dtype=torch.bfloat16, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, 4, dtype=torch.bfloat16, device="xpu") * 0.2
    states, _ = _padded_conv_pool(batch, dim, 3, state_dtype)
    starts = torch.arange(batch + 1, dtype=torch.int32, device="xpu")
    with profile(activities=[ProfilerActivity.XPU]) as prof:
        causal_conv1d_fn(
            x, weight, None, "silu", states, None, None, starts, apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=d, head_k_dim=d, head_v_dim=d, apply_l2norm=False,
        )
        torch.xpu.synchronize()
    names = {e.name for e in prof.events()}
    if not any("CausalConv1d" in n for n in names):
        pytest.skip("the profiler records no XPU kernel names in this build")
    single = any("CausalConv1dFwdSingleTokenKernel" in n for n in names)
    assert single == (state_dtype is torch.bfloat16), sorted(names)


@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("normalize", [False, True])
def test_causal_conv1d_prefill_float32_pool_matches_bf16_pool(width, normalize):
    """A float32 pool holding bf16-representable history gives the same q, k, v
    bit for bit as the bf16 pool of those values, and writes the same pool back:
    the float32 history is rounded to bf16 before it is convolved, and the
    tolerance of the reference comparisons could not tell that apart."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p():
        pytest.skip("a float32 conv state next to bf16 x is served on Xe3p only")
    if width == 8 and normalize:
        pytest.skip("width 8 with the fused norm is declined on Xe3p")

    torch.manual_seed(11)
    nq = nk = 2
    nv, dq, dk, dv = 6, 128, 128, 128
    dim = nq * dq + nk * dk + nv * dv
    lengths = [61, 1, 200]
    starts = torch.tensor([0, 61, 62, 262], dtype=torch.int32, device="xpu")
    cache_indices = torch.tensor([4, 0, 2], dtype=torch.int32, device="xpu")
    has_state = torch.tensor([True, True, False], dtype=torch.bool, device="xpu")
    x = torch.randn(262, dim, dtype=torch.bfloat16, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=torch.bfloat16, device="xpu") * 0.1
    pool_bf16 = torch.randn(5, width - 1, dim, dtype=torch.bfloat16, device="xpu").transpose(1, 2)
    pool_f32 = pool_bf16.transpose(1, 2).float().transpose(1, 2)
    assert pool_f32.stride(1) == 1 and pool_f32.dtype is torch.float32

    outs = []
    for pool in (pool_bf16, pool_f32):
        outs.append(causal_conv1d_fn(
            x, weight, bias, "silu", pool, cache_indices, has_state, starts,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        ))
    for a, b in zip(*outs):
        assert torch.equal(a, b)
    assert torch.equal(pool_f32, pool_bf16.float())


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_state_edges"]


@pytest.mark.parametrize("width", _SP["width"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("state_dtype", _SP["state_dtype"])
@pytest.mark.parametrize(
    "lengths",
    [[1, 2, 3, 4, 5, 6, 7], [8, 9, 15, 16, 17], [1] * 64, [5, 0, 70, 2]],
    ids=["shorter_than_taps", "tile_edges", "one_token_x64", "empty_and_pad_slot"],
)
def test_causal_conv1d_prefill_state_edges(width, normalize, state_dtype, lengths):
    """The prefill conv state after sequences that end inside the first token
    tile (8 tokens, 16 with the fused norm), on its edge or past it, sequences
    shorter than the taps, an empty sequence and a pad slot.

    The new state is a copy of inputs and old taps, so it must match the
    reference bit-exact in either pool dtype; a float32 pool holds values bf16
    cannot represent, so an old tap carried forward through bf16 would show.
    Slots no sequence owns, and the pad slot's sequence, leave the pool
    unchanged.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if state_dtype is not torch.bfloat16 and not _C.is_xe3p():
        pytest.skip("a float32 conv state next to bf16 x is served on Xe3p only")

    torch.manual_seed(11)
    nq = nk = 2
    nv, dq, dk, dv = 6, 128, 128, 128
    dim = nq * dq + nk * dk + nv * dv
    dtype = torch.bfloat16
    pad_slot_id = -1
    num_seqs = len(lengths)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    starts = torch.tensor(bounds, dtype=torch.int32, device="xpu")
    pool, taps = num_seqs + 2, width - 1
    # Slots in reverse order, so a sequence's slot is not its index; the last
    # sequence of the empty/pad case is not cached.
    slots = [pool - 1 - seq for seq in range(num_seqs)]
    if 0 in lengths:
        slots[-1] = pad_slot_id
    cache_indices = torch.tensor(slots, dtype=torch.int32, device="xpu")
    has_state = torch.tensor(
        [seq % 2 == 0 for seq in range(num_seqs)], dtype=torch.bool, device="xpu"
    )
    x = torch.randn(bounds[-1], dim, dtype=dtype, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    states = torch.randn(pool, taps, dim, dtype=state_dtype, device="xpu").transpose(1, 2)
    if state_dtype is torch.float32:
        assert not torch.equal(states, states.bfloat16().float())
    original_states = states.clone()

    # Width 8 with the fused norm is rejected on Xe3p (its register bound).
    with _conv_call_context("causal_conv1d_fn", states, width == 8 and normalize) as reject:
        actual = causal_conv1d_fn(
            x, weight, bias, "silu", states, cache_indices, has_state, starts,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )
    if reject:
        return

    x_host, weight_host, bias_host = x.cpu(), weight.cpu(), bias.cpu()
    states_host = original_states.float().cpu()
    expected_states = states_host.clone()
    expected_y = []
    for seq, length in enumerate(lengths):
        offset = bounds[seq]
        if slots[seq] == pad_slot_id:
            continue
        initial = states_host[slots[seq]]
        if not bool(has_state[seq]):
            initial = torch.zeros_like(initial)
        y, final_state = _reference_conv_sequence(
            x_host[:, offset:offset + length].transpose(0, 1),
            initial, weight_host, bias_host, "silu",
        )
        expected_y.append((offset, y))
        if length:
            expected_states[slots[seq]] = final_state

    assert torch.equal(states.float().cpu(), expected_states)
    for offset, y in expected_y:
        if not len(y):
            continue
        want = _split_conv_output(y, nq, nk, nv, dq, dk, dv, normalize, 1e-6)
        for got, ref in zip(actual, want):
            torch.testing.assert_close(
                got[offset:offset + len(y)].float().cpu(), ref.float(),
                atol=1.5e-2, rtol=1.5e-2,
            )


def _ragged_lengths(batch):
    """Lengths 1..150 with every seventh sequence empty; sequence 0 has 1 token."""
    return [0 if b % 7 == 3 else 1 + (b * 37) % 150 for b in range(batch)]


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_batch_past_one_lookup_round"]


@pytest.mark.parametrize("carry", _SP["carry"], ids=lambda c: "carry" if c else "cold")
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("batch", _SP["batch"])
def test_causal_conv1d_prefill_batch_past_one_lookup_round(batch, normalize, carry):
    """A packed batch of more than 16 ragged sequences, with or without each
    sequence's conv history, through a reversed slot table. bf16, split, width
    4 and 128-dim heads take the Xe3p chunk conv, whose tiles look up their
    sequence in query_start_loc one sub-group round at a time."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(batch)
    nq = nk = 2
    nv, dq, dk, dv = 6, 128, 128, 128
    dim = nq * dq + nk * dk + nv * dv
    dtype = torch.bfloat16
    width = 4
    lengths = _ragged_lengths(batch)
    bounds = [0]
    for length in lengths:
        bounds.append(bounds[-1] + length)
    starts = torch.tensor(bounds, dtype=torch.int32, device="xpu")
    # Two spare slots ahead of the reversed table, which must stay untouched.
    spare = 2
    pool = batch + spare
    slots = [pool - 1 - b for b in range(batch)]
    cache_indices = torch.tensor(slots, dtype=torch.int32, device="xpu")
    has_state = torch.full((batch,), carry, dtype=torch.bool, device="xpu")
    x = torch.randn(bounds[-1], dim, dtype=dtype, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    states = torch.randn(pool, width - 1, dim, dtype=dtype, device="xpu").transpose(1, 2)
    original_states = states.clone()

    actual = causal_conv1d_fn(
        x, weight, bias, "silu", states, cache_indices, has_state, starts,
        apply_qkv_split=True,
        num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
        head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
    )

    x_host, weight_host, bias_host = x.cpu(), weight.cpu(), bias.cpu()
    states_host = original_states.float().cpu()
    expected_states = states_host.clone()
    expected_y = []
    for seq, length in enumerate(lengths):
        initial = states_host[slots[seq]]
        if not carry:
            initial = torch.zeros_like(initial)
        y, final_state = _reference_conv_sequence(
            x_host[:, bounds[seq]:bounds[seq + 1]].transpose(0, 1),
            initial, weight_host, bias_host, "silu",
        )
        expected_y.append(y)
        if length:
            expected_states[slots[seq]] = final_state
    expected = _split_conv_output(
        torch.cat(expected_y), nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(
            got.float().cpu(), want.float(), atol=1.5e-2, rtol=1.5e-2
        )
    torch.testing.assert_close(
        states.float().cpu(), expected_states, atol=1.5e-2, rtol=1.5e-2
    )
    for slot in range(spare):
        assert torch.equal(states[slot], original_states[slot])


_SP = SCOPE_PARAMS["test_causal_conv1d_prefill_nosplit"]


@pytest.mark.parametrize("dtype", _SP["dtype"])
@pytest.mark.parametrize("activation", _SP["activation"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("x_layout", _SP["x_layout"])
@pytest.mark.parametrize("states_layout", _SP["states_layout"])
@pytest.mark.parametrize(
    "heads",
    _SP["heads"],
    ids=["fallback", "tiled"],
)
def test_causal_conv1d_prefill_nosplit(
    dtype, activation, normalize, x_layout, states_layout, heads
):
    """No-split prefill: a single conv-output tensor whose physical layout
    matches x. Verifies both values and that the output layout mirrors the
    input (channel-major x -> channel-major out; feature-contiguous/channel-last
    x -> channel-last out)."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(1)
    nq, nk, nv, dq, dk, dv = heads
    q_size, k_size = nq * dq, nk * dk
    dim = q_size + k_size + nv * dv
    lengths = [2, 5, 1]
    starts = torch.tensor([0, 2, 7, 8], dtype=torch.int32, device="xpu")
    cache_indices = torch.tensor([3, 0, 2], dtype=torch.int32, device="xpu")
    has_state = torch.tensor([True, False, True], dtype=torch.bool, device="xpu")
    if x_layout == "channel_major":
        # Contiguous [dim, tokens] (strides [tokens, 1]).
        x = torch.randn(dim, sum(lengths), dtype=dtype, device="xpu")
    else:
        # Feature-contiguous view [dim, tokens] (strides [1, dim]), the layout
        # vLLM passes as mixed_qkv.transpose(0, 1).
        x = torch.randn(
            sum(lengths), dim, dtype=dtype, device="xpu"
        ).transpose(0, 1)
    weight = torch.randn(dim, 4, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    states = _make_states(4, dim, 3, dtype, states_layout)
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_fn", states, True) as reject:
        actual = causal_conv1d_fn(
            x, weight, bias, activation, states, cache_indices, has_state, starts,
            apply_qkv_split=False,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )
    if reject:
        return

    # The single-tensor output must mirror x's logical shape and physical
    # layout: the store now goes through the real output strides.
    assert actual.shape == x.shape
    assert actual.stride() == x.stride()

    eps = 1e-6
    expected_rows = []  # per token, shape [dim]
    expected_states = original_states.float().clone()
    offset = 0
    for seq, length in enumerate(lengths):
        slot = int(cache_indices[seq])
        initial = original_states[slot].float()
        if not bool(has_state[seq]):
            initial = torch.zeros_like(initial)
        y, final_state = _reference_conv_sequence(
            x[:, offset:offset + length].transpose(0, 1),
            initial, weight, bias, activation,
        )  # y: [length, dim]
        if normalize:
            q = y[:, :q_size].reshape(length, nq, dq)
            q = qk_l2norm(q, eps)
            k = y[:, q_size:q_size + k_size].reshape(length, nk, dk)
            k = qk_l2norm(k, eps)
            y = torch.cat(
                [q.reshape(length, q_size), k.reshape(length, k_size),
                 y[:, q_size + k_size:]],
                dim=-1,
            )
        expected_rows.append(y)
        if length:
            expected_states[slot] = final_state
        offset += length
    # Logical [dim, total_tokens], matching x's logical shape.
    expected = torch.cat(expected_rows).transpose(0, 1)

    atol = 2e-5 if dtype == torch.float32 else 1.5e-2
    rtol = 2e-5 if dtype == torch.float32 else 1.5e-2
    torch.testing.assert_close(
        actual.float(), expected.float(), atol=atol, rtol=rtol
    )
    torch.testing.assert_close(
        states.float(), expected_states, atol=atol, rtol=rtol
    )


_SP = SCOPE_PARAMS["test_causal_conv1d_update"]


@pytest.mark.parametrize("rank", _SP["rank"])
@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("states_layout", _SP["states_layout"])
def test_causal_conv1d_update(rank, normalize, states_layout):
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(2)
    nq, nk, nv, dq, dk, dv = 2, 1, 2, 32, 32, 16
    dim = nq * dq + nk * dk + nv * dv
    batch, tokens = 3, (1 if rank == 2 else 4)
    x_shape = (batch, dim) if rank == 2 else (batch, tokens, dim)
    x = torch.randn(x_shape, dtype=torch.bfloat16, device="xpu")
    weight = torch.randn(dim, 4, dtype=torch.bfloat16, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=torch.bfloat16, device="xpu") * 0.1
    indices = torch.tensor([4, 1, 3], dtype=torch.int32, device="xpu")
    states = _make_states(5, dim, 3, torch.bfloat16, states_layout)
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_update", states, True) as reject:
        actual = causal_conv1d_update(
            x, states, weight, bias, "silu", indices, None,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )
    if reject:
        return

    x_3d = x.unsqueeze(1) if rank == 2 else x
    expected_y = []
    expected_states = original_states.float().clone()
    for batch_idx in range(batch):
        slot = int(indices[batch_idx])
        y, final_state = _reference_conv_sequence(
            x_3d[batch_idx], original_states[slot], weight, bias, "silu"
        )
        expected_y.append(y)
        expected_states[slot] = final_state
    expected_y = torch.stack(expected_y)
    expected = _split_conv_output(
        expected_y, nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(
            got.float(), want.float(), atol=1.5e-2, rtol=1.5e-2
        )
    torch.testing.assert_close(
        states.float(), expected_states, atol=1.5e-2, rtol=1.5e-2
    )



@pytest.mark.parametrize("width", [2, 4, 8])
@pytest.mark.parametrize("activation", [None, "silu"])
@pytest.mark.parametrize("states_layout", ["vllm", "contig", "strided"])
@pytest.mark.parametrize("prepacked", [False, True])
def test_causal_conv1d_update_plain(width, activation, states_layout, prepacked):
    """Single-token plain update, [B, dim] -> [B, dim].

    ``vllm`` is the transpose of a dense [pool, W - 1, dim] allocation: unit
    channel stride with 32-channel-aligned heads, which Xe3p serves from
    sycl-tla. ``contig`` and ``strided`` are rejected.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(5)
    nq = nk = 2
    nv, dq, dk, dv = 4, 64, 64, 32
    dim = nq * dq + nk * dk + nv * dv
    batch, pool, taps = 3, 5, width - 1
    x = torch.randn(batch, dim, dtype=torch.bfloat16, device="xpu")
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=torch.bfloat16, device="xpu") * 0.1
    indices = torch.tensor([4, 1, 3], dtype=torch.int32, device="xpu")
    if states_layout == "vllm":
        states = torch.randn(
            pool, taps, dim, dtype=torch.bfloat16, device="xpu"
        ).transpose(1, 2)
        assert states.stride(1) == 1
    else:
        states = _make_states(pool, dim, taps, torch.bfloat16, states_layout)
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_update", states, states_layout != "vllm") as reject:
        actual = causal_conv1d_update(
            x, states, weight, bias, activation, indices, None,
            apply_qkv_split=False,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv,
            weight_tap_major=prepack_causal_conv1d_weight(weight) if prepacked else None,
        )
    if reject:
        return
    assert actual.shape == x.shape

    expected_states = original_states.float().clone()
    for batch_idx in range(batch):
        slot = int(indices[batch_idx])
        y, final_state = _reference_conv_sequence(
            x[batch_idx : batch_idx + 1], original_states[slot], weight, bias,
            activation,
        )
        torch.testing.assert_close(
            actual[batch_idx].float(), y[0], atol=1.5e-2, rtol=1.5e-2
        )
        expected_states[slot] = final_state
    # Slots 0 and 2 are not in `indices` and must survive bit-exact.
    torch.testing.assert_close(
        states.float(), expected_states, atol=1.5e-2, rtol=1.5e-2
    )
    for slot in (0, 2):
        assert torch.equal(states[slot], original_states[slot])


_SP = SCOPE_PARAMS["test_causal_conv1d_update_spec"]


@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("num_accepted", _SP["num_accepted"])
def test_causal_conv1d_update_spec(normalize, num_accepted):
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(3)
    nq, nk, nv, dq, dk, dv = 2, 1, 2, 32, 32, 16
    dim = nq * dq + nk * dk + nv * dv
    width = 4
    batch, num_spec = 3, 4
    # Spec conv state holds history taps + rollback room for the drafts.
    eff_state_len = (width - 1) + (num_spec - 1)
    x = torch.randn(batch, num_spec, dim, dtype=torch.bfloat16, device="xpu")
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=torch.bfloat16, device="xpu") * 0.1
    indices = torch.tensor([4, 1, 3], dtype=torch.int32, device="xpu")
    accepted = torch.tensor(num_accepted, dtype=torch.int32, device="xpu")
    states = torch.randn(5, dim, eff_state_len, dtype=torch.bfloat16, device="xpu")
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_update", states, False) as reject:
        actual = causal_conv1d_update(
            x, states, weight, bias, "silu", indices, accepted,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )
    if reject:
        return

    expected_y = []
    expected_states = original_states.float().clone()
    for batch_idx in range(batch):
        slot = int(indices[batch_idx])
        init_row = max(int(accepted[batch_idx]) - 1, 0)
        # History window starts at the last accepted position.
        history = original_states[slot][:, init_row:init_row + width - 1]
        y, _ = _reference_conv_sequence(
            x[batch_idx], history, weight, bias, "silu"
        )
        expected_y.append(y)
        # Rolled-back cache line: shifted history + freshly processed drafts.
        kept = original_states[slot].float()[
            :, init_row + 1:init_row + width - 1
        ]
        drafts = x[batch_idx].float().transpose(0, 1)
        expected_states[slot] = torch.cat([kept, drafts], dim=1)
    expected_y = torch.stack(expected_y)
    expected = _split_conv_output(
        expected_y, nq, nk, nv, dq, dk, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(
            got.float(), want.float(), atol=1.5e-2, rtol=1.5e-2
        )
    torch.testing.assert_close(
        states.float(), expected_states, atol=1.5e-2, rtol=1.5e-2
    )


_SP = SCOPE_PARAMS["test_causal_conv1d_update_spec_varlen"]


@pytest.mark.parametrize("normalize", _SP["normalize"])
@pytest.mark.parametrize("seq_lens", _SP["seq_lens"])
def test_causal_conv1d_update_spec_varlen(normalize, seq_lens):
    """Packed variable-length spec conv matches per-sequence rectangular.

    Feeds a packed ``[total_tokens, dim]`` input with a ``query_start_loc``
    delimiter (per-sequence draft counts differ) and checks both the split
    Q/K/V outputs and the rolled-back conv-state cache against a token-for-token
    rectangular reference.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    torch.manual_seed(5)
    nq, nk, nv, dq, dkd, dv = 2, 1, 2, 32, 32, 16
    dim = nq * dq + nk * dkd + nv * dv
    width = 4
    taps = width - 1
    batch = len(seq_lens)
    max_len = max(seq_lens)
    total = sum(seq_lens)
    # Cache is sized for the batch-maximum sequence (history taps + drafts - 1).
    eff_state_len = taps + max_len - 1
    cu = torch.zeros(batch + 1, dtype=torch.int32, device="xpu")
    cu[1:] = torch.tensor(seq_lens, dtype=torch.int32).cumsum(0)

    x = torch.randn(total, dim, dtype=torch.bfloat16, device="xpu")
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=torch.bfloat16, device="xpu") * 0.1
    indices = torch.tensor([4, 1, 3], dtype=torch.int32, device="xpu")
    # Rejected drafts from the previous step: reads roll back to accepted - 1.
    # A sequence's previous-round accept count cannot exceed the batch-maximum
    # length the cache is sized for, so cap the fixtures at max_len.
    accepted = torch.tensor(
        [min(1, max_len), min(3, max_len), min(2, max_len)],
        dtype=torch.int32, device="xpu",
    )
    states = torch.randn(5, dim, eff_state_len, dtype=torch.bfloat16, device="xpu")
    original_states = states.clone()

    with _conv_call_context("causal_conv1d_update", states, False) as reject:
        actual = causal_conv1d_update(
            x, states, weight, bias, "silu", indices, accepted,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dkd, head_v_dim=dv,
            apply_l2norm=normalize, l2norm_eps=1e-6,
            query_start_loc=cu,
        )
    if reject:
        return

    expected_y = []
    expected_states = original_states.float().clone()
    for batch_idx in range(batch):
        slot = int(indices[batch_idx])
        seq_len = seq_lens[batch_idx]
        init_row = max(int(accepted[batch_idx]) - 1, 0)
        x_seq = x[int(cu[batch_idx]):int(cu[batch_idx + 1])]
        # History window starts at the last accepted position.
        history = original_states[slot][:, init_row:init_row + width - 1]
        y, _ = _reference_conv_sequence(x_seq, history, weight, bias, "silu")
        expected_y.append(y)
        # Rolled-back cache line: shifted history + freshly processed drafts.
        # Only the first (taps - 1) + seq_len columns are rewritten; the tail is
        # left untouched by the kernel for sequences shorter than max_len.
        hist_rows = width - 2
        kept = original_states[slot].float()[
            :, init_row + 1:init_row + 1 + hist_rows
        ]
        drafts = x_seq.float().transpose(0, 1)
        eff = taps + seq_len - 1
        expected_states[slot][:, :eff] = torch.cat([kept, drafts], dim=1)
    expected_y = torch.cat(expected_y, dim=0)
    expected = _split_conv_output(
        expected_y, nq, nk, nv, dq, dkd, dv, normalize, 1e-6
    )

    for got, want in zip(actual, expected):
        torch.testing.assert_close(
            got.float(), want.float(), atol=1.5e-2, rtol=1.5e-2
        )
    torch.testing.assert_close(
        states.float(), expected_states, atol=1.5e-2, rtol=1.5e-2
    )


@pytest.mark.parametrize(
    "op,bad",
    [
        ("causal_conv1d_fn", bad)
        for bad in ("no_split", "no_state", "norm_eps", "channel_major",
                    "fp32", "width9", "bounds_start", "bounds_end",
                    "bounds_order", "state_base")
    ] + [
        ("causal_conv1d_update", bad)
        for bad in ("varlen", "multi_token", "fp32", "width9")
    ],
)
def test_causal_conv1d_xe3p_rejects_unsupported(op, bad, monkeypatch):
    """Exercise each mode restriction with otherwise supported head/layout data."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p():
        pytest.skip("Xe3p dispatch contract")

    nq = nk = 2
    nv, dq, dk, dv = 4, 64, 64, 32
    dim = nq * dq + nk * dk + nv * dv
    width = 9 if bad == "width9" else 4
    dtype = torch.float32 if bad == "fp32" else torch.bfloat16
    weight = torch.randn(dim, width, dtype=dtype, device="xpu")
    heads = dict(
        num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
        head_q_dim=dq, head_k_dim=dk, head_v_dim=dv,
    )

    if op == "causal_conv1d_fn":
        total = 64
        x = torch.randn(total, dim, dtype=dtype, device="xpu").transpose(0, 1)
        if bad == "channel_major":
            x = x.contiguous()
        # Packed offsets must run from 0 to total and never decrease. They are
        # checked from the query_start_loc_cpu host copy, or, without one, only
        # under DEEPKLOX_GDN_VALIDATE=1 (the bounds_end case).
        bounds = {"bounds_start": [8, 32, total], "bounds_end": [0, 32, total - 8],
                  "bounds_order": [0, 48, 16, total]}.get(bad, [0, total])
        states = torch.randn(len(bounds) - 1, width - 1, dim, dtype=dtype,
                             device="xpu").transpose(1, 2)
        if bad == "state_base":
            # Aligned strides, but the pool starts 32 B into a 64 B line.
            base_pad = 32 // states.element_size()
            flat = torch.randn(states.numel() + base_pad, dtype=dtype, device="xpu")
            states = flat[base_pad:].view(
                len(bounds) - 1, width - 1, dim).transpose(1, 2)
            assert states.data_ptr() % 64 != 0
        starts = torch.tensor(bounds, dtype=torch.int32, device="xpu")
        starts_cpu = starts.cpu() if bad in ("bounds_start", "bounds_order") else None
        if bad == "bounds_end":
            monkeypatch.setenv("DEEPKLOX_GDN_VALIDATE", "1")
        with _conv_call_context(op, states):
            causal_conv1d_fn(
                x, weight, conv_states=None if bad == "no_state" else states,
                query_start_loc=starts, query_start_loc_cpu=starts_cpu,
                apply_qkv_split=bad != "no_split",
                apply_l2norm=bad == "norm_eps",
                l2norm_eps=1e-5 if bad == "norm_eps" else 1e-6, **heads,
            )
    else:
        tokens = 2 if bad in ("spec", "multi_token") else 1
        x = torch.randn(1, tokens, dim, dtype=dtype, device="xpu")
        state_len = width - 1 + (tokens - 1 if bad == "spec" else 0)
        states = torch.randn(1, state_len, dim, dtype=dtype,
                             device="xpu").transpose(1, 2)
        accepted = torch.ones(1, dtype=torch.int32, device="xpu") if bad == "spec" else None
        starts = torch.tensor([0, 1], dtype=torch.int32, device="xpu") if bad == "varlen" else None
        with _conv_call_context(op, states):
            causal_conv1d_update(
                x[:, 0] if bad == "varlen" else x, states, weight,
                num_accepted_tokens=accepted, query_start_loc=starts,
                apply_qkv_split=bad == "split", apply_l2norm=bad == "norm",
                **heads,
            )


@pytest.mark.parametrize(
    "apply_l2norm, nk, past_int",
    [
        # 16-token fused-norm tiles: the grid's rows cross 2^31.
        (True, 2, "rows"),
        # 8-token plain tiles under 16 k-heads: the rows fit, the work-group
        # count (num_k_heads * tiles) crosses 2^31.
        (False, 16, "work_groups"),
    ],
)
def test_causal_conv1d_fn_rejects_grid_past_int(apply_l2norm, nk, past_int):
    """A batch whose conv grid has more than 2^31 - 1 rows or work-groups raises.

    The grid bound is floor(total/tile) + num_seqs tiles, computed from the
    sequence count without reading the lengths, so one 64-token sequence after
    enough empty ones crosses it.
    """
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p():
        pytest.skip("Xe3p dispatch contract")

    nq = nk
    nv, dq, dk, dv = 2 * nk, 64, 64, 32
    dim = nq * dq + nk * dk + nv * dv
    width = 4
    total = 64
    tile_tokens = 16 if apply_l2norm else 8
    int_limit = 2**31
    grid_unit = tile_tokens if past_int == "rows" else nk
    batch = int_limit // grid_unit
    tiles = total // tile_tokens + batch
    assert tiles * grid_unit >= int_limit
    if past_int == "work_groups":
        assert tiles * tile_tokens < int_limit

    x = torch.randn(total, dim, dtype=torch.bfloat16, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu")
    states = torch.randn(1, width - 1, dim, dtype=torch.bfloat16,
                         device="xpu").transpose(1, 2)
    starts = torch.zeros(batch + 1, dtype=torch.int32, device="xpu")
    starts[-1] = total
    slots = torch.zeros(batch, dtype=torch.int32, device="xpu")
    with _conv_call_context("causal_conv1d_fn", states):
        causal_conv1d_fn(
            x, weight, conv_states=states, cache_indices=slots,
            query_start_loc=starts, apply_qkv_split=True,
            apply_l2norm=apply_l2norm,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv,
        )


@pytest.mark.skipif(
    not hasattr(torch.xpu, "XPUGraph"), reason="torch.xpu graph capture unavailable"
)
@pytest.mark.parametrize("normalize", [False, True])
def test_causal_conv1d_fn_xe3p_graph_replay(normalize, monkeypatch):
    """A packed batch without query_start_loc_cpu never reads the offsets back,
    so the Xe3p call captures in an XPU graph. Each replay reads the offsets,
    slots and has_initial_state from the device: after they are rewritten in
    place (same batch and total), a replay matches a fresh eager run."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")
    if not _C.is_xe3p():
        pytest.skip("Xe3p dispatch contract")
    # The validate switch reads the offsets back, which capture rejects.
    monkeypatch.delenv("DEEPKLOX_GDN_VALIDATE", raising=False)

    torch.manual_seed(11)
    nq = nk = 2
    nv, dq, dk, dv = 6, 128, 128, 128
    dim = nq * dq + nk * dk + nv * dv
    width, dtype = 4, torch.bfloat16

    def bounds_of(lengths):
        bounds = [0]
        for length in lengths:
            bounds.append(bounds[-1] + length)
        return bounds

    # Same batch and total, so the captured grid still covers it; both inner
    # boundaries cross a 64-token chunk edge (61 -> 70, 189 -> 120), and the
    # sequences span 4 chunks at capture and 5 after.
    capture_bounds = bounds_of([61, 128, 3])
    replay_bounds = bounds_of([70, 50, 72])
    assert capture_bounds[-1] == replay_bounds[-1]
    starts = torch.tensor(capture_bounds, dtype=torch.int32, device="xpu")
    cache_indices = torch.tensor([2, 0, 1], dtype=torch.int32, device="xpu")
    has_state = torch.tensor([True, False, True], dtype=torch.bool, device="xpu")
    x = torch.randn(capture_bounds[-1], dim, dtype=dtype, device="xpu").transpose(0, 1)
    weight = torch.randn(dim, width, dtype=dtype, device="xpu") * 0.2
    bias = torch.randn(dim, dtype=dtype, device="xpu") * 0.1
    initial = torch.randn(len(capture_bounds) - 1, width - 1, dim, dtype=dtype,
                          device="xpu").transpose(1, 2)

    def run(states):
        return causal_conv1d_fn(
            x, weight, bias, "silu", states, cache_indices, has_state, starts,
            apply_qkv_split=True,
            num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
            head_q_dim=dq, head_k_dim=dk, head_v_dim=dv, apply_l2norm=normalize,
        )

    side = torch.xpu.Stream()
    side.wait_stream(torch.xpu.current_stream())
    with torch.xpu.stream(side):
        run(initial.clone())
    torch.xpu.current_stream().wait_stream(side)
    # Capture records the kernels without running them, so graph_states still
    # holds the initial state at the first replay.
    graph_states = initial.clone()
    graph = torch.xpu.XPUGraph()
    with torch.xpu.graph(graph, stream=side):
        actual = run(graph_states)

    def replay_matches_eager():
        graph.replay()
        torch.xpu.synchronize()
        eager_states = initial.clone()
        expected = run(eager_states)
        for got, ref in zip(actual, expected):
            torch.testing.assert_close(got, ref, atol=0.0, rtol=0.0)
        torch.testing.assert_close(graph_states, eager_states, atol=0.0, rtol=0.0)

    replay_matches_eager()

    starts.copy_(torch.tensor(replay_bounds, dtype=torch.int32))
    cache_indices.copy_(torch.tensor([1, 2, 0], dtype=torch.int32))
    has_state.copy_(torch.tensor([False, True, True], dtype=torch.bool))
    # The first replay rolled the state; start the second from the same one.
    graph_states.copy_(initial)
    replay_matches_eager()


@pytest.mark.parametrize(
    "bad", ["untransposed", "dtype", "noncontig"],
)
def test_causal_conv1d_rejects_bad_weight_tap_major(bad):
    """A weight_tap_major that is not weight.t().contiguous() in shape, dtype
    and layout is rejected, by both ops, before any kernel reads it."""
    if not torch.xpu.is_available():
        pytest.skip("XPU device not available")

    nq = nk = 2
    nv, dq, dk, dv = 4, 64, 64, 32
    dim = nq * dq + nk * dk + nv * dv
    width, batch = 4, 3
    weight = torch.randn(dim, width, dtype=torch.bfloat16, device="xpu")
    if bad == "untransposed":
        tap_major = weight.clone()
    elif bad == "dtype":
        tap_major = prepack_causal_conv1d_weight(weight).float()
    else:
        tap_major = weight.t()
    heads = dict(
        num_q_heads=nq, num_k_heads=nk, num_v_heads=nv,
        head_q_dim=dq, head_k_dim=dk, head_v_dim=dv,
    )
    states = torch.zeros(batch, width - 1, dim, dtype=torch.bfloat16,
                         device="xpu").transpose(1, 2)

    x = torch.randn(batch, dim, dtype=torch.bfloat16, device="xpu")
    with pytest.raises(RuntimeError, match="weight_tap_major"):
        causal_conv1d_update(
            x, states, weight, None, "silu", None, None,
            weight_tap_major=tap_major, **heads,
        )
    starts = torch.tensor([0, 64, 128, 192], dtype=torch.int32, device="xpu")
    x = torch.randn(192, dim, dtype=torch.bfloat16, device="xpu").transpose(0, 1)
    with pytest.raises(RuntimeError, match="weight_tap_major"):
        causal_conv1d_fn(
            x, weight, None, "silu", states, None, None, starts,
            apply_qkv_split=True, weight_tap_major=tap_major, **heads,
        )


# CI runs every collected case as its own process, so it
# keeps only test_causal_conv1d_prefill_chunk_aligned, the case the Xe3p
# sycl-tla conv serves, test_causal_conv1d_prefill_batch_past_one_lookup_round,
# the multi-round sequence lookup against the host reference, and
# test_causal_conv1d_prefill_state_edges, the conv state written by the conv
# kernel, each at its CI_SCOPE_PARAMS shape. Everything else is dropped before collection, so CI
# never spawns a process for it.
if get_test_scope() == "ci":
    del test_fused_gdn_gating
    del test_causal_conv1d_prefill
    del test_causal_conv1d_prefill_nosplit
    del test_causal_conv1d_update
    del test_causal_conv1d_update_plain
    del test_causal_conv1d_update_spec
    del test_causal_conv1d_update_spec_varlen
    del test_causal_conv1d_xe3p_rejects_unsupported
    del test_causal_conv1d_rejects_bad_weight_tap_major
