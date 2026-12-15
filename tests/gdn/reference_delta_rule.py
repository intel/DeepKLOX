# Copyright (c) 2023 by FlashInfer team.
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
# Adapted from FlashInfer tests/gdn/reference_delta_rule.py (https://github.com/flashinfer-ai/flashinfer);
# modified by Intel to run on XPU. See third-party-programs.txt.
#
# Pure PyTorch reference implementations for GDN (Gated Delta Network) attention.
# These are used to verify the XPU kernel outputs.

import functools
import os
from typing import Optional

import torch
import torch.nn.functional as F

# Host thread cap for the references. torch defaults to one OpenMP thread per
# physical core, but these references issue many small ops in a serial loop
# and stop benefiting from more threads well before that: past this cap, the
# fork/join overhead costs more than the extra parallelism saves. Override
# with the env var below if a given host needs a different value.
_REF_THREADS = int(os.environ.get("DEEPKLOX_GDN_REF_THREADS", "16"))


def _host_threads(fn):
    """Run a reference with at most _REF_THREADS intra-op threads, then restore."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        prev = torch.get_num_threads()
        if _REF_THREADS <= 0 or prev <= _REF_THREADS:
            return fn(*args, **kwargs)
        torch.set_num_threads(_REF_THREADS)
        try:
            return fn(*args, **kwargs)
        finally:
            torch.set_num_threads(prev)

    return wrapper


# The rank-1 state update runs a few batch rows at a time, so that its k (x) v
# temporary stays at most this size. A full-size temporary is a fresh
# allocation of up to GBs on every step, faulted in and unmapped again, which
# cost more than the arithmetic.
_OUTER_CHUNK_BYTES = 8 << 20


def _add_outer_(h: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """h += k (x) v in place, for h [B, H, K, V], k [B, H, K] and v [B, H, V].

    Bit for bit the same as h + k.unsqueeze(-1) * v.unsqueeze(-2).
    """
    row_bytes = h.numel() // max(1, h.size(0)) * h.element_size()
    rows = max(1, _OUTER_CHUNK_BYTES // max(1, row_bytes))
    for b0 in range(0, h.size(0), rows):
        b1 = b0 + rows
        h[b0:b1].add_(k[b0:b1].unsqueeze(-1) * v[b0:b1].unsqueeze(-2))
    return h


def exclusive_cumsum(a: list[int]):
    r = [0]
    for v in a:
        r.append(r[-1] + v)
    return r


# The q/k L2-norm epsilon of the GDN kernels (gate_math::eps).
L2NORM_EPS = 1e-6


def qk_l2norm(x: torch.Tensor, eps: float = L2NORM_EPS) -> torch.Tensor:
    """x * rsqrt(sum(x^2) + eps) over the last dim, in x's dtype: the norm the
    GDN ops apply to q and k."""
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def gdn_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The GDN gating of the raw projections a, b [..., HV] in ``dtype``: the
    exp-space decay exp(-exp(A_log) * softplus(a + dt_bias)) and beta =
    sigmoid(b). A_log and dt_bias [HV] broadcast over the last dim."""
    sp = F.softplus(
        a.to(dtype) + dt_bias.to(dtype),
        beta=softplus_beta,
        threshold=softplus_threshold,
    )
    return torch.exp(-torch.exp(A_log.to(dtype)) * sp), torch.sigmoid(b.to(dtype))


def causal_conv1d_ref(
    x: torch.Tensor,
    history: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    silu: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Depthwise causal conv1d of one sequence, token-major, in the inputs'
    dtype: x [T, dim] after history [W - 1, dim] (oldest first), weight
    [dim, W], bias [dim]. Returns y [T, dim] (SiLU applied if ``silu``) and the
    next history, the last W - 1 rows of history and x."""
    width = weight.size(1)
    n = x.size(0)
    full = torch.cat([history, x], 0)
    y = sum(full[j : j + n] * weight[:, j] for j in range(width))
    if bias is not None:
        y = y + bias
    if silu:
        y = F.silu(y)
    return y, full[full.size(0) - (width - 1) :]


def matmul(a: torch.Tensor, b: torch.Tensor):
    # The blockwise reference runs in fp32; a half-precision operand is a caller bug.
    assert a.dtype in (torch.float32, torch.float64), a.dtype
    assert b.dtype in (torch.float32, torch.float64), b.dtype
    return a @ b


def identity_add_strict_lower_diagonal(m: torch.Tensor):
    SIZE = m.size(-1)
    assert m.size(-2) == SIZE
    with torch.device(m.device):
        m = m.clone()
        mask = torch.arange(SIZE).unsqueeze(1) <= torch.arange(SIZE)
        m[:, mask] = 0.0
        m = m + torch.eye(SIZE).unsqueeze(0)
    return m


def to_logspace_Gamma_and_gamma(alpha_HS: torch.Tensor, epsilon=1e-10):
    g = torch.log(alpha_HS + epsilon)
    cu_g = torch.cumsum(g, dim=-1)
    cu_g_HSS = cu_g.unsqueeze(2) - cu_g.unsqueeze(1)
    cu_g_HS1 = cu_g.unsqueeze(2)
    return cu_g_HSS, cu_g_HS1


def _linear_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    qk_weight: torch.Tensor,
) -> torch.Tensor:
    num_qo_heads = q.shape[1]
    num_kv_heads = k.shape[1]
    assert num_qo_heads == num_kv_heads
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)

    scores = matmul(q, k.transpose(-2, -1))

    seq_len = q.size(-2)
    mask = torch.tril(
        torch.ones(num_qo_heads, seq_len, seq_len, dtype=q.dtype, device=q.device)
    )
    M = qk_weight.clone()
    M[mask == 0.0] = 0.0

    masked_scores = scores * M
    out = matmul(masked_scores, v)
    out = out.transpose(0, 1)
    return out


@_host_threads
@torch.inference_mode
def blockwise_delta_rule(
    q: torch.Tensor,  # [total_seq_len, num_qo_heads, head_size]
    k: torch.Tensor,  # [total_seq_len, num_kv_heads, head_size]
    v: torch.Tensor,  # [total_seq_len, num_kv_heads, head_size]
    seq_lens: list[int],
    alpha: torch.Tensor | None = None,
    beta: torch.Tensor | None = None,
    block_size: int = 32,
    scale_factor=1.0,
    state_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference blockwise delta rule for prefill verification."""
    total_seqlen = q.size(0)
    num_q_heads = q.size(1)
    num_k_heads = k.size(1)
    num_v_heads = v.size(1)
    num_sab_heads = max(num_q_heads, num_v_heads)
    head_size = q.size(2)

    if alpha is None:
        alpha = torch.ones(
            total_seqlen, num_sab_heads, dtype=torch.float32, device=q.device
        )
    if beta is None:
        beta = torch.ones(
            total_seqlen, num_sab_heads, dtype=torch.float32, device=q.device
        )

    if num_q_heads > num_v_heads:  # GQA
        num_qkv_heads = num_q_heads
        k = k.repeat_interleave(num_q_heads // num_k_heads, dim=1)
        v = v.repeat_interleave(num_q_heads // num_v_heads, dim=1)
    else:  # GVA
        num_qkv_heads = num_v_heads
        q = q.repeat_interleave(num_v_heads // num_q_heads, dim=1)
        k = k.repeat_interleave(num_v_heads // num_k_heads, dim=1)

    kv = torch.zeros(
        (len(seq_lens), num_sab_heads, head_size, head_size),
        dtype=state_dtype,
        device=q.device,
    )
    output = torch.zeros_like(q)

    seq_offset = exclusive_cumsum(seq_lens)
    for seq_idx, seq_start in enumerate(seq_offset[:-1]):
        seq_end = seq_offset[seq_idx + 1]
        blk_offset = seq_start
        state_HKV = torch.zeros(
            (num_sab_heads, head_size, head_size), dtype=state_dtype, device=q.device
        )
        while blk_offset < seq_end:
            is_full_block = seq_end - blk_offset >= block_size
            valid_len = block_size if is_full_block else seq_end - blk_offset
            o_t = output[blk_offset : min(seq_end, blk_offset + block_size)]
            if is_full_block:
                q_SHQ = q[blk_offset : blk_offset + block_size]
                k_SHK = k[blk_offset : blk_offset + block_size]
                v_SHV = v[blk_offset : blk_offset + block_size]
                alpha_SH = alpha[blk_offset : blk_offset + block_size]
                beta_SH = beta[blk_offset : blk_offset + block_size]
            else:
                q_SHQ = torch.zeros(
                    (block_size, num_qkv_heads, head_size),
                    dtype=q.dtype,
                    device=q.device,
                )
                k_SHK = torch.zeros(
                    (block_size, num_qkv_heads, head_size),
                    dtype=k.dtype,
                    device=k.device,
                )
                v_SHV = torch.zeros(
                    (block_size, num_qkv_heads, head_size),
                    dtype=v.dtype,
                    device=v.device,
                )
                alpha_SH = torch.ones(
                    block_size, num_sab_heads, dtype=alpha.dtype, device=alpha.device
                )
                beta_SH = torch.zeros(
                    block_size, num_sab_heads, dtype=beta.dtype, device=beta.device
                )
                q_SHQ[:valid_len] = q[blk_offset:seq_end]
                k_SHK[:valid_len] = k[blk_offset:seq_end]
                v_SHV[:valid_len] = v[blk_offset:seq_end]
                alpha_SH[:valid_len] = alpha[blk_offset:seq_end]
                beta_SH[:valid_len] = beta[blk_offset:seq_end]

            alpha_HS = alpha_SH.transpose(0, 1)
            beta_HS1 = beta_SH.transpose(0, 1).unsqueeze(2)
            Gamma_HSS, gamma_HS1 = to_logspace_Gamma_and_gamma(alpha_HS)
            block_gamma = gamma_HS1[:, [valid_len - 1], :]

            q_HSQ = q_SHQ.transpose(0, 1)
            k_HSK = k_SHK.transpose(0, 1)
            v_HSV = v_SHV.transpose(0, 1)

            IKK = identity_add_strict_lower_diagonal(
                beta_HS1 * torch.exp(Gamma_HSS) * matmul(k_HSK, k_HSK.transpose(-2, -1))
            )
            T = torch.inverse(IKK) * beta_HS1.transpose(1, 2)
            T = T.to(q.dtype)
            u_HSV = matmul(T, v_HSV)
            w_HSK = matmul(T, torch.exp(gamma_HS1) * k_HSK)
            new_v_HSV = u_HSV - matmul(
                w_HSK.to(torch.float32), state_HKV.to(torch.float32)
            ).to(u_HSV.dtype)

            o_inter = (
                matmul(
                    torch.exp(gamma_HS1) * q_HSQ.to(torch.float32),
                    state_HKV.to(torch.float32),
                )
                .transpose(0, 1)
                .to(q.dtype)
            )
            o_intra = _linear_attention(
                q_SHQ, k_SHK, new_v_HSV.transpose(0, 1), qk_weight=torch.exp(Gamma_HSS)
            )

            if is_full_block:
                o_t[:] = scale_factor * (o_inter + o_intra)
            else:
                o_t[:] = scale_factor * (o_inter + o_intra)[: o_t.shape[0]]

            inc_HKV = matmul(
                (torch.exp(block_gamma - gamma_HS1) * k_HSK)
                .transpose(-2, -1)
                .to(torch.float32),
                new_v_HSV.to(torch.float32),
            )
            state_HKV = (
                torch.exp(block_gamma) * state_HKV.to(torch.float32) + inc_HKV
            ).to(state_dtype)

            blk_offset += block_size

        kv[seq_idx, :, :, :] = state_HKV

    return output, kv


@_host_threads
@torch.inference_mode
def decode_delta_rule(
    q: torch.Tensor,  # [B, num_q_heads, K]
    k: torch.Tensor,  # [B, num_k_heads, K]
    v: torch.Tensor,  # [B, num_v_heads, V]
    state: torch.Tensor,  # [B, num_heads, K, V]
    A_log: torch.Tensor,  # [num_heads]
    a: torch.Tensor,  # [B, num_heads]
    dt_bias: torch.Tensor,  # [num_heads]
    b: torch.Tensor,  # [B, num_heads]
    scale_factor: float = 1.0,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_l2_norm: bool = True,
    state_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference single-step decode with GDN formula.

    Following the Triton kernel logic:
        1. g = -exp(A_log) * softplus(a + dt_bias)
        2. beta = sigmoid(b)
        3. L2 norm q, k (if enabled)
        4. h *= exp(g)
        5. v_new = v - k^T @ h
        6. v_new *= beta
        7. h += k @ v_new^T
        8. o = q^T @ h
    """
    B = q.size(0)
    num_q_heads = q.size(1)
    num_k_heads = k.size(1)
    num_v_heads = v.size(1)
    K = q.size(2)

    device = q.device
    dtype = torch.float32

    A_log = A_log.to(dtype).to(device)
    a = a.to(dtype).to(device)
    dt_bias = dt_bias.to(dtype).to(device)
    b = b.to(dtype).to(device)

    decay, beta_val = gdn_gates(
        a, b, A_log, dt_bias, softplus_beta, softplus_threshold, dtype
    )

    # Expand heads for GQA/GVA
    if num_k_heads < num_v_heads:
        k = k.repeat_interleave(num_v_heads // num_k_heads, dim=1)
    if num_q_heads < num_v_heads:
        q = q.repeat_interleave(num_v_heads // num_q_heads, dim=1)
    elif num_q_heads > num_v_heads:
        q = q.reshape(B, num_v_heads, num_q_heads // num_v_heads, K).mean(dim=2)
        if num_k_heads == num_q_heads:
            k = k.reshape(B, num_v_heads, num_k_heads // num_v_heads, K).mean(dim=2)

    q = q.to(dtype)
    k = k.to(dtype)
    v = v.to(dtype)
    state = state.to(dtype)

    if use_l2_norm:
        q = qk_l2norm(q)
        k = qk_l2norm(k)

    q = q * scale_factor

    # Every (batch, head) pair is independent, so all of them take the step at
    # once as batched [1, K] x [K, V] products, instead of B * num_heads Python
    # iterations of one small product each.
    h_state = state.to(torch.float32) * decay[..., None, None]
    v_new = v - torch.matmul(k.unsqueeze(-2), h_state).squeeze(-2)
    v_new = v_new * beta_val[..., None]
    h_state = _add_outer_(h_state, k, v_new)
    output = torch.matmul(q.unsqueeze(-2), h_state).squeeze(-2)
    new_state = h_state.to(state_dtype)

    return output, new_state


@_host_threads
@torch.inference_mode
def verify_delta_rule(
    q: torch.Tensor,  # [B, T, num_q_heads, K]
    k: torch.Tensor,  # [B, T, num_k_heads, K]
    v: torch.Tensor,  # [B, T, num_v_heads, V]
    state: torch.Tensor,  # [B, num_heads, K, V]
    A_log: torch.Tensor,  # [num_heads]
    a: torch.Tensor,  # [B, T, num_heads]
    dt_bias: torch.Tensor,  # [num_heads]
    b: torch.Tensor,  # [B, T, num_heads]
    scale_factor: float = 1.0,
    softplus_beta: float = 1.0,
    softplus_threshold: float = 20.0,
    use_l2_norm: bool = True,
    cache_intermediate_states: bool = False,
    state_dtype: torch.dtype = torch.float32,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Reference multi-token (verify mode) delta rule for MTP verification, on
    the inputs' device. Gates, norms, the step and the output run in
    ``compute_dtype``; the state is held in ``state_dtype`` between tokens."""
    B, T, num_q_heads, K = q.shape
    _, _, num_k_heads, _ = k.shape
    _, _, num_v_heads, V = v.shape
    num_heads = state.shape[1]

    if num_q_heads != num_heads:
        assert num_heads % num_q_heads == 0
        q = q.repeat_interleave(num_heads // num_q_heads, dim=2)

    if num_k_heads != num_heads:
        assert num_heads % num_k_heads == 0
        k = k.repeat_interleave(num_heads // num_k_heads, dim=2)

    q = q.to(compute_dtype)
    k = k.to(compute_dtype)
    v = v.to(compute_dtype)
    state = state.to(compute_dtype)
    g, beta_val = gdn_gates(
        a, b, A_log, dt_bias, softplus_beta, softplus_threshold, compute_dtype
    )

    if use_l2_norm:
        q = qk_l2norm(q)
        k = qk_l2norm(k)

    q = q * scale_factor

    output = torch.zeros(B, T, num_heads, V, dtype=compute_dtype, device=q.device)
    current_state = state.clone().to(state_dtype)

    if cache_intermediate_states:
        # Deliberately uninitialized, not zeros: the loop below writes every
        # (b, t) slot, so this is safe, and a bug that skips a write leaves
        # visible garbage here instead of a zero that could spuriously match
        # a kernel bug that also produces zero.
        intermediate_states = torch.empty(
            B, T, num_heads, K, V, dtype=state_dtype, device=q.device
        )
    else:
        intermediate_states = None

    # Only the token loop is a recurrence; (batch, head) pairs are independent,
    # so each token is one batched step over all of them (see decode_delta_rule).
    # current_state is this function's own copy, so with state_dtype ==
    # compute_dtype the step updates it in place instead of allocating a new
    # state per token.
    for t in range(T):
        h_state = current_state.to(compute_dtype)
        h_state.mul_(g[:, t][..., None, None])
        v_new = v[:, t] - torch.matmul(k[:, t].unsqueeze(-2), h_state).squeeze(-2)
        v_new = v_new * beta_val[:, t][..., None]
        _add_outer_(h_state, k[:, t], v_new)
        output[:, t] = torch.matmul(q[:, t].unsqueeze(-2), h_state).squeeze(-2)
        current_state = h_state.to(state_dtype)

        if cache_intermediate_states:
            intermediate_states[:, t] = current_state

    return output, current_state, intermediate_states


@_host_threads
def verify_delta_rule_varlen(
    q: torch.Tensor,  # [total, num_q_heads, K]
    k: torch.Tensor,  # [total, num_k_heads, K]
    v: torch.Tensor,  # [total, HV, V]
    a: torch.Tensor,  # [total, HV]
    b: torch.Tensor,  # [total, HV]
    A_log: torch.Tensor,  # [HV]
    dt_bias: torch.Tensor,  # [HV]
    seq_lens: list[int],
    scale: float,
    start: torch.Tensor | None = None,  # [N, HV, V, K]
    use_l2_norm: bool = True,
    cache_intermediate_states: bool = False,
    compute_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor] | None]:
    """verify_delta_rule over each packed sequence, on the CPU and all in
    ``compute_dtype`` (state included), from ``start`` in the kernels'
    [N, HV, V, K] layout (any dtype; None: zeros). Returns the outputs
    [total, HV, V], the final states [N, HV, V, K] and, with
    cache_intermediate_states, per sequence the state after each token
    [n, HV, V, K] (else None)."""
    hv, V, K = v.size(1), v.size(2), q.size(2)
    # One copy to the host per input; the loop then only slices host tensors.
    q, k, v, a, b = (t.cpu().to(compute_dtype) for t in (q, k, v, a, b))
    A_log, dt_bias = A_log.cpu(), dt_bias.cpu()
    if start is not None:
        start = start.cpu().to(compute_dtype)
    outs, finals, steps, first = [], [], [], 0
    for s, n in enumerate(seq_lens):
        rows = slice(first, first + n)
        first += n
        st = (
            torch.zeros(1, hv, K, V)
            if start is None
            else start[s : s + 1].transpose(-1, -2)
        )
        o, f, inter = verify_delta_rule(
            q=q[rows][None],
            k=k[rows][None],
            v=v[rows][None],
            state=st,
            A_log=A_log,
            a=a[rows][None],
            dt_bias=dt_bias,
            b=b[rows][None],
            scale_factor=scale,
            use_l2_norm=use_l2_norm,
            cache_intermediate_states=cache_intermediate_states,
            state_dtype=compute_dtype,
            compute_dtype=compute_dtype,
        )
        outs.append(o[0])
        finals.append(f[0].transpose(-1, -2))
        if cache_intermediate_states:
            steps.append(inter[0].transpose(-1, -2))
    return (
        torch.cat(outs),
        torch.stack(finals),
        steps if cache_intermediate_states else None,
    )
