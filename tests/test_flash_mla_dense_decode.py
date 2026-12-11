# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import argparse
import math
import random
import dataclasses
from typing import Tuple, List

import torch
from deepklox.flash_attn_interface import flash_attn_with_kvcache

from .utils import get_scope_params

@dataclasses.dataclass
class TestParam:
    b: int    # Batch size
    s_q: int  # Number of queries for one request
    s_k: int  # Seq len, or mean seq len if varlen == True
    is_varlen: bool
    is_causal: bool
    test_performance: bool = False
    have_zero_seqlen_k: bool = False
    block_size: int = 64
    h_q: int = 128    # Number of q heads
    h_kv: int = 1     # Number of kv heads
    d: int = 576      # Q/K head dim (= dv + RoPE dim)
    dv: int = 512     # V head dim
    seed: int = 0
    num_splits: int = 0   # If > 0, use this value as num_splits for MLA decode; otherwise use heuristic


def _build_correctness_cases() -> List[TestParam]:
    return [
        TestParam(b, s_q, s_k, is_varlen, is_causal, test_performance=False, have_zero_seqlen_k=False, block_size=64, h_q=h_q, h_kv=h_kv, num_splits=num_splits)
        for b in [1, 2, 6, 64]
        for s_q in [1, 2, 4]
        for s_k in [64, 140, 4096]
        for h_q in [1, 3, 22, 63, 64, 126, 128]
        for h_kv in [1, 2, 3, 8]
        for is_varlen in [False, True]
        for is_causal in [False, True]
        for num_splits in [0]
        if h_q % h_kv == 0 and h_kv == 1 and s_q == 1
    ]


def _build_performance_cases() -> List[TestParam]:
    return [
        TestParam(bs, s_q, s_k, is_varlen=True, is_causal=is_causal, test_performance=True, h_q=h_q, h_kv=1)
        for is_causal in [False, True]
        for bs in [1, 4]
        for h_q in [22, 32, 64, 128]
        for s_q in [1]
        for s_k in [1024, 2048, 3500, 4000, 4500]
    ]


def _build_simple_cases() -> List[TestParam]:
    return [
        TestParam(1, 1, 8192, is_varlen=True, is_causal=False, test_performance=True,
                  have_zero_seqlen_k=False, h_q=128, h_kv=1, num_splits=0),
    ]


DEFAULT_TEST_CASES = _build_correctness_cases()
FULL_SCOPE_PARAMS = {"test_flash_mla_dense_decode": {"t": DEFAULT_TEST_CASES}}

CI_SCOPE_TEST_CASES = _build_simple_cases()

CI_SCOPE_PARAMS = {"test_flash_mla_dense_decode": {"t": CI_SCOPE_TEST_CASES}}
ACTIVE_SCOPE_PARAMS = get_scope_params(
    FULL_SCOPE_PARAMS,
    CI_SCOPE_PARAMS,
    "test_flash_mla_dense_decode",
)
PROBE_ACTIVE_CASES = ACTIVE_SCOPE_PARAMS["t"]


def get_cos_diff(ans: torch.Tensor, ref: torch.Tensor) -> float:
    """
    Calculate the cosine diff between two tensors
    Return a float if avoid_sync is False, else return a tensor
    """
    ans, ref = ans.double(), ref.double()
    if (ref*ref).sum().item() < 1e-12:
        return 0
    denominator = (ans*ans + ref*ref).sum().item()
    sim = 2 * (ans*ref).sum().item() / denominator
    return 1 - sim


def check_is_allclose(name: str, ans: torch.Tensor, ref: torch.Tensor, abs_tol: float = 1e-5, rel_tol: float = 1e-2, cos_diff_tol: float = 1e-7, quiet: bool = False) -> bool:
    """
    Check if two tensors are close enough
    Return a bool if avoid_sync is False, else return a tensor
    """
    assert ans.shape == ref.shape, f"`{name}` Shape mismatch: {ans.shape} vs {ref.shape}"
    assert ans.dtype == ref.dtype, f"`{name}` Dtype mismatch: {ans.dtype} vs {ref.dtype}"
    
    ans = ans.clone().to(torch.float)
    ref = ref.clone().to(torch.float)

    def report_err(*args, **kwargs):
        if not quiet:
            print(*args, **kwargs)

    # Deal with anomalies
    def deal_with_anomalies(val: float):
        ref_mask = (ref == val) if (val == val) else (ref != ref)
        ans_mask = (ans == val) if (val == val) else (ans != ans)
        ref[ref_mask] = 0.0
        ans[ans_mask] = 0.0
        if not torch.equal(ref_mask, ans_mask):
            report_err(f"`{name}` Anomaly number `{val}` mismatch: {ans_mask.sum().item()} in ans but {ref_mask.sum().item()} in ref")
            return False
        return True
    
    anomalies_check_passed = True
    anomalies_check_passed &= deal_with_anomalies(float("inf"))
    anomalies_check_passed &= deal_with_anomalies(float("-inf"))
    anomalies_check_passed &= deal_with_anomalies(float("nan"))

    cos_diff = get_cos_diff(ans, ref)
    raw_abs_err = torch.abs(ans-ref)
    raw_rel_err = raw_abs_err / (torch.abs(ref)+(1e-6))
    rel_err = raw_rel_err.masked_fill(raw_abs_err<abs_tol, 0)
    abs_err = raw_abs_err.masked_fill(raw_rel_err<rel_tol, 0)
    pass_mask = (abs_err < abs_tol) | (rel_err < rel_tol)

    if not anomalies_check_passed:
        return False

    if not pass_mask.all():
        report_err(f"`{name}` mismatch")
        max_abs_err_pos: int = torch.argmax(abs_err, keepdim=True).item()
        max_rel_err_pos: int = torch.argmax(rel_err, keepdim=True).item()
        def get_pos_in_tensor(t: torch.Tensor, pos: int) -> List[int]:
            result = []
            for size in t.shape[::-1]:
                result.append(pos % size)
                pos = pos // size
            assert pos == 0
            return result[::-1]
        report_err(f"max abs err: {torch.max(abs_err).item()}: pos {get_pos_in_tensor(ans, max_abs_err_pos)}, {ans.reshape(-1)[max_abs_err_pos].item()} vs {ref.reshape(-1)[max_abs_err_pos].item()}")
        report_err(f"max rel err: {torch.max(rel_err).item()}: pos {get_pos_in_tensor(ans, max_rel_err_pos)}, {ans.reshape(-1)[max_rel_err_pos].item()} vs {ref.reshape(-1)[max_rel_err_pos].item()}")
        report_err(f"{pass_mask.sum()} out of {pass_mask.numel()} passed ({pass_mask.sum()/pass_mask.numel()*100.0:.2f}%)")
        report_err(f"Cosine diff: {cos_diff} (threshold: {cos_diff_tol})")
        return False
    else:
        if abs(cos_diff) > cos_diff_tol:
            report_err(f"`{name}` mismatch: Cosine diff too large: {cos_diff} vs {cos_diff_tol})")
            return False
        return True


def generate_test_data(t: TestParam) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generate test data from a given configuration
    Return: [cache_seqlens, q, block_table, blocked_k]
    Pay attention: This function changes the random seed
    """
    random.seed(t.seed)
    torch.manual_seed(t.seed)
    torch.xpu.manual_seed(t.seed)

    assert t.h_q % t.h_kv == 0

    cache_seqlens_cpu = torch.full((t.b,), t.s_k, dtype=torch.int32, device='cpu')
    if t.is_varlen:
        for i in range(t.b):
            cache_seqlens_cpu[i] = max(random.normalvariate(t.s_k, t.s_k / 2), t.s_q)

    if t.have_zero_seqlen_k:
        zeros_mask = torch.randn(t.b, dtype=torch.float32, device='cpu') > 0
        cache_seqlens_cpu[zeros_mask] = 0

    max_seqlen = int(cache_seqlens_cpu.max().item())
    max_seqlen_pad = ((max_seqlen + 255) // 256) * 256
    cache_seqlens = cache_seqlens_cpu.xpu()

    q = torch.randn(t.b, t.s_q, t.h_q, t.d) / 10
    q.clamp_(min=-1.0, max=1.0)

    cu_seqlens_q = torch.arange(0, t.b + 1, dtype=torch.int32)
    max_seqlen_q = t.s_q

    block_table = torch.arange(t.b * max_seqlen_pad // t.block_size, dtype=torch.int32).view(t.b, max_seqlen_pad // t.block_size)
    block_table = block_table.view(-1)[torch.randperm(block_table.numel())].view(t.b, -1)
    blocked_k = torch.randn(block_table.numel(), t.block_size, t.h_kv, t.d) / 10
    blocked_k.clamp_(min=-1.0, max=1.0)

    for i in range(t.b):
        cur_len = int(cache_seqlens_cpu[i].item())
        cur_num_blocks = (cur_len + t.block_size - 1) // t.block_size
        blocked_k[block_table[i][cur_num_blocks:]] = 0
        if cur_len % t.block_size != 0:
            blocked_k[block_table[i][cur_num_blocks - 1]][cur_len % t.block_size:] = 0
        block_table[i][cur_num_blocks:] = 2147480000
    return cache_seqlens, q.to("xpu"), cu_seqlens_q.to("xpu"), max_seqlen_q, max_seqlen, block_table.to("xpu"), blocked_k.to("xpu")


def reference_torch(
    cache_seqlens: torch.Tensor,    # [batch_size]
    block_table: torch.Tensor,      # [batch_size, ?]
    q: torch.Tensor,    # [batch_size, s_q, h_q, d]
    blocked_k: torch.Tensor,    # [?, block_size, h_kv, d]
    dv: int,
    is_causal: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    A reference implementation in PyTorch
    """

    def scaled_dot_product_attention(
        batch_idx: int,
        query: torch.Tensor,    # [h_q, s_q, d]
        kv: torch.Tensor,      # [h_kv, s_k, d]
        dv: int,
        is_causal,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_q = query.size(0)
        h_kv = kv.size(0)
        s_q = query.shape[-2]
        s_k = kv.shape[-2]
        query = query.float()
        kv = kv.float()
        if h_kv != 1:
            kv = kv.repeat_interleave(h_q // h_kv, dim=0)
        kv[kv != kv] = 0.0
        attn_weight = query @ kv.transpose(-2, -1)  # [h_q, s_q, s_k]
        if is_causal and query.size(1) > 1:
            mask = torch.ones(s_q, s_k, dtype=torch.bool)
            if is_causal:
                mask = mask.tril(diagonal=s_k - s_q)
            attn_bias = torch.zeros(s_q, s_k, dtype=torch.float)
            attn_bias.masked_fill_(mask.logical_not(), float("-inf"))
            attn_weight += attn_bias.to(q.dtype)
        attn_weight /= math.sqrt(query.size(-1))
        lse = attn_weight.logsumexp(dim=-1)  # [h_q, s_q]
        attn_weight = torch.softmax(attn_weight, dim=-1, dtype=torch.float32)
        output = attn_weight @ kv[..., :dv]    # [h_q, s_q, dv]
        # Correct for q tokens which has no attendable k
        lonely_q_mask = (lse == float("-inf"))
        output[lonely_q_mask.unsqueeze(-1).broadcast_to(h_q, s_q, dv)] = 0.0
        lse[lonely_q_mask] = float("+inf")

        return output, lse

    b, s_q, h_q, d = q.size()
    block_size = blocked_k.size(1)
    h_kv = blocked_k.size(2)
    cache_seqlens_cpu = cache_seqlens.cpu()
    out_ref = torch.empty(b, s_q, h_q, dv, dtype=torch.float32)
    lse_ref = torch.empty(b, h_q, s_q, dtype=torch.float32)
    for i in range(b):
        cur_len = int(cache_seqlens_cpu[i].item())
        cur_num_blocks =(cur_len + block_size - 1) // block_size
        cur_block_indices = block_table[i][0: cur_num_blocks]
        cur_kv = blocked_k[cur_block_indices].view(-1, h_kv, d)[:cur_len, ...]
        cur_out, cur_lse = scaled_dot_product_attention(
            i,
            q[i].transpose(0, 1),
            cur_kv.transpose(0, 1),
            dv,
            is_causal
        )
        out_ref[i] = cur_out.transpose(0, 1)
        lse_ref[i] = cur_lse
    out_ref = out_ref.to(q.dtype)
    return out_ref, lse_ref


@torch.inference_mode()
def _run_flash_mla(t: TestParam):
    print('-------------------------------')
    print(f"Running on {t}...")

    # Generating test data
    torch.xpu.synchronize()
    cache_seqlens, q, cu_seqlens_q, max_seq_q, max_seq_k, block_table, blocked_k, = generate_test_data(t)

    def run_flash_attn_with_kvcache():
        qk_nope_dim = 512 if t.d == 576 else 448
        k_cache = blocked_k[..., qk_nope_dim:]
        v_cache = blocked_k[..., :t.dv]
        num_splits = t.num_splits
        q_ = q[..., qk_nope_dim:]
        qv = q[..., :t.dv]
        return flash_attn_with_kvcache(
            q_.view(-1, q_.size(-2), q_.size(-1)), k_cache, v_cache,
            cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seq_q, max_seqlen_k=max_seq_k,
            num_splits=num_splits, qv=qv.view(-1, qv.size(-2), qv.size(-1)), page_table=block_table,
            causal=True, scheduler_metadata=None, return_softmax_lse=True
        )

    out_ans, lse_ans = run_flash_attn_with_kvcache()
    out_ans = out_ans.view(t.b, t.s_q, t.h_q, t.dv)
    lse_ans = lse_ans.view(t.b, t.s_q, t.h_q)
    lse_ans = lse_ans.transpose(1, 2)  # [batch_size, seq_len_q, num_heads] -> [batch_size, num_heads, seq_len_q]
    out_ref, lse_ref = reference_torch(cache_seqlens, block_table, q, blocked_k, t.dv, t.is_causal)
    print("real kv length: ", cache_seqlens.cpu().tolist())

    is_correct = True
    is_correct &= check_is_allclose("out", out_ans, out_ref, abs_tol=8e-4, rel_tol=2.01 / 128, cos_diff_tol=5e-6)
    is_correct &= check_is_allclose("lse", lse_ans, lse_ref, abs_tol=1e-6, rel_tol=8.01 / 65536)
    # assert is_correct
    torch.testing.assert_close(out_ans, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse_ans, lse_ref, atol=1e-3, rtol=1e-3)

    if t.test_performance:
        # warmup
        for _ in range(5):
            run_flash_attn_with_kvcache()
        torch.xpu.synchronize()

        num_iters = 100
        start_event_list = [torch.xpu.Event(enable_timing=True) for _ in range(num_iters)]
        end_event_list = [torch.xpu.Event(enable_timing=True) for _ in range(num_iters)]
        for i in range(num_iters):
            start_event_list[i].record()
            run_flash_attn_with_kvcache()
            end_event_list[i].record()
        torch.xpu.synchronize()

        time_usage = sum(
            start_event_list[i].elapsed_time(end_event_list[i])
            for i in range(num_iters)
        )
        # average time
        time_usage = time_usage / num_iters # ms

        mean_attended_seqlens = cache_seqlens.float().mean().item()
        compute_volume_flop = t.b * t.h_q * t.s_q * sum([
            2 * t.d * mean_attended_seqlens,   # Q * K^T
            2 * mean_attended_seqlens * t.dv,  # attention * V
        ])
        q_elem_size = torch.bfloat16.itemsize
        kv_token_size = t.d * torch.bfloat16.itemsize
        memory_volume_B = t.b * sum([
            t.s_q * t.h_q * (t.d * q_elem_size),    # Q
            mean_attended_seqlens * t.h_kv * kv_token_size,    # K/V
            t.s_q * t.h_q * (t.dv * q_elem_size),   # Output
        ])
        achieved_tflops = compute_volume_flop / time_usage / 1e9
        achieved_gBps = memory_volume_B / time_usage / 1e6

        print(f"{time_usage:.3f} ms, {achieved_tflops:.0f} TFLOPS, {achieved_gBps:.0f} GB/s")


def test_flash_mla(t: TestParam | None = None):
    test_cases = ACTIVE_SCOPE_PARAMS["t"] if t is None else [t]
    for test_case in test_cases:
        _run_flash_mla(test_case)


def main(torch_dtype):
    device = torch.device("xpu")
    torch.set_default_dtype(torch_dtype)
    torch.set_default_device(device)

    # corner_cases = [
    #     # Cases where some kv cache have zero length
    #     TestParam(128, 2, 4096, is_varlen=True, is_causal=is_causal, test_performance=False, have_zero_seqlen_k=True, h_q=h_q, h_kv=h_kv)
    #     for h_q in [1, 3, 9, 63, 64, 126, 128]
    #     for h_kv in [1, 2, 3, 8]
    #     for is_causal in [False, True]
    #     if h_q % h_kv == 0 and h_kv == 1
    # ]

    # testcases = simple_cases + correctness_cases
    testcases = _build_simple_cases() + _build_performance_cases()

    for testcase in testcases:
        _run_flash_mla(testcase)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dtype",
        type=str,
        choices=["bf16", "fp16"],
        default="bf16",
        help="Data type to use for testing (bf16 or fp16)",
    )

    args = parser.parse_args()

    torch_dtype = torch.bfloat16
    if args.dtype == "fp16":
        torch_dtype = torch.float16

    main(torch_dtype)
