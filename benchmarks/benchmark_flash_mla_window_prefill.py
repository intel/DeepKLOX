# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Sliding-window MLA prefill: window kernel vs the top-k sparse prefill kernel.

Both read the same paged fp8_ds_mla cache; the sparse kernel gets each
token's window as explicit slot indices (as vLLM builds them).
"""

import argparse

import torch

from deepklox import flash_mla_window_prefill, flash_mla_with_kvcache

try:
    from benchmarks.utils import bench_gpu_time
except ModuleNotFoundError:
    from utils import bench_gpu_time

ROW_BYTES = 656
BLOCK_SIZE = 64


def make_case(s_q, ctx, h_q, window, device):
    seq_len = ctx + s_q
    pages = (seq_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    num_blocks = pages + 16
    block_table = torch.randperm(num_blocks)[:pages].to(torch.int32).view(1, -1)
    kv_cache = torch.randint(
        0, 120, (num_blocks, BLOCK_SIZE, 1, ROW_BYTES), dtype=torch.uint8
    )
    # Small positive fp32 scales and bf16 RoPE keep the scores finite.
    kv_cache[..., 512:528] = torch.full((num_blocks, BLOCK_SIZE, 1, 4), 0.01).view(
        torch.uint8
    )
    kv_cache[..., 528:] = (
        (torch.randn(num_blocks, BLOCK_SIZE, 1, 64) * 0.1)
        .to(torch.bfloat16)
        .view(torch.uint8)
    )
    q = torch.randn((s_q, h_q, 576), dtype=torch.bfloat16)

    pos = torch.arange(ctx, seq_len)
    keys = pos[:, None] - window + 1 + torch.arange(window)
    valid = keys >= 0
    slots = (
        block_table[0, keys.clamp_min(0) // BLOCK_SIZE] * BLOCK_SIZE
        + keys.clamp_min(0) % BLOCK_SIZE
    )
    # Valid slots first, as vLLM's remap with valid counts leaves them.
    order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
    indices = torch.where(valid, slots, -1).gather(1, order).to(torch.int32)
    topk_length = valid.sum(1).to(torch.int32)
    to = dict(device=device)
    return dict(
        q=q.to(**to),
        kv_cache=kv_cache.to(**to),
        block_table=block_table.to(**to),
        cu=torch.tensor([0, s_q], dtype=torch.int32, **to),
        seq_lens=torch.tensor([seq_len], dtype=torch.int32, **to),
        indices=indices.view(s_q, 1, 1, window).to(**to),
        topk_length=topk_length.to(**to),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--s-q", type=int, default=8192)
    parser.add_argument("--ctx", type=int, nargs="+", default=[0, 24576, 49152])
    parser.add_argument("--heads", type=int, nargs="+", default=[8, 16, 64])
    parser.add_argument("--window", type=int, default=512)
    args = parser.parse_args()

    device = "xpu"
    torch.manual_seed(0)
    sm_scale = 576**-0.5
    print(
        f"{'h_q':>4} {'ctx':>6} {'kernel':>8} {'ms':>8} {'TFLOPS':>7} {'vs topk':>8} "
        f"{'max|diff|':>10}"
    )
    for h_q in args.heads:
        sink = torch.randn((h_q,), dtype=torch.float32, device=device)
        for ctx in args.ctx:
            c = make_case(args.s_q, ctx, h_q, args.window, device)

            def topk_path():
                out, _ = flash_mla_with_kvcache(
                    c["q"].unsqueeze(1),
                    c["kv_cache"].view(torch.float8_e4m3fn),
                    None,
                    None,
                    512,
                    softmax_scale=sm_scale,
                    is_fp8_kvcache=True,
                    indices=c["indices"].squeeze(1),
                    attn_sink=sink,
                    topk_length=c["topk_length"],
                    is_prefill=True,
                )
                return out.squeeze(1)

            def window_path():
                return flash_mla_window_prefill(
                    c["q"],
                    c["kv_cache"],
                    c["block_table"],
                    c["cu"],
                    c["seq_lens"],
                    args.window,
                    sm_scale,
                    attn_sink=sink,
                )[0]

            ref = topk_path()
            base = None
            flops = 4 * args.s_q * h_q * args.window * (576 + 512) / 2
            runs = [("topk", topk_path), ("window", window_path)]
            for name, fn in runs:
                ms = sorted(bench_gpu_time(fn, enable_profiler=True))
                med = ms[len(ms) // 2]
                base = base or med
                diff = (fn().float() - ref.float()).abs().max().item()
                print(
                    f"{h_q:>4} {ctx:>6} {name:>8} {med:8.3f} {flops / med / 1e9:7.1f} "
                    f"{base / med:7.2f}x {diff:10.2e}"
                )


if __name__ == "__main__":
    main()
