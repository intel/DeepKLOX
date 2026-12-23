# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Cold-L2 benchmark suite for QSA MXFP4 (144 B/head) vs native BF16 (g=4, 8).

Covers four workload groups for Qwen4-35B-A3B on Intel CRI (Xe3P):
  A. Pure Decode (MTP=0): B in {1, 8, 32} x S in {1536, 8704, 33280}
  B. MTP3 Decode (32K ctx): BS in {20, 64, 128} (TP1/TP2/TP4), mtp_shared & random
  C. Pure Prefill: [1024], [1024]x8, [8192]@8K/32K, [32768]@32K (corr87 & random)
  D. Mixed Step (decode + prefill chunk), BF16-SSM page sizes (576/1920), BLNHC

Usage:
    ZE_AFFINITY_MASK=1 python benchmarks/benchmark_qsa_mxfp4.py
    ZE_AFFINITY_MASK=1 python benchmarks/benchmark_qsa_mxfp4.py --mode mxfp4 --load-bf16 bf16.json
"""

import argparse
import json
import math
import os
import statistics

import torch

import deepklox

try:
    from benchmarks.utils import bench_gpu_time
except ModuleNotFoundError:
    from utils import bench_gpu_time

PEAK_TFLOPS = 0.0  # pass --peak-tflops for roofline reporting
PEAK_BW_GBS = 0.0  # pass --peak-bw-gbs for roofline reporting
RATIO = 4
BLOCK_TOPK = 512      # topk = 2048 tokens


def make_kv(total_pages, page_size, num_kv_heads, dtype_mode, blnhc_layers=1):
    """Allocate LBNHC (blnhc_layers=1) or BLNHC (blnhc_layers=10) KV cache."""
    if dtype_mode == "bf16":
        if blnhc_layers > 1:
            buf = torch.randn(
                (total_pages, blnhc_layers, page_size, num_kv_heads, 512),
                dtype=torch.bfloat16,
                device="xpu",
            )
            view = buf[:, 0]
        else:
            buf = torch.randn(
                (total_pages, page_size, num_kv_heads, 512),
                dtype=torch.bfloat16,
                device="xpu",
            )
            view = buf
        return buf, view.split(256, dim=-1)
    if blnhc_layers > 1:
        buf = torch.randint(
            0, 255,
            (total_pages, blnhc_layers, page_size, num_kv_heads, 288),
            dtype=torch.uint8,
            device="xpu",
        )
        view = buf[:, 0]
    else:
        buf = torch.randint(
            0, 255,
            (total_pages, page_size, num_kv_heads, 288),
            dtype=torch.uint8,
            device="xpu",
        )
        view = buf
    k_v, v_v = view.split(144, dim=-1)
    # Keep inline UE8M0 scales in finite realistic range [119, 135] and zero 8B padding
    for t in (k_v, v_v):
        t[..., 128:136].random_(119, 136)
        t[..., 136:144].zero_()
    return buf, (k_v, v_v)


def make_unique_random_blocks(rows, max_blocks, block_topk, device, seed=42):
    """Sample `block_topk` distinct block IDs per row (without replacement)."""
    k = min(block_topk, max_blocks)
    g = torch.Generator(device="cpu").manual_seed(seed)
    if rows * max_blocks <= 16_000_000:
        scores = torch.rand((rows, max_blocks), generator=g)
        idx = scores.topk(k, dim=-1, largest=False).indices.to(torch.int32)
    else:
        idx = torch.empty((rows, k), dtype=torch.int32)
        for r in range(rows):
            idx[r] = torch.randperm(max_blocks, generator=g)[:k].to(torch.int32)
    if k < block_topk:
        pad = torch.full((rows, block_topk - k), -1, dtype=torch.int32)
        idx = torch.cat([idx, pad], dim=-1)
    return idx.to(device)


def make_corr87_blocks(rows, max_blocks, block_topk, device, seed=42):
    """Generate distinct block IDs per row with ~87% overlap between adjacent rows."""
    k = min(block_topk, max_blocks)
    if max_blocks <= block_topk:
        base = torch.arange(k, dtype=torch.int32)
        if k < block_topk:
            base = torch.cat([base, torch.full((block_topk - k,), -1, dtype=torch.int32)])
        return base.unsqueeze(0).expand(rows, block_topk).contiguous().to(device)

    g = torch.Generator(device="cpu").manual_seed(seed)
    perm = torch.randperm(max_blocks, generator=g).to(torch.int32)
    churn = min(max(1, int(round(k * 0.13))), max_blocks - k)
    out = torch.empty((rows, block_topk), dtype=torch.int32)
    out[0, :k] = perm[:k]
    if k < block_topk:
        out[:, k:] = -1
    for r in range(1, rows):
        a_pos = torch.randperm(k, generator=g)[:churn]
        b_pos = k + torch.randperm(max_blocks - k, generator=g)[:churn]
        tmp = perm[a_pos].clone()
        perm[a_pos] = perm[b_pos]
        perm[b_pos] = tmp
        out[r, :k] = perm[:k]
    return out.to(device)


def count_exact_attended_and_unique_kv(blk_idx_cpu, t2r_cpu, q_pos_cpu, seq_lens_list):
    """Exact per-row attended tokens (for FLOPs) and deduplicated compulsory KV tokens
    (for memory Roofline), matching BlockSelection visible blocks + implicit tail tokens."""
    total_attended = 0
    total_unique = 0
    for r, slen in enumerate(seq_lens_list):
        row_ids = torch.nonzero(t2r_cpu == r, as_tuple=False).squeeze(-1)
        if row_ids.numel() == 0:
            continue
        req_blks = blk_idx_cpu[row_ids]
        req_qpos = q_pos_cpu[row_ids]
        limits = torch.clamp(req_qpos, max=slen - 1)
        vis_complete = (limits + 1) // RATIO
        tail_starts = vis_complete * RATIO
        tail_lens = (limits + 1) - tail_starts
        col_idx = torch.arange(req_blks.size(1), dtype=req_blks.dtype)
        valid_mask = (col_idx.unsqueeze(0) < vis_complete.unsqueeze(1)) & (req_blks >= 0) & (req_blks < vis_complete.unsqueeze(1))
        total_attended += int(valid_mask.sum().item()) * RATIO + int(tail_lens.sum().item())

        uniq_blks = torch.unique(req_blks[valid_mask])
        uniq_cnt = int(uniq_blks.numel()) * RATIO
        has_tail = tail_lens > 0
        if has_tail.any():
            tail_blks = vis_complete[has_tail]
            max_tl = {}
            for tb, tl in zip(tail_blks.tolist(), tail_lens[has_tail].tolist()):
                if tl > max_tl.get(tb, 0):
                    max_tl[tb] = tl
            uniq_set = set(uniq_blks.tolist())
            for tb, tl in max_tl.items():
                if tb not in uniq_set:
                    uniq_cnt += tl
        total_unique += min(uniq_cnt, slen)
    return total_attended, total_unique


def run_bench_spec(spec, dtype_mode, g, l2_flush_mode):
    kvh = spec["kvh"]
    ps = spec["ps_bf16"] if dtype_mode == "bf16" else spec["ps_mx4"]
    blnhc_layers = spec.get("blnhc_layers", 1)
    seq_lens_list = spec["seq_lens"]
    row_specs = spec["row_specs"]
    n_reqs = len(seq_lens_list)
    rows = len(row_specs)
    nh = kvh * g

    max_s = max(seq_lens_list)
    pages_per_req = (max_s + ps - 1) // ps
    total_pages = n_reqs * pages_per_req

    buf, (kc, vc) = make_kv(total_pages, ps, kvh, dtype_mode, blnhc_layers=blnhc_layers)
    q = torch.randn((rows, nh, 256), dtype=torch.bfloat16, device="xpu")
    gate = torch.randn_like(q)
    out = torch.empty_like(q)

    bt = torch.arange(total_pages, dtype=torch.int32, device="xpu").reshape(n_reqs, pages_per_req)
    t2r_cpu = torch.tensor([r for r, _ in row_specs], dtype=torch.int32)
    t2r = t2r_cpu.to("xpu")
    q_pos = torch.tensor([qp for _, qp in row_specs], dtype=torch.int64, device="xpu")
    seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device="xpu")
    slot_map = torch.arange(rows, dtype=torch.int64, device="xpu")

    pattern = spec["pattern"]
    max_blks = max(1, max_s // RATIO)
    if pattern == "corr87":
        blk_idx = make_corr87_blocks(rows, max_blks, BLOCK_TOPK, "xpu")
    elif pattern == "mtp_shared":
        per_req = make_unique_random_blocks(n_reqs, max_blks, BLOCK_TOPK, "xpu")
        blk_idx = per_req[t2r.long()].contiguous()
    elif pattern == "mixed_corr87":
        n_dec = spec["n_dec"]
        dec_idx = make_unique_random_blocks(n_dec, max_blks, BLOCK_TOPK, "xpu")
        pre_idx = make_corr87_blocks(rows - n_dec, max_blks, BLOCK_TOPK, "xpu")
        blk_idx = torch.cat([dec_idx, pre_idx], dim=0).contiguous()
    else:
        blk_idx = make_unique_random_blocks(rows, max_blks, BLOCK_TOPK, "xpu")

    q_pos_cpu = q_pos.cpu()
    attended_toks, uniq_kv_toks = count_exact_attended_and_unique_kv(blk_idx.cpu(), t2r_cpu, q_pos_cpu, seq_lens_list)
    sm_scale = 1.0 / math.sqrt(256.0)

    def fn():
        deepklox.qsa_sparse_paged_attention_blocks(
            q, kc, vc, blk_idx, q_pos, seq_lens, slot_map, RATIO, bt, t2r,
            out=out, sm_scale=sm_scale, output_gate=gate,
        )

    fn()
    torch.xpu.synchronize()
    assert torch.isfinite(out).all(), f"Non-finite output in {spec['name']}"
    iters = 15 if rows <= 512 else (5 if rows <= 8192 else 3)
    times = bench_gpu_time(
        fn,
        cold_l2_cache=(l2_flush_mode != "none"),
        l2_flush_mode=l2_flush_mode if l2_flush_mode != "none" else "dirty",
        dry_run_iters=3,
        repeat_iters=iters,
    )
    med = statistics.median(times)
    del buf, kc, vc, q, gate, out, bt, t2r, q_pos, seq_lens, slot_map, blk_idx
    torch.xpu.empty_cache()
    return med, (attended_toks, uniq_kv_toks)


def compute_roofline(spec, t_mx4_ms, tok_counts):
    attended_toks, uniq_kv_toks = tok_counts
    rows = len(spec["row_specs"])
    kvh = spec["kvh"]
    g = spec["g_nat"]
    nh = kvh * g
    total_flops = 4.0 * nh * attended_toks * 256.0
    comp_bytes = uniq_kv_toks * kvh * 288.0 + rows * nh * 256.0 * 2.0 * 3.0 + rows * BLOCK_TOPK * 4.0

    if PEAK_TFLOPS <= 0.0 or PEAK_BW_GBS <= 0.0:
        return "-", 0.0, 0.0
    t_comp_ms = (total_flops / (PEAK_TFLOPS * 1e12)) * 1e3
    t_mem_ms = (comp_bytes / (PEAK_BW_GBS * 1e9)) * 1e3
    if t_comp_ms >= t_mem_ms:
        return "Comp", t_comp_ms, (t_comp_ms / t_mx4_ms) * 100.0
    return "Mem", t_mem_ms, (t_mem_ms / t_mx4_ms) * 100.0


def build_suite():
    suite = []

    # A. Pure Decode (MTP=0, TP1 g=8)
    for B in (1, 8, 32):
        for S in (1536, 8704, 33280):
            suite.append({
                "section": "A. Pure Decode (MTP=0, TP1 g=8, p1088 vs p3776)",
                "name": f"Dec B={B:2d} S={S:5d}",
                "kvh": 2, "g_nat": 8,
                "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "random",
                "seq_lens": [S] * B,
                "row_specs": [(r, S - 1) for r in range(B)],
            })

    # B. MTP3 Decode (32K ctx)
    for label, kvh, g_nat, bs_list in [
        ("TP1", 2, 8, [20, 64, 128]),
        ("TP2", 1, 8, [20, 64]),
        ("TP4", 1, 4, [20, 64]),
    ]:
        for bs in bs_list:
            for pat in ("mtp_shared", "random"):
                if label != "TP1" and pat == "random":
                    continue
                S = 32768
                suite.append({
                    "section": "B. MTP3 Decode (32K ctx, p1088 vs p3776)",
                    "name": f"{label} BS={bs:3d} MTP3 {pat:10s}",
                    "kvh": kvh, "g_nat": g_nat,
                    "ps_bf16": 1088, "ps_mx4": 3776, "pattern": pat,
                    "seq_lens": [S] * bs,
                    "row_specs": [(r, S - 4 + m) for r in range(bs) for m in range(4)],
                })

    # C. Pure Prefill (TP1 g=8)
    suite.append({
        "section": "C. Pure Prefill (TP1 g=8, p1088 vs p3776)",
        "name": "Pre [1024]      corr87",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "corr87",
        "seq_lens": [1024],
        "row_specs": [(0, t) for t in range(1024)],
    })
    suite.append({
        "section": "C. Pure Prefill (TP1 g=8, p1088 vs p3776)",
        "name": "Pre [1024]x8    corr87",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "corr87",
        "seq_lens": [1024] * 8,
        "row_specs": [(r, t) for r in range(8) for t in range(1024)],
    })
    for S, start_pos, tag in [(8192, 0, "8K@8K "), (32768, 24576, "8K@32K")]:
        for pat in ("corr87", "random"):
            suite.append({
                "section": "C. Pure Prefill (TP1 g=8, p1088 vs p3776)",
                "name": f"Pre [{tag}]    {pat:6s}",
                "kvh": 2, "g_nat": 8,
                "ps_bf16": 1088, "ps_mx4": 3776, "pattern": pat,
                "seq_lens": [S],
                "row_specs": [(0, start_pos + t) for t in range(8192)],
            })
    for pat in ("corr87", "random"):
        suite.append({
            "section": "C. Pure Prefill (TP1 g=8, p1088 vs p3776)",
            "name": f"Pre [32K@32K]   {pat:6s}",
            "kvh": 2, "g_nat": 8,
            "ps_bf16": 1088, "ps_mx4": 3776, "pattern": pat,
            "seq_lens": [32768],
            "row_specs": [(0, t) for t in range(32768)],
        })

    # D. Mixed Step, BF16-SSM (p576/1920), BLNHC Layout
    suite.append({
        "section": "D. Mixed Step, BF16-SSM (p576/1920) & BLNHC Layout",
        "name": "Mix 31x1+1024 S=1536",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "mixed_corr87", "n_dec": 31,
        "seq_lens": [1536] * 31 + [1024],
        "row_specs": [(r, 1535) for r in range(31)] + [(31, t) for t in range(1024)],
    })
    suite.append({
        "section": "D. Mixed Step, BF16-SSM (p576/1920) & BLNHC Layout",
        "name": "Mix 31x1+8161 S=33K",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "mixed_corr87", "n_dec": 31,
        "seq_lens": [33280] * 31 + [32768],
        "row_specs": [(r, 33279) for r in range(31)] + [(31, 24607 + t) for t in range(8161)],
    })
    suite.append({
        "section": "D. Mixed Step, BF16-SSM (p576/1920) & BLNHC Layout",
        "name": "BF16-SSM Dec BS20 MTP3",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 576, "ps_mx4": 1920, "pattern": "mtp_shared",
        "seq_lens": [32768] * 20,
        "row_specs": [(r, 32764 + m) for r in range(20) for m in range(4)],
    })
    suite.append({
        "section": "D. Mixed Step, BF16-SSM (p576/1920) & BLNHC Layout",
        "name": "BLNHC10 Dec BS20 MTP3",
        "kvh": 2, "g_nat": 8,
        "ps_bf16": 1088, "ps_mx4": 3776, "pattern": "mtp_shared", "blnhc_layers": 10,
        "seq_lens": [32768] * 20,
        "row_specs": [(r, 32764 + m) for r in range(20) for m in range(4)],
    })
    return suite


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["both", "bf16", "mxfp4"], default="both")
    ap.add_argument("--l2-flush", choices=["dirty", "clean", "none"], default="dirty")
    ap.add_argument("--save-bf16", type=str, default=None)
    ap.add_argument("--load-bf16", type=str, default=None)
    ap.add_argument("--filter", type=str, default=None, help="Substring filter on case name")
    args = ap.parse_args()

    os.environ["DEEPKLOX_QSA_DECODE"] = ""
    suite = build_suite()
    if args.filter:
        suite = [s for s in suite if args.filter in s["name"] or args.filter in s["section"]]

    bf16_saved = {}
    if args.load_bf16 and os.path.exists(args.load_bf16):
        with open(args.load_bf16) as f:
            bf16_saved = json.load(f)

    bf16_out = {}
    cur_sec = None
    for spec in suite:
        if spec["section"] != cur_sec:
            cur_sec = spec["section"]
            print(f"\n=== {cur_sec} ===")
            print(
                f"{'Case':28s} | {'BF16 nat':>8s} | {'MX4(ms)':>8s} | "
                f"{'vs BF16':>7s} | {'Bound':>5s} | {'Roof(ms)':>8s} | {'%Roof':>6s}"
            )
            print("-" * 88)
        key = f"{spec['section']}::{spec['name']}"
        if args.mode in ("both", "bf16"):
            t_nat, _ = run_bench_spec(spec, "bf16", spec["g_nat"], args.l2_flush)
            bf16_out[key] = t_nat
        else:
            t_nat = bf16_saved.get(key, float("nan"))

        if args.mode in ("both", "mxfp4"):
            t_mx4, uniq_kv_toks = run_bench_spec(spec, "mxfp4", spec["g_nat"], args.l2_flush)
            bound, t_roof, pct_roof = compute_roofline(spec, t_mx4, uniq_kv_toks)
            s_rf = f"{bound:>5s} | {t_roof:8.3f} | {pct_roof:5.1f}%"
        else:
            t_mx4 = float("nan")
            s_rf = f"{'-':>5s} | {'-':>8s} | {'-':>6s}"

        sp = (t_nat / t_mx4) if (not math.isnan(t_nat) and not math.isnan(t_mx4)) else float("nan")
        s_nat = f"{t_nat:8.3f}" if not math.isnan(t_nat) else "       -"
        s_mx4 = f"{t_mx4:8.3f}" if not math.isnan(t_mx4) else "       -"
        s_sp = f"{sp:6.2f}x" if not math.isnan(sp) else "      -"
        print(f"{spec['name']:28s} | {s_nat} | {s_mx4} | {s_sp} | {s_rf}", flush=True)

    if args.save_bf16:
        with open(args.save_bf16, "w") as f:
            json.dump(bf16_out, f, indent=2)
        print(f"\nSaved BF16 baseline to {args.save_bf16}")


if __name__ == "__main__":
    main()
