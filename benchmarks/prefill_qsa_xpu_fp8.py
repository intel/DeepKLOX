# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""QSA prefill benchmark with e4m3 Q/K/V on Intel XPU.

Calls DeepKloX QSA directly.
Q/K/V are e4m3; output is bf16.

    ZE_AFFINITY_MASK=1 python prefill_qsa_xpu_fp8.py
"""

from __future__ import annotations

import dataclasses

import torch

import qsa_common as common


def main() -> int:
    parser = common.base_arg_parser(__doc__.splitlines()[0])
    args = parser.parse_args()

    from deepklox import qsa_sparse_paged_attention

    case = common.case_from_args(args)
    device = torch.device("xpu")
    print(f"[xpu] {torch.xpu.get_device_name(device)}")
    print(case.describe())

    host = common.build_inputs(case)
    q_fp8, q_scale = common.quantize_fp8(host.q)
    k_fp8, k_scale = common.quantize_fp8(host.k_cache)
    v_fp8, v_scale = common.quantize_fp8(host.v_cache)
    host = dataclasses.replace(host, q=q_fp8, k_cache=k_fp8, v_cache=v_fp8)
    common.print_checksums(host)
    print(
        f"fp8 e4m3 scales: q_scale={q_scale:.6e} "
        f"k_scale={k_scale:.6e} v_scale={v_scale:.6e}"
    )
    inputs = common.to_device(host, device)
    out = torch.empty(inputs.q.shape, device=device, dtype=torch.bfloat16)

    def run() -> None:
        qsa_sparse_paged_attention(
            inputs.q,
            inputs.k_cache,
            inputs.v_cache,
            inputs.indices,
            inputs.block_table,
            inputs.token_to_req,
            out,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    run()
    torch.xpu.synchronize()

    passed = True
    if args.check_rows:
        scored = dataclasses.replace(
            inputs,
            q=common.dequantize_fp8(inputs.q, q_scale),
            k_cache=common.dequantize_fp8(inputs.k_cache, k_scale),
            v_cache=common.dequantize_fp8(inputs.v_cache, v_scale),
        )
        rows = common.sample_rows(case.rows, args.check_rows)
        passed = common.report_accuracy(out, scored, rows, case.sm_scale, args.rtol)
        del scored

    pairs = int((inputs.indices >= 0).sum())
    ms = common.time_op(run, args)
    common.report_performance(
        "xpu-fp8-prefill", ms, case, pairs, common.WIDTH, kv_elem_bytes=1
    )

    if args.profile:
        from torch.profiler import ProfilerActivity

        common.report_profile(run, torch.xpu, ProfilerActivity.XPU, args.iters, ms)

    common.emit_result()
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
