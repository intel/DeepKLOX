# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Benchmark conv3d_cl (channels-last) and conv3d_cf (channels-first) against F.conv3d / F.conv2d (oneDNN).

Shapes are the Wan2.2 VAE decoder convs at 720p (one 4-frame latent chunk): 3x3x3 causal convs with the two cached
frames already in the input, the 2-D upsampler conv over a batch of frames, and conv_out (96 -> 3). ``--impl onednn``
times the reference for the same cases; ``check`` compares with it (bit for bit for both layouts on these shapes).

  python benchmarks/benchmark_conv3d.py
  python benchmarks/benchmark_conv3d.py --layout cf --impl both
  python benchmarks/benchmark_conv3d.py --shapes c384_90p c192_360p
"""

import argparse
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

try:
    from benchmarks import kernel_bench_common as kb
except ModuleNotFoundError:
    import kernel_bench_common as kb

# (name, Cin, Cout, T or batch, Hin, Win, padding, kd, 2-D batch)
SHAPES = [
    ("c96_720p", 96, 96, 6, 720, 1280, 1, 3, False),
    ("c192_360p", 192, 192, 6, 360, 640, 1, 3, False),
    ("c384_180p", 384, 384, 4, 180, 320, 1, 3, False),
    ("c384_90p", 384, 384, 3, 90, 160, 1, 3, False),
    ("up2d_192to96_720p", 192, 96, 4, 720, 1280, 1, 1, True),
    ("conv_out_96to3_720p", 96, 3, 6, 720, 1280, 1, 3, False),
]


def make_case(layout, impl, name, cin, cout, t, hin, win, p, kd, two_d):
    def build():
        import deepklox as dk

        if impl != "onednn":
            kb.need(dk._C, f"conv3d_{layout}_fwd")
        torch.manual_seed(0)
        fmt = torch.channels_last if two_d else torch.channels_last_3d
        if two_d:
            x = torch.randn(t, cin, hin, win, device="xpu", dtype=torch.bfloat16)
            w = (torch.randn(cout, cin, 3, 3, device="xpu") * 0.02).to(torch.bfloat16)
        else:
            x = torch.randn(1, cin, t, hin, win, device="xpu", dtype=torch.bfloat16)
            w = (torch.randn(cout, cin, kd, 3, 3, device="xpu") * 0.02).to(
                torch.bfloat16
            )
        b = torch.randn(cout, device="xpu", dtype=torch.bfloat16)
        if layout == "cl":
            x = x.contiguous(memory_format=fmt)
        pad = p if two_d else (0, p, p)
        ref_fn = (
            (lambda: F.conv2d(x, w, b, padding=pad))
            if two_d
            else (lambda: F.conv3d(x, w, b, padding=pad))
        )
        if layout == "cl":
            wp = dk.conv3d_cl_prepare_weight(w)
            ours = lambda: dk.conv3d_cl(x, wp, b, kd=kd, padding=p, cout=cout)  # noqa: E731
        else:
            wp = dk.conv3d_cf_prepare_weight(w)
            ours = lambda: dk.conv3d_cf(x, wp, b, kd=kd, padding=p)  # noqa: E731
        fn = ref_fn if impl == "onednn" else ours

        def check():
            if impl != "onednn" and not torch.equal(ours(), ref_fn()):
                raise AssertionError(f"{name}: not bit-identical to oneDNN")

        y = ref_fn()
        nbytes = x.numel() * 2 + w.numel() * 2 + y.numel() * 2
        return fn, check, nbytes

    return kb.Case(f"conv3d/{layout}/{impl}/{name}", build, needs_xe3p=impl != "onednn")


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--layout", choices=["cl", "cf", "both"], default="both")
    p.add_argument("--impl", choices=["deepklox", "onednn", "both"], default="deepklox")
    p.add_argument(
        "--shapes", nargs="+", choices=[s[0] for s in SHAPES], help="default: all"
    )
    kb.add_args(p)
    a = p.parse_args()
    layouts = ["cl", "cf"] if a.layout == "both" else [a.layout]
    impls = ["deepklox", "onednn"] if a.impl == "both" else [a.impl]
    shapes = [s for s in SHAPES if not a.shapes or s[0] in a.shapes]
    cases = [
        make_case(lay, impl, *s) for lay in layouts for impl in impls for s in shapes
    ]
    # The cases allocate on the current device: make it the requested one.
    with torch.xpu.device(a.device):
        kb.run_all(cases, a)


if __name__ == "__main__":
    sys.exit(main())
