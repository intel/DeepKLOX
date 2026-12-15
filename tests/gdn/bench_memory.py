# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""What the GDN benchmarks' memory tests share: run a benchmark script in a
child with the deepklox this test imported, and hold every row that ran to
peak <= est <= MAX_RATIO * peak + SLACK_GIB.

test_gdn_model_bench_memory.py uses it; test_gdn_bench_memory.py keeps its own
copy until the open PR that edits it lands.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import deepklox

# A script that puts its source tree first on sys.path would import a deepklox
# without _C in a wheel install: import deepklox first, where this test found it.
LAUNCH = (
    "import runpy, sys; import deepklox; sys.argv = sys.argv[1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)
# How far an estimate may sit above the measured peak: a ratio for the large
# shapes a false SKIP_MEM would hit, plus slack for the small ones, where the
# cache step's buffer dominates.
MAX_RATIO = 1.15
SLACK_GIB = 0.5


def run_bench(bench, argv, tmp_path, name="rows", timeout=1200):
    """Run `bench` with `argv` and --csv; its CSV rows. The child runs in
    tmp_path, so the source tree (the working directory a -c child puts first
    on sys.path) never shadows the deepklox found here."""
    out = Path(tmp_path) / f"{name}.csv"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(deepklox.__file__).resolve().parents[1])]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    cmd = [sys.executable, "-c", LAUNCH, str(bench), *argv, "--csv", str(out)]
    subprocess.run(cmd, check=True, env=env, cwd=tmp_path, timeout=timeout)
    with open(out, newline="") as f:
        return list(csv.DictReader(f))


def check_estimates(rows, name):
    """Every row with a peak: peak <= est <= MAX_RATIO * peak + SLACK_GIB.
    name(row) labels a row in the messages."""
    for r in rows:
        peak, est = float(r["peak_gib"]), float(r["est_gib"])
        assert peak <= est, (
            f"{name(r)}: peak {peak:.3f} GiB above the estimate {est:.3f} GiB"
        )
        assert est <= MAX_RATIO * peak + SLACK_GIB, (
            f"{name(r)}: estimate {est:.3f} GiB above {MAX_RATIO} x the peak "
            f"{peak:.3f} GiB + {SLACK_GIB} GiB"
        )
