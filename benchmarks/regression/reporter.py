# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Per-case result hook for benchmark scripts.

A benchmark calls ``record()`` once per case. It is a no-op unless
``DEEPKLOX_BENCH_OUT`` names a JSONL file, which the harness sets.
"""

import json
import os

OUT_ENV = "DEEPKLOX_BENCH_OUT"

# Metrics a benchmark may report. compare.py only compares like with like.
METRICS = ("device", "e2e")
# OK cases are compared; any other status is reported as-is.
STATUSES = ("OK", "CHECK_FAIL", "UNSUPPORTED", "OOM", "SKIP")


def status_for(exc: BaseException):
    """OOM / UNSUPPORTED for an error a case may legitimately hit, else None."""
    msg = str(exc).lower()
    if "out of memory" in msg or type(exc).__name__ == "OutOfMemoryError":
        return "OOM"
    if any(k in msg for k in ("not compiled", "unsupported", "not supported")):
        return "UNSUPPORTED"
    return None


def enabled() -> bool:
    return bool(os.environ.get(OUT_ENV))


def record(case: str, latency_us, *, metric: str, status: str = "OK", **extra):
    """Append one result. ``case`` must be unique within a benchmark entry."""
    path = os.environ.get(OUT_ENV)
    if not path:
        return
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}, got {metric!r}")
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
    rec = {
        "case": case,
        "metric": metric,
        "status": status,
        "latency_us": None if latency_us is None else float(latency_us),
        **extra,
    }
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")
