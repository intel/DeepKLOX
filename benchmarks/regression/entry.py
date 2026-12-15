# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""One registered benchmark: what to run per tier and how to judge it."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entry:
    name: str  # unique, "<group>.<what>"
    group: str  # kernel group in setup.py XPU_KERNEL_GROUPS
    module: str  # importable as ``python -m <module>``
    tiers: dict = field(default_factory=dict)  # tier -> [[args], ...]
    threshold: float = 0.03  # flag only if |delta| is above this fraction ...
    min_delta_us: float = 5.0  # ... and above this many microseconds
    timeout_s: int = 1800  # per invocation
    # arch -> reason: not run there, recorded as a SKIP placeholder instead.
    unsupported_on: dict = field(default_factory=dict)
