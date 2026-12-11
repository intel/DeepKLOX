# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""What the harness runs: every ``ENTRIES`` list in ``entries/*.py``.

Each tier maps to a list of invocations (argument lists); every invocation is
one process. ``smoke`` is a few served shapes per entry, ``full`` the sweep.
A new family is a new file in ``entries/``; nothing here changes.
"""

import importlib
import pkgutil

from . import entries as _entries_pkg
from .entry import Entry

TIERS = ("smoke", "full")


def _load():
    out = []
    for mod in sorted(pkgutil.iter_modules(_entries_pkg.__path__), key=lambda m: m.name):
        out.extend(importlib.import_module(f"{_entries_pkg.__name__}.{mod.name}").ENTRIES)
    return out


ENTRIES = _load()


def select(kernels=None, tier="smoke", entries=None):
    """Entries in the given groups (or entry names) that define ``tier``."""
    entries = ENTRIES if entries is None else entries
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}, got {tier!r}")
    wanted = None if not kernels or "all" in kernels else set(kernels)
    known = {e.group for e in entries} | {e.name for e in entries}
    if wanted and wanted - known:
        raise ValueError(f"unknown kernels {sorted(wanted - known)}; known: {sorted(known)}")
    return [
        e for e in entries
        if tier in e.tiers and (wanted is None or e.group in wanted or e.name in wanted)
    ]


__all__ = ["ENTRIES", "Entry", "TIERS", "select"]
