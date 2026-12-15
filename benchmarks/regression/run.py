# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Run manifest entries against one or more deepklox builds.

Each build is a directory holding an importable ``deepklox`` package (a tree
built in place, or a ``pip install --target`` dir); ``None`` means the
installed one. Benchmark code always comes from this checkout, so every build
runs the same benchmark. Builds are interleaved per invocation, in alternating
order per round (A B, B A, ...), so clock and thermal drift hits all of them.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .reporter import OUT_ENV

ROOT = Path(__file__).resolve().parents[2]

# Environment that changes which device or code path runs.
_ENV_KEYS = ("ZE_AFFINITY_MASK", "ONEAPI_DEVICE_SELECTOR", "DEEPKLOX_KERNEL_TEST_SCOPE")

_PROBE = """
import json, importlib.metadata as md, torch, deepklox
p = torch.xpu.get_device_properties(0) if torch.xpu.is_available() else None
is_xe3p = getattr(deepklox._C, "is_xe3p", None)
try:
    version = md.version("deepklox")
except md.PackageNotFoundError:
    version = None
print(json.dumps({
    "version": version,
    "device": getattr(p, "name", None),
    "driver": getattr(p, "driver_version", None),
    "torch": torch.__version__,
    "deepklox_path": deepklox.__path__[0],
    "arch": "xe3p" if p is not None and is_xe3p and is_xe3p(0) else None,
}))
"""


@dataclass(frozen=True)
class Build:
    label: str
    lib: Path | None = None


def _shim() -> Path:
    """A path entry exposing only this checkout's ``benchmarks`` package, so
    the repo's source ``deepklox`` never shadows the build under test."""
    d = Path(tempfile.mkdtemp(prefix="dk_bench_shim_"))
    (d / "benchmarks").symlink_to(ROOT / "benchmarks", target_is_directory=True)
    return d


def _env(build: Build, shim: Path, out: Path | None = None) -> dict:
    env = dict(os.environ)
    paths = [str(shim)] + ([str(build.lib)] if build.lib else [])
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    if out is not None:
        env[OUT_ENV] = str(out)
    else:
        env.pop(OUT_ENV, None)
    return env


def _git(path: str, *args) -> str | None:
    r = subprocess.run(["git", "-C", path, *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _git_metadata(package_root: Path) -> tuple[str | None, bool, str | None]:
    git_root = _git(str(package_root), "rev-parse", "--show-toplevel")
    if not git_root or Path(git_root).resolve() != package_root.resolve():
        return None, False, None
    return (
        _git(str(package_root), "rev-parse", "HEAD"),
        bool(_git(str(package_root), "status", "--porcelain", "--untracked-files=no")),
        _git(str(package_root), "rev-parse", "HEAD:third-party/sycl-tla"),
    )


def fingerprint(build: Build, shim: Path) -> dict:
    r = subprocess.run(
        [sys.executable, "-P", "-c", _PROBE],
        env=_env(build, shim),
        capture_output=True,
        text=True,
        cwd=shim,
    )
    if r.returncode != 0:
        raise RuntimeError(
            f"[{build.label}] cannot import deepklox:\n{r.stderr[-2000:]}"
        )
    fp = json.loads(r.stdout.strip().splitlines()[-1])
    commit, dirty, sycl_tla = _git_metadata(Path(fp["deepklox_path"]).parent)
    fp.update(
        label=build.label,
        commit=commit,
        dirty=dirty,
        sycl_tla=sycl_tla,
        bench_commit=_git(str(ROOT), "rev-parse", "HEAD"),
        host=socket.gethostname(),
        python=sys.version.split()[0],
        env={k: os.environ[k] for k in _ENV_KEYS if k in os.environ},
    )
    return fp


def _invoke(entry, idx, argv, build, shim, rnd, log_dir: Path) -> list:
    """Run one invocation; return its records tagged with entry/round."""
    tag = {
        "entry": entry.name,
        "group": entry.group,
        "invocation": idx,
        "round": rnd,
        "threshold": entry.threshold,
        "min_delta_us": entry.min_delta_us,
    }
    cmd = [sys.executable, "-P", "-m", entry.module, *argv]
    log = log_dir / build.label / f"{entry.name}.{idx}.r{rnd}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dk_bench_") as tmp:
        out = Path(tmp) / "out.jsonl"
        try:
            r = subprocess.run(
                cmd,
                env=_env(build, shim, out),
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=entry.timeout_s,
            )
            rc, stdout, stderr = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired as exc:
            rc, stdout, stderr = None, exc.stdout or "", exc.stderr or ""
            stdout = stdout.decode() if isinstance(stdout, bytes) else stdout
            stderr = stderr.decode() if isinstance(stderr, bytes) else stderr
        log.write_text(f"$ {' '.join(cmd)}\n{stdout}\n--- stderr ---\n{stderr}")
        recs = (
            [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
            if out.exists()
            else []
        )

    # Process-level failures become one record per invocation.
    if rc is None or rc != 0 or not recs:
        status = "TIMEOUT" if rc is None else ("ERROR" if rc else "NO_RESULTS")
        tail = (stderr or stdout).strip().splitlines()[-1:] or [""]
        recs.append(
            {
                "case": f"<invocation {idx}>",
                "metric": "-",
                "status": status,
                "latency_us": None,
                "note": tail[0][:300],
                "log": str(log),
            }
        )
    return [{**tag, **rec} for rec in recs]


def _placeholders(entry, tier, rnd, reason) -> list:
    """One SKIP record per invocation of an entry the arch cannot run."""
    return [
        {
            "entry": entry.name,
            "group": entry.group,
            "invocation": idx,
            "round": rnd,
            "threshold": entry.threshold,
            "min_delta_us": entry.min_delta_us,
            "case": f"<invocation {idx}>",
            "metric": "-",
            "status": "SKIP",
            "latency_us": None,
            "note": reason,
        }
        for idx in range(len(entry.tiers[tier]))
    ]


def run(entries, tier, builds, rounds, out_dir: Path, group_rounds=None) -> dict:
    """Run ``entries`` at ``tier`` for each build; write ``<label>.json`` per
    build into ``out_dir`` and return {label: path}."""
    group_rounds = group_rounds or {}
    groups = {entry.group for entry in entries}
    unknown_groups = set(group_rounds) - groups
    if unknown_groups:
        raise ValueError(f"rounds specified for unselected groups: {sorted(unknown_groups)}")
    rounds_by_group = {group: group_rounds.get(group, rounds) for group in groups}
    if any(count < 1 for count in rounds_by_group.values()):
        raise ValueError("group round counts must be positive")
    max_rounds = max(rounds_by_group.values(), default=rounds)
    out_dir.mkdir(parents=True, exist_ok=True)
    shim = _shim()
    docs = {
        b.label: {
            "meta": {
                **fingerprint(b, shim),
                "tier": tier,
                "rounds": max_rounds,
                "default_rounds": rounds,
                "rounds_by_group": rounds_by_group,
            },
            "results": [],
        }
        for b in builds
    }
    for doc in docs.values():
        doc["meta"]["elapsed_seconds_by_group"] = {
            entry.group: 0.0 for entry in entries
        }
    for rnd in range(max_rounds):
        order = builds if rnd % 2 == 0 else builds[::-1]
        separator = "=" * 64
        print(
            f"\n{separator}\n[MICROBENCH] Round {rnd + 1}/{max_rounds} | Order: "
            f"{' -> '.join(build.label for build in order)}\n{separator}",
            flush=True,
        )
        for entry in entries:
            group_round_count = rounds_by_group[entry.group]
            if rnd >= group_round_count:
                continue
            if rnd == 0:
                print(f"[MICROBENCH] {entry.group}: {group_round_count} rounds", flush=True)
            skip = {
                b.label: entry.unsupported_on.get(docs[b.label]["meta"].get("arch"))
                for b in builds
            }
            for b in order:
                if skip[b.label]:
                    docs[b.label]["results"].extend(
                        _placeholders(entry, tier, rnd, skip[b.label])
                    )
                    print(
                        f"[r{rnd} {b.label:>8}] {entry.name}: SKIP ({skip[b.label]})",
                        flush=True,
                    )
            for idx, argv in enumerate(entry.tiers[tier]):
                for b in order:
                    if skip[b.label]:
                        continue
                    started = time.perf_counter()
                    recs = _invoke(entry, idx, argv, b, shim, rnd, out_dir / "logs")
                    docs[b.label]["meta"]["elapsed_seconds_by_group"][entry.group] += (
                        time.perf_counter() - started
                    )
                    docs[b.label]["results"].extend(recs)
                    bad = sum(r["status"] != "OK" for r in recs)
                    print(
                        f"[r{rnd} {b.label:>8}] {entry.name}#{idx}: "
                        f"{len(recs) - bad} ok, {bad} not ok",
                        flush=True,
                    )
    paths = {}
    for label, doc in docs.items():
        paths[label] = out_dir / f"{label}.json"
        paths[label].write_text(json.dumps(doc, indent=1))
    return paths
