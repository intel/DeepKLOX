# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Compare two run files (base vs PR) and render a markdown report.

Per (entry, case, metric): median latency over the OK rounds of each side.
``delta = pr / base - 1`` (positive = slower). A case is flagged only when
|delta| exceeds ``max(threshold, noise)`` AND the absolute change exceeds
``min_delta_us``; noise is half the larger relative range (max - min) / median
of the two sides' rounds.
"""

import json
import statistics
from collections import Counter
from pathlib import Path

# Fingerprint fields that must match for a comparison to mean anything.
MATCH_KEYS = ("device", "driver", "torch", "host", "env")

# test_status_results that make compare exit non-zero.
BAD = ("REGRESSION", "BROKEN", "MISSING")
_ORDER = ("BROKEN", "REGRESSION", "MISSING", "FIXED", "NEW", "IMPROVED", "SAME", "SKIP")


def load(path) -> dict:
    return json.loads(Path(path).read_text())


def mismatches(base_meta: dict, pr_meta: dict) -> list:
    return [k for k in MATCH_KEYS if base_meta.get(k) != pr_meta.get(k)]


def _summarize(doc: dict) -> dict:
    """{(entry, case, metric): {lat, status, threshold}} over all rounds."""
    out = {}
    for r in doc["results"]:
        s = out.setdefault(
            (r["entry"], r["case"], r["metric"]),
            {
                "lat": [],
                "status": "OK",
                "threshold": r["threshold"],
                "min_us": r.get("min_delta_us", 0.0),
            },
        )
        if r["status"] == "OK" and r["latency_us"] is not None:
            s["lat"].append(r["latency_us"])
        elif s["status"] == "OK":
            s["status"] = r["status"]  # first non-OK round wins
    for s in out.values():
        if s["status"] == "OK" and not s["lat"]:
            s["status"] = "NO_RESULTS"
    return out


def _spread(lat: list) -> float:
    return (max(lat) - min(lat)) / statistics.median(lat) if len(lat) > 1 else 0.0


def compare(
    base: dict,
    pr: dict,
    threshold: float | None = None,
    min_delta_us: float | None = None,
    entry_thresholds: dict | None = None,
) -> list:
    b, p = _summarize(base), _summarize(pr)
    rows = []
    for key in sorted(b.keys() | p.keys()):
        sb, sp = b.get(key), p.get(key)
        row = {
            "entry": key[0],
            "case": key[1],
            "metric": key[2],
            "base_us": None,
            "pr_us": None,
            "delta": None,
            "limit": None,
            "base_status": sb["status"] if sb else "-",
            "pr_status": sp["status"] if sp else "-",
        }
        # Both sides run the same benchmark code, so a case on one side only
        # comes from the build: a crash, or a path that stopped reporting.
        if sb is None:
            row["test_status_results"] = "NEW" if sp["status"] == "OK" else "BROKEN"
        elif sp is None:
            row["test_status_results"] = "MISSING" if sb["status"] == "OK" else "FIXED"
        elif sb["status"] != "OK" or sp["status"] != "OK":
            row["test_status_results"] = (
                "BROKEN"
                if sb["status"] == "OK"
                else "FIXED"
                if sp["status"] == "OK"
                else "SKIP"
            )
        else:
            bm, pm = statistics.median(sb["lat"]), statistics.median(sp["lat"])
            thr = (entry_thresholds or {}).get(
                key[0], sp["threshold"] if threshold is None else threshold
            )
            min_us = sp["min_us"] if min_delta_us is None else min_delta_us
            limit = max(thr, max(_spread(sb["lat"]), _spread(sp["lat"])) / 2)
            delta = pm / bm - 1
            big = abs(pm - bm) > min_us
            row.update(
                base_us=bm,
                pr_us=pm,
                delta=delta,
                limit=limit,
                test_status_results="REGRESSION"
                if big and delta > limit
                else "IMPROVED"
                if big and delta < -limit
                else "SAME",
            )
        rows.append(row)
    rows.sort(
        key=lambda r: (_ORDER.index(r["test_status_results"]), -(r["delta"] or 0))
    )
    return rows


def _fmt(x, spec):
    return "-" if x is None else format(x, spec)


def _build_id(meta: dict) -> str:
    """Commit for a git tree, else the wheel version."""
    if meta.get("commit"):
        return meta["commit"] + (" (dirty)" if meta.get("dirty") else "")
    return str(meta.get("version"))


def _kernel_summary(base: dict, pr: dict, rows: list) -> list:
    groups = {
        record["entry"]: record.get("group") or record["entry"].split(".")[0]
        for doc in (base, pr)
        for record in doc["results"]
    }
    counts_by_group = {}
    for row in rows:
        group = groups.get(row["entry"], row["entry"].split(".")[0])
        counts_by_group.setdefault(group, Counter())[row["test_status_results"]] += 1

    headers = [
        "Kernel",
        "Cases",
        "Improved",
        "Same",
        "Regressed",
        "Errors",
        "Skipped",
        "New",
        "Fixed",
        "Elapsed",
    ]
    table = [headers]
    total_counts = Counter()
    total_elapsed = 0.0
    all_timed = True
    for group, counts in sorted(counts_by_group.items()):
        timings = [
            doc["meta"].get("elapsed_seconds_by_group", {}).get(group)
            for doc in (base, pr)
        ]
        if all(value is not None for value in timings):
            elapsed = sum(timings)
            total_elapsed += elapsed
            elapsed_text = f"{elapsed:.1f}s"
        else:
            all_timed = False
            elapsed_text = "-"
        total_counts.update(counts)
        table.append(
            [
                group,
                str(sum(counts.values())),
                str(counts["IMPROVED"]),
                str(counts["SAME"]),
                str(counts["REGRESSION"]),
                str(counts["BROKEN"] + counts["MISSING"]),
                str(counts["SKIP"]),
                str(counts["NEW"]),
                str(counts["FIXED"]),
                elapsed_text,
            ]
        )
    table.append(
        [
            "TOTAL",
            str(sum(total_counts.values())),
            str(total_counts["IMPROVED"]),
            str(total_counts["SAME"]),
            str(total_counts["REGRESSION"]),
            str(total_counts["BROKEN"] + total_counts["MISSING"]),
            str(total_counts["SKIP"]),
            str(total_counts["NEW"]),
            str(total_counts["FIXED"]),
            f"{total_elapsed:.1f}s" if all_timed and counts_by_group else "-",
        ]
    )
    widths = [max(len(row[column]) for row in table) for column in range(len(headers))]
    separator = "=" * 64
    lines = [
        "",
        "```text",
        separator,
        f"[MICROBENCH SUMMARY] {pr['meta']['label']} vs {base['meta']['label']} | "
        f"{pr['meta'].get('tier', '-')} | {pr['meta'].get('rounds', '-')} rounds",
        separator,
    ]
    lines.extend(
        "  ".join(
            value.ljust(widths[column]) if column == 0 else value.rjust(widths[column])
            for column, value in enumerate(row)
        )
        for row in table
    )
    lines.extend(["", f"Result: {'FAIL' if has_bad(rows) else 'PASS'} (comparison)"])
    if has_bad(rows):
        problems = []
        for group, counts in sorted(counts_by_group.items()):
            failures = [
                f"{counts[status]} {status.lower()}" for status in BAD if counts[status]
            ]
            if failures:
                problems.append(f"{group}: {', '.join(failures)}")
        lines.append("Reason: " + "; ".join(problems))
    lines.extend(
        [
            "Elapsed: cumulative base/PR invocation wall time across all rounds.",
            separator,
            "```",
        ]
    )
    return lines


def render(base: dict, pr: dict, rows: list) -> str:
    bm, pm = base["meta"], pr["meta"]
    counts = {v: sum(r["test_status_results"] == v for r in rows) for v in _ORDER}
    default_rounds = pm.get("default_rounds", pm.get("rounds"))
    rounds_by_group = pm.get("rounds_by_group", {})
    round_overrides = [
        f"{group}={count}"
        for group, count in sorted(rounds_by_group.items())
        if count != default_rounds
    ]
    rounds_description = f"{default_rounds} rounds"
    if round_overrides:
        rounds_description += f" default; group overrides: {', '.join(round_overrides)}"
    lines = [
        f"## Benchmark A/B: `{pm['label']}` vs `{bm['label']}`",
        "",
        f"- device: {pm.get('device')} (driver {pm.get('driver')}), host {pm.get('host')}",
        f"- base: `{_build_id(bm)}`, pr: `{_build_id(pm)}`, "
        f"bench: `{pm.get('bench_commit')}`",
        f"- tier {pm.get('tier')}, {rounds_description}, torch {pm.get('torch')}",
        "",
        "**" + ", ".join(f"{n} {v.lower()}" for v, n in counts.items() if n) + "**",
        "",
        "| test_status_results | entry | case | metric | base (us) | PR (us) | delta (us) | delta | limit |",
        "|---|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        status = (
            ""
            if r["test_status_results"] not in ("BROKEN", "FIXED", "SKIP")
            else f" ({r['base_status']} -> {r['pr_status']})"
        )
        lines.append(
            f"| {r['test_status_results']}{status} | {r['entry']} | `{r['case']}` | {r['metric']} "
            f"| {_fmt(r['base_us'], '.2f')} | {_fmt(r['pr_us'], '.2f')} "
            f"| {_fmt(None if r['base_us'] is None else r['pr_us'] - r['base_us'], '+.2f')} "
            f"| {_fmt(r['delta'], '+.1%')} | {_fmt(r['limit'], '.1%')} |"
        )
    lines.extend(_kernel_summary(base, pr, rows))
    return "\n".join(lines) + "\n"


def has_bad(rows: list) -> bool:
    return any(r["test_status_results"] in BAD for r in rows)
