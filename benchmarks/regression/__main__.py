# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CLI: python -m benchmarks.regression {list,run,compare,ab} ...

    list                        entries and their tiers
    run --lib DIR --label L     run one build, write L.json
    compare BASE.json PR.json   report, exit 1 on regression / broken case
    ab --base-lib A --pr-lib B  run both interleaved, then compare
"""

import argparse
import math
import sys
from pathlib import Path

from . import compare as cmp
from .manifest import ENTRIES, TIERS, select
from .run import Build, run


def _add_run_args(p):
    p.add_argument("--kernels", default="all",
                   help="comma-separated kernel groups or entry names (default all)")
    p.add_argument("--tier", choices=TIERS, default="smoke")
    p.add_argument("--rounds", type=int, default=2,
                   help="processes per build (2 is enough per A/A; 3 to re-check a flag)")
    p.add_argument("--group-rounds", action="append", type=_group_rounds,
                   metavar="GROUP=COUNT",
                   help="override rounds for one kernel group; repeat for multiple groups")
    p.add_argument("--out-dir", type=Path, default=Path("bench_results"))


def _entry_threshold(value):
    try:
        name, raw_threshold = value.split("=", 1)
        threshold = float(raw_threshold)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected ENTRY=FRACTION, for example sageattn.v2=0.045"
        ) from exc
    if not name or not math.isfinite(threshold) or threshold < 0:
        raise argparse.ArgumentTypeError(
            "entry name and finite, non-negative threshold required"
        )
    return name, threshold


def _group_rounds(value):
    try:
        group, raw_rounds = value.split("=", 1)
        rounds = int(raw_rounds)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "expected GROUP=COUNT, for example bsa=4"
        ) from exc
    if not group or rounds < 1:
        raise argparse.ArgumentTypeError("group name and positive round count required")
    return group, rounds


def _report(base_path, pr_path, threshold, min_delta_us, entry_thresholds, force, out):
    base, pr = cmp.load(base_path), cmp.load(pr_path)
    bad_keys = cmp.mismatches(base["meta"], pr["meta"])
    if bad_keys and not force:
        sys.exit(f"fingerprints differ in {bad_keys}; same card and stack required "
                 "(--force to compare anyway)")
    defaults = {
        result["entry"]: result.get("threshold", 0.03)
        for doc in (base, pr)
        for result in doc["results"]
    }
    for name in sorted(defaults):
        if name in entry_thresholds:
            effective, source = entry_thresholds[name], "entry override"
        elif threshold is not None:
            effective, source = threshold, "global override"
        else:
            effective, source = defaults[name], "entry default"
        print(f"[THRESHOLD] {name}: {effective:.1%} ({source})")
    rows = cmp.compare(base, pr, threshold, min_delta_us, entry_thresholds)
    text = cmp.render(base, pr, rows)
    if bad_keys:
        text = f"> WARNING: fingerprints differ in {bad_keys}\n\n" + text
    print(text)
    if out:
        Path(out).write_text(text)
    return 1 if cmp.has_bad(rows) else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m benchmarks.regression",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list")
    p.add_argument("--tier", choices=TIERS, default=None)

    p = sub.add_parser("run")
    p.add_argument("--lib", type=Path, default=None,
                   help="dir with the deepklox build to test (default: installed)")
    p.add_argument("--label", default="run")
    _add_run_args(p)

    p = sub.add_parser("compare")
    p.add_argument("base", type=Path)
    p.add_argument("pr", type=Path)

    p = sub.add_parser("ab")
    p.add_argument("--base-lib", type=Path, required=True)
    p.add_argument("--pr-lib", type=Path, required=True)
    _add_run_args(p)

    for name in ("compare", "ab"):
        p = sub.choices[name]
        p.add_argument("--threshold", type=float, default=None,
                       help="override every entry's threshold (fraction, e.g. 0.03)")
        p.add_argument("--entry-threshold", action="append", type=_entry_threshold,
                       metavar="ENTRY=FRACTION",
                       help="override one entry's threshold; repeat for multiple entries")
        p.add_argument("--min-delta-us", type=float, default=None,
                       help="override every entry's absolute floor (us, e.g. 5)")
        p.add_argument("--force", action="store_true",
                       help="compare even if the fingerprints differ")

    args = ap.parse_args(argv)

    if args.cmd == "list":
        for e in ENTRIES:
            tiers = {t: len(v) for t, v in e.tiers.items()
                     if args.tier is None or t == args.tier}
            if tiers:
                print(f"{e.name:<24} group={e.group:<16} threshold={e.threshold:.0%}/{e.min_delta_us:g}us "
                      f"invocations={tiers}"
                      + (f" skip_on={sorted(e.unsupported_on)}" if e.unsupported_on else ""))
        return 0

    if args.cmd == "compare":
        return _report(args.base, args.pr, args.threshold, args.min_delta_us,
                       dict(args.entry_threshold or []), args.force, None)

    entries = select(args.kernels.split(","), args.tier)
    if not entries:
        sys.exit(f"no entries for kernels={args.kernels} tier={args.tier}")

    if args.cmd == "run":
        run(entries, args.tier, [Build(args.label, args.lib)], args.rounds, args.out_dir,
            dict(args.group_rounds or []))
        return 0

    paths = run(entries, args.tier,
                [Build("base", args.base_lib), Build("pr", args.pr_lib)],
                args.rounds, args.out_dir, dict(args.group_rounds or []))
    return _report(paths["base"], paths["pr"], args.threshold, args.min_delta_us,
                   dict(args.entry_threshold or []), args.force,
                   args.out_dir / "report.md")


if __name__ == "__main__":
    sys.exit(main())
