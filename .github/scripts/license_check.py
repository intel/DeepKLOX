#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Check that newly added source files carry the Intel BSD-3-Clause header.

Checks files added since a git base commit (default: origin/main) or all
tracked source files (--all). Files under third-party/, binary files, and
empty files are skipped.

  python3 .github/scripts/license_check.py                     # added files vs origin/main
  python3 .github/scripts/license_check.py --base HEAD^1       # PR merge commit in CI
  python3 .github/scripts/license_check.py --all csrc deepklox

Exit: 1 if any checked file is missing the Intel copyright notice or the
BSD-3-Clause SPDX identifier, else 0.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

SOURCE_EXTS = {
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".cxx",
    ".hpp",
    ".hxx",
    ".inl",
    ".ipp",
    ".cu",
    ".cuh",
    ".py",
    ".pyi",
    ".sh",
    ".cmake",
}
SOURCE_NAMES = {"CMakeLists.txt"}
SKIP_PREFIXES = ("third-party/",)
HEADER_LINES = 20

COPYRIGHT_RE = re.compile(
    r"Copyright\s+(?:\([Cc]\)|©)\s*\d{4}(?:\s*[-–]\s*\d{4})?\s+Intel\s+Corporation",
    re.IGNORECASE,
)
SPDX_RE = re.compile(r"SPDX-License-Identifier:\s*BSD-3-Clause\b")
COMMENT_LINE_RE = re.compile(r"^\s*(?:#|//|/?\*)")


def is_skipped_path(path: str) -> bool:
    norm = path.replace("\\", "/")
    return norm == "third-party" or any(norm.startswith(p) for p in SKIP_PREFIXES)


def is_source_file(path: str) -> bool:
    p = Path(path)
    return p.name in SOURCE_NAMES or p.suffix.lower() in SOURCE_EXTS


def added_files(base: str, paths: list[str]) -> list[str]:
    out = subprocess.run(
        [
            "git",
            "-c",
            "core.quotePath=false",
            "diff",
            "--diff-filter=A",
            "--name-only",
            "-z",
            f"{base}...HEAD",
            "--",
            *paths,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def tracked_files(paths: list[str]) -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--", *paths],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def check_file(path: str) -> list[str]:
    p = Path(path)
    if p.is_dir() or p.is_symlink() or not p.exists():
        return []
    try:
        data = p.read_bytes()
    except OSError as exc:
        sys.exit(
            f"license-check: cannot read {path}: {exc.strerror or exc} "
            "(restore it or commit its removal)"
        )
    if not data.strip() or b"\0" in data[:8192]:
        return []

    header_lines = data.decode(errors="replace").splitlines()[:HEADER_LINES]
    has_copyright = False
    has_spdx = False
    in_block = False
    for line in header_lines:
        is_comment = in_block or bool(COMMENT_LINE_RE.match(line))
        if "/*" in line and "*/" not in line[line.find("/*") + 2 :]:
            in_block = True
        elif in_block and "*/" in line:
            in_block = False
        if not is_comment:
            continue
        if COPYRIGHT_RE.search(line):
            has_copyright = True
        if SPDX_RE.search(line):
            has_spdx = True

    missing = []
    if not has_copyright:
        missing.append("Intel copyright notice")
    if not has_spdx:
        missing.append("SPDX-License-Identifier: BSD-3-Clause")
    return missing


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="*", default=[], help="limit to these paths")
    ap.add_argument(
        "--base", default="origin/main", help="diff base (default: origin/main)"
    )
    ap.add_argument(
        "--all",
        action="store_true",
        help="scan all tracked source files instead of only newly added files",
    )
    args = ap.parse_args()

    candidates = (
        tracked_files(args.paths) if args.all else added_files(args.base, args.paths)
    )
    files = [
        f for f in candidates if not is_skipped_path(f) and is_source_file(f)
    ]

    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    failures = 0
    for path in files:
        missing = check_file(path)
        if not missing:
            continue
        failures += 1
        detail = ", ".join(missing)
        if gha:
            print(
                f"::error file={path},line=1,title=license-check::"
                f"{path}: missing {detail}"
            )
        else:
            print(f"FAIL  {path}: missing {detail}")

    print(
        f"license-check: checked {len(files)} file(s), {failures} failure(s)",
        file=sys.stderr,
    )
    if failures:
        print(
            "Add the Intel copyright notice and 'SPDX-License-Identifier: BSD-3-Clause' "
            "header to every newly added source file (see CONTRIBUTING.md).",
            file=sys.stderr,
        )
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
