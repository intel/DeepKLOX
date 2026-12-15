# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only tests for the benchmark regression harness (benchmarks/regression)."""

import json
import re
import sys
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmarks.regression import compare as cmp
from benchmarks.regression import reporter
from benchmarks.regression import run as run_mod
from benchmarks.regression.__main__ import main
from benchmarks.regression.entry import Entry
from benchmarks.regression.manifest import ENTRIES, select

ROOT = Path(__file__).resolve().parents[1]

# Stands in for a benchmark: reports the latency its deepklox build declares.
_FAKE_BENCH = """
import sys, deepklox
from benchmarks.regression import reporter
if deepklox.LAT < 0:
    sys.exit("boom")
reporter.record("case_a", deepklox.LAT, metric="e2e")
reporter.record("case_b", 50.0, metric="e2e")
"""


def _lib(tmp_path, name, lat):
    d = tmp_path / name / "deepklox"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text(f"LAT = {lat}\n")
    return d.parent


@pytest.fixture
def fake(tmp_path, monkeypatch):
    mods = tmp_path / "mods"
    mods.mkdir()
    (mods / "fakebench.py").write_text(_FAKE_BENCH)
    monkeypatch.setenv("PYTHONPATH", str(mods))
    monkeypatch.setattr(
        run_mod,
        "fingerprint",
        lambda b, shim: {"label": b.label, "device": "fake", "host": "h"},
    )
    return Entry(
        name="fake.bench",
        group="fake",
        module="fakebench",
        tiers={"smoke": [[]]},
        timeout_s=60,
    )


def _ab(tmp_path, entry, base_lat, pr_lat, rounds=2):
    builds = [
        run_mod.Build("base", _lib(tmp_path, "b", base_lat)),
        run_mod.Build("pr", _lib(tmp_path, "p", pr_lat)),
    ]
    paths = run_mod.run([entry], "smoke", builds, rounds, tmp_path / "out")
    base, pr = cmp.load(paths["base"]), cmp.load(paths["pr"])
    return {r["case"]: r for r in cmp.compare(base, pr)}, base, pr


def test_ab_flags_regression_and_uses_the_build_under_test(tmp_path, fake):
    rows, base, pr = _ab(tmp_path, fake, 100.0, 120.0)
    assert rows["case_a"]["test_status_results"] == "REGRESSION"
    assert rows["case_a"]["delta"] == pytest.approx(0.2)
    assert rows["case_b"]["test_status_results"] == "SAME"
    assert len(base["results"]) == 4  # 2 cases x 2 rounds
    assert "REGRESSION" in cmp.render(base, pr, list(rows.values()))


def test_ab_improvement(tmp_path, fake):
    rows, _, _ = _ab(tmp_path, fake, 100.0, 80.0)
    assert rows["case_a"]["test_status_results"] == "IMPROVED"


def test_git_metadata_does_not_use_enclosing_workspace_for_installed_wheel(
    tmp_path, monkeypatch
):
    package_root = tmp_path / ".tmp" / "base_site"
    package_root.mkdir(parents=True)

    def fake_git(path, *args):
        if args == ("rev-parse", "--show-toplevel"):
            return str(ROOT)
        return "pr-sha"

    monkeypatch.setattr(run_mod, "_git", fake_git)
    assert run_mod._git_metadata(package_root) == (None, False, None)


def test_git_metadata_reads_commit_from_source_checkout(tmp_path, monkeypatch):
    package_root = tmp_path / "checkout"
    package_root.mkdir()

    def fake_git(path, *args):
        if args == ("rev-parse", "--show-toplevel"):
            return str(package_root)
        return "source-sha"

    monkeypatch.setattr(run_mod, "_git", fake_git)
    assert run_mod._git_metadata(package_root) == ("source-sha", True, "source-sha")


def test_failed_invocation_is_broken(tmp_path, fake):
    rows, _, pr = _ab(tmp_path, fake, 100.0, -1.0, rounds=1)
    assert rows["<invocation 0>"]["test_status_results"] == "BROKEN"
    assert rows["case_a"]["test_status_results"] == "MISSING"
    assert cmp.has_bad(list(rows.values()))
    err = [r for r in pr["results"] if r["status"] == "ERROR"]
    assert err and "boom" in err[0]["note"]


def test_unsupported_arch_is_a_skip_placeholder(tmp_path, fake, monkeypatch):
    monkeypatch.setattr(
        run_mod, "fingerprint", lambda b, shim: {"label": b.label, "arch": "xe3p"}
    )
    entry = Entry(
        name="fake.gated",
        group="fake",
        module="fakebench",
        tiers={"smoke": [[]]},
        unsupported_on={"xe3p": "no varlen"},
    )
    # Both builds would crash if run: the gate must not start them.
    rows, base, _ = _ab(tmp_path, entry, -1.0, -1.0, rounds=1)
    assert [r["status"] for r in base["results"]] == ["SKIP"]
    assert base["results"][0]["note"] == "no varlen"
    assert rows["<invocation 0>"]["test_status_results"] == "SKIP"
    assert not cmp.has_bad(list(rows.values()))


def _doc(label, recs):
    return {
        "meta": {"label": label},
        "results": [
            {"entry": "e", "threshold": 0.03, "min_delta_us": 5.0, "metric": "e2e", **r}
            for r in recs
        ],
    }


@pytest.mark.parametrize(
    "base_us,pr_us,expected",
    [
        (10.0, 14.0, "SAME"),  # +40% but only 4 us
        (100.0, 104.0, "SAME"),  # +4%, 4 us
        (100.0, 102.9, "SAME"),  # under 3%
        (200.0, 210.0, "REGRESSION"),  # +5%, 10 us
        (200.0, 190.0, "IMPROVED"),  # -5%, 10 us
    ],
)
def test_needs_both_percent_and_microseconds(base_us, pr_us, expected):
    base = _doc("base", [{"case": "c", "status": "OK", "latency_us": base_us}])
    pr = _doc("pr", [{"case": "c", "status": "OK", "latency_us": pr_us}])
    (row,) = cmp.compare(base, pr)
    assert row["test_status_results"] == expected


def test_noise_widens_the_limit():
    base = _doc(
        "base", [{"case": "c", "status": "OK", "latency_us": v} for v in (80, 100, 120)]
    )
    pr = _doc("pr", [{"case": "c", "status": "OK", "latency_us": 110}])
    (row,) = cmp.compare(base, pr)
    assert row["limit"] == pytest.approx(0.2)  # half of the 40% base range
    assert row["test_status_results"] == "SAME"


def test_status_results():
    ok = {"status": "OK", "latency_us": 1.0}
    base = _doc(
        "base",
        [
            {"case": "x", **ok},
            {"case": "y", "status": "OOM", "latency_us": None},
            {"case": "z", "status": "UNSUPPORTED", "latency_us": None},
        ],
    )
    pr = _doc(
        "pr",
        [
            {"case": "x", "status": "CHECK_FAIL", "latency_us": 1.0},
            {"case": "y", **ok},
            {"case": "z", "status": "UNSUPPORTED", "latency_us": None},
        ],
    )
    results = {r["case"]: r["test_status_results"] for r in cmp.compare(base, pr)}
    assert results == {"x": "BROKEN", "y": "FIXED", "z": "SKIP"}
    assert cmp.has_bad(cmp.compare(base, pr))


def test_compare_cli_refuses_different_cards(tmp_path):
    base = _doc("base", [{"case": "c", "status": "OK", "latency_us": 1.0}])
    pr = _doc("pr", [{"case": "c", "status": "OK", "latency_us": 1.0}])
    base["meta"]["device"], pr["meta"]["device"] = "card0", "card1"
    (tmp_path / "b.json").write_text(json.dumps(base))
    (tmp_path / "p.json").write_text(json.dumps(pr))
    with pytest.raises(SystemExit, match="device"):
        main(["compare", str(tmp_path / "b.json"), str(tmp_path / "p.json")])
    assert (
        main(["compare", str(tmp_path / "b.json"), str(tmp_path / "p.json"), "--force"])
        == 0
    )


def test_compare_cli_entry_threshold_overrides_global(tmp_path, capsys):
    base = _doc("base", [{"case": "c", "status": "OK", "latency_us": 200.0}])
    pr = _doc("pr", [{"case": "c", "status": "OK", "latency_us": 208.0}])
    (tmp_path / "b.json").write_text(json.dumps(base))
    (tmp_path / "p.json").write_text(json.dumps(pr))

    result = main(
        [
            "compare",
            str(tmp_path / "b.json"),
            str(tmp_path / "p.json"),
            "--threshold",
            "0.02",
            "--entry-threshold",
            "e=0.045",
        ]
    )

    assert result == 0
    report = capsys.readouterr().out
    assert "[THRESHOLD] e: 4.5% (entry override)" in report
    assert "| SAME | e |" in report
    assert "| 4.5% |" in report


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-0.01"])
def test_compare_cli_rejects_invalid_entry_threshold(value):
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "compare",
                "base.json",
                "pr.json",
                "--entry-threshold",
                f"e={value}",
            ]
        )
    assert exc_info.value.code == 2


def test_reporter(tmp_path, monkeypatch):
    monkeypatch.delenv(reporter.OUT_ENV, raising=False)
    reporter.record("c", 1.0, metric="e2e")  # no-op without the env var
    out = tmp_path / "o.jsonl"
    monkeypatch.setenv(reporter.OUT_ENV, str(out))
    reporter.record("c", 1.0, metric="device", bw_gbs=2.0)
    assert json.loads(out.read_text())["bw_gbs"] == 2.0
    with pytest.raises(ValueError):
        reporter.record("c", 1.0, metric="wall")


def _kernel_groups():
    body = re.search(
        r"XPU_KERNEL_GROUPS = \{(.*?)\}", (ROOT / "setup.py").read_text(), re.S
    ).group(1)
    return set(body.replace('"', "").replace(",", " ").split())


def test_every_kernel_group_has_an_entry():
    missing = _kernel_groups() - {e.group for e in ENTRIES}
    assert not missing, f"kernel groups without a benchmark entry: {sorted(missing)}"


def test_manifest_is_consistent():
    groups = _kernel_groups()
    assert len({e.name for e in ENTRIES}) == len(ENTRIES)
    for e in ENTRIES:
        assert e.group in groups, e.name
        assert (ROOT / (e.module.replace(".", "/") + ".py")).is_file(), e.module
        assert "smoke" in e.tiers, e.name
    with pytest.raises(ValueError, match="unknown kernels"):
        select(["nope"])


def test_round_banners_and_group_elapsed(tmp_path, fake, monkeypatch, capsys):
    timestamps = iter([10.0, 11.0, 20.0, 22.0, 30.0, 33.0, 40.0, 44.0])
    monkeypatch.setattr(run_mod.time, "perf_counter", lambda: next(timestamps))
    _, base, pr = _ab(tmp_path, fake, 100.0, 100.0)
    output = capsys.readouterr().out
    assert output.count("[MICROBENCH] Round") == 2
    assert (
        f"{'=' * 64}\n[MICROBENCH] Round 1/2 | Order: base -> pr\n{'=' * 64}" in output
    )
    assert (
        f"{'=' * 64}\n[MICROBENCH] Round 2/2 | Order: pr -> base\n{'=' * 64}" in output
    )
    assert "Kernel:" not in output
    assert base["meta"]["elapsed_seconds_by_group"] == {"fake": 5.0}
    assert pr["meta"]["elapsed_seconds_by_group"] == {"fake": 5.0}


def test_group_rounds_override_runs_every_entry_in_selected_groups(tmp_path, fake, capsys):
    entries = [
        fake,
        Entry("bsa.sweep", "bsa", fake.module, tiers={"smoke": [[]]}),
        Entry("sageattn.v2", "sageattn", fake.module, tiers={"smoke": [[]]}),
        Entry("sageattn.v3", "sageattn", fake.module, tiers={"smoke": [[]]}),
        Entry("sparse_mla_prefill.fwd", "sparse_mla_prefill", fake.module, tiers={"smoke": [[]]}),
        Entry("sparse_mla_prefill.tpa", "sparse_mla_prefill", fake.module, tiers={"smoke": [[]]}),
    ]
    builds = [
        run_mod.Build("base", _lib(tmp_path, "base", 100.0)),
        run_mod.Build("pr", _lib(tmp_path, "pr", 100.0)),
    ]
    paths = run_mod.run(
        entries,
        "smoke",
        builds,
        2,
        tmp_path / "group-rounds",
        {"bsa": 4, "sageattn": 4, "sparse_mla_prefill": 4},
    )
    base, pr = (cmp.load(paths[label]) for label in ("base", "pr"))

    for doc in (base, pr):
        by_entry = {
            name: [record for record in doc["results"] if record["entry"] == name]
            for name in (
                "fake.bench",
                "bsa.sweep",
                "sageattn.v2",
                "sageattn.v3",
                "sparse_mla_prefill.fwd",
                "sparse_mla_prefill.tpa",
            )
        }
        assert {name: len(records) for name, records in by_entry.items()} == {
            "fake.bench": 4,
            "bsa.sweep": 8,
            "sageattn.v2": 8,
            "sageattn.v3": 8,
            "sparse_mla_prefill.fwd": 8,
            "sparse_mla_prefill.tpa": 8,
        }
        assert {record["round"] for record in by_entry["bsa.sweep"]} == {0, 1, 2, 3}
        assert doc["meta"]["rounds_by_group"] == {
            "fake": 2,
            "bsa": 4,
            "sageattn": 4,
            "sparse_mla_prefill": 4,
        }

    report = cmp.render(base, pr, cmp.compare(base, pr))
    output = capsys.readouterr().out
    assert "[MICROBENCH] bsa: 4 rounds" in output
    assert "group overrides: bsa=4, sageattn=4, sparse_mla_prefill=4" in report


def test_kernel_summary_follows_table_and_counts_unique_comparisons():
    base_records = [
        {"entry": "gdn.prefill", "case": "faster", "status": "OK", "latency_us": 100.0},
        {"entry": "gdn.decode", "case": "same", "status": "OK", "latency_us": 100.0},
        {"entry": "mhc.pre", "case": "slower", "status": "OK", "latency_us": 100.0},
        {"entry": "mhc.post", "case": "broken", "status": "OK", "latency_us": 100.0},
        {
            "entry": "mhc.post",
            "case": "skip",
            "status": "UNSUPPORTED",
            "latency_us": None,
        },
        {"entry": "mhc.pre", "case": "missing", "status": "OK", "latency_us": 100.0},
        {"entry": "mhc.pre", "case": "fixed", "status": "ERROR", "latency_us": None},
    ]
    pr_records = [
        {**base_records[0], "latency_us": 80.0},
        base_records[1],
        {**base_records[2], "latency_us": 120.0},
        {**base_records[3], "status": "ERROR", "latency_us": None},
        base_records[4],
        {**base_records[6], "status": "OK", "latency_us": 100.0},
        {"entry": "mhc.post", "case": "new", "status": "OK", "latency_us": 100.0},
    ]
    base = _doc(
        "base",
        [
            {**record, "round": round_index}
            for round_index in range(2)
            for record in base_records
        ],
    )
    pr = _doc(
        "pr",
        [
            {**record, "round": round_index}
            for round_index in range(2)
            for record in pr_records
        ],
    )
    base["meta"].update(
        tier="smoke", rounds=2, elapsed_seconds_by_group={"gdn": 1.25, "mhc": 3.0}
    )
    pr["meta"].update(
        tier="smoke", rounds=2, elapsed_seconds_by_group={"gdn": 2.75, "mhc": 5.0}
    )
    report = cmp.render(base, pr, cmp.compare(base, pr))
    assert report.rindex("\n| ") < report.index("[MICROBENCH SUMMARY]")
    assert "[MICROBENCH SUMMARY] pr vs base | smoke | 2 rounds" in report
    table = {
        parts[0]: parts[1:]
        for line in report.splitlines()
        if (parts := line.split()) and parts[0] in {"gdn", "mhc", "TOTAL"}
    }
    assert table["gdn"] == ["2", "1", "1", "0", "0", "0", "0", "0", "4.0s"]
    assert table["mhc"] == ["6", "0", "0", "1", "2", "1", "1", "1", "8.0s"]
    assert table["TOTAL"] == ["8", "1", "1", "1", "2", "1", "1", "1", "12.0s"]
    assert "Result: FAIL" in report
    assert "Reason: mhc: 1 regression, 1 broken, 1 missing" in report


def test_kernel_summary_without_timing_preserves_pass_result():
    base = _doc("base", [{"case": "same", "status": "OK", "latency_us": 100.0}])
    pr = _doc("pr", [{"case": "same", "status": "OK", "latency_us": 100.0}])
    report = cmp.render(base, pr, cmp.compare(base, pr))
    total = next(
        line.split() for line in report.splitlines() if line.startswith("TOTAL")
    )
    assert total[-1] == "-"
    assert "Result: PASS" in report
    assert "Reason:" not in report


def test_ab_cli_saves_summary_after_full_table(tmp_path, fake, monkeypatch, capsys):
    monkeypatch.setattr(
        "benchmarks.regression.__main__.select", lambda kernels, tier: [fake]
    )
    base_lib = _lib(tmp_path, "base", 100.0)
    pr_lib = _lib(tmp_path, "pr", 100.0)
    output_dir = tmp_path / "results"
    assert (
        main(
            [
                "ab",
                "--base-lib",
                str(base_lib),
                "--pr-lib",
                str(pr_lib),
                "--kernels",
                "fake",
                "--rounds",
                "2",
                "--group-rounds",
                "fake=3",
                "--out-dir",
                str(output_dir),
            ]
        )
        == 0
    )
    report = (output_dir / "report.md").read_text()
    output = capsys.readouterr().out
    assert report.index("| SAME |") < report.index("[MICROBENCH SUMMARY]")
    assert "group overrides: fake=3" in report
    assert "[MICROBENCH] fake: 3 rounds" in output
    assert "Result: PASS" in report
    assert output.endswith(report + "\n")


@pytest.fixture
def phhybrid_benchmark(monkeypatch):
    spec = spec_from_file_location(
        "benchmarks._phhybrid_regression",
        ROOT / "benchmarks/bench_sageattn_phhybrid.py",
    )
    bench = module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(
            sys.modules, "deepklox", SimpleNamespace(sageattn_phhybrid=lambda: None)
        )
        imports.setitem(
            sys.modules,
            "deepklox.phhybrid_interface",
            SimpleNamespace(
                _HAS_PHYBRID=False,
                _HAS_V3_PURE=False,
                _HAS_V3_HYBRID=False,
                _is_cri=lambda: False,
            ),
        )
        spec.loader.exec_module(bench)

    return bench


@pytest.mark.parametrize("sequence", [33, 75600])
@pytest.mark.parametrize("route", ["--fallback-backend", "--compare-fallbacks"])
@pytest.mark.parametrize("mode", ["K", "Q", "QK"])
def test_phhybrid_cli_non_aligned_mxfp8_reaches_dispatch(
    phhybrid_benchmark, sequence, route, mode, monkeypatch
):
    bench = phhybrid_benchmark
    argv = [
        "bench",
        "--heads",
        "2",
        "--outlier-heads",
        "1",
        "--seq-length",
        str(sequence),
        "--outlier-mode",
        mode,
        route,
    ]
    if route == "--fallback-backend":
        argv.append("mxfp8")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(bench.torch.xpu, "is_available", lambda: True)
    monkeypatch.setattr(bench, "_HAS_PHYBRID", True)
    monkeypatch.setattr(bench, "_is_cri", lambda: True)

    def stop_before_allocation(*args, **kwargs):
        raise RuntimeError("reached input preparation")

    monkeypatch.setattr(bench.torch, "Generator", stop_before_allocation)
    with pytest.raises(RuntimeError, match="reached input preparation"):
        bench.main()


@pytest.mark.parametrize("route", ["--fallback-backend", "--compare-fallbacks"])
@pytest.mark.parametrize(
    "options,match",
    [
        (["--kv-seq-length", "64"], "self-attention only"),
        (["--breakdown"], "BF16 fallback only"),
    ],
)
def test_phhybrid_cli_mxfp8_keeps_unsupported_checks(
    phhybrid_benchmark, route, options, match, monkeypatch
):
    argv = ["bench", "--heads", "2", "--seq-length", "33", route]
    if route == "--fallback-backend":
        argv.append("mxfp8")
    monkeypatch.setattr(sys, "argv", argv + options)
    with pytest.raises(SystemExit, match=match):
        phhybrid_benchmark.main()


@pytest.mark.parametrize("mode,gbps", [("K", 204.8), ("Q", 307.2), ("QK", 307.2)])
def test_phhybrid_selector_bandwidth_counts_calibration_reads(
    phhybrid_benchmark, mode, gbps, monkeypatch, capsys
):
    import torch.profiler

    event = SimpleNamespace(name="HeadAmax", self_device_time_total=1000.0)
    prof = SimpleNamespace(events=lambda: [event])
    monkeypatch.setattr(torch.profiler, "profile", lambda **kwargs: nullcontext(prof))
    monkeypatch.setattr(
        phhybrid_benchmark.torch.xpu, "synchronize", lambda device: None
    )
    flushes = []
    monkeypatch.setattr(
        phhybrid_benchmark, "flush_l2_cache",
        lambda mode, device: flushes.append((mode, device))
    )
    phhybrid_benchmark._profile_breakdown(
        lambda: None,
        "xpu:0",
        40,
        1,
        10000,
        20000,
        128,
        outlier_mode=mode,
        iterations=1,
    )
    output = capsys.readouterr().out
    assert flushes == [("dirty", "xpu:0")]
    assert f"({gbps:6.1f} GB/s)" in output
    assert "0.0 TOPS" in output


def _load_timing_benchmark(monkeypatch, filename, symbols):
    spec = spec_from_file_location("benchmarks._timing_regression", ROOT / "benchmarks" / filename)
    bench = module_from_spec(spec)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "deepklox", SimpleNamespace(**symbols))
        spec.loader.exec_module(bench)
    return bench


@pytest.mark.parametrize("flush", [False, True])
def test_moe_permute_device_timing_preserves_cache_policy(monkeypatch, flush):
    bench = _load_timing_benchmark(monkeypatch, "benchmark_moe_permute_layer.py", {
        name: lambda: None for name in (
            "MoEPermuteWorkspace", "moe_gemm", "moe_permute", "moe_unpermute",
            "prepack_moe_weights_xe3"
        )
    })
    calls = []
    monkeypatch.setattr(bench, "bench_gpu_time", lambda fn, **kw: calls.append((fn, kw)) or [1., 2., 3.])
    result = bench.device_times(SimpleNamespace(stage=lambda name: name), 3, flush)
    assert result == dict.fromkeys(bench.STAGES, 2000.)
    assert [name for name, kw in calls] == list(bench.STAGES)
    for name, kw in calls:
        assert kw["enable_profiler"] is True
        assert kw["cold_l2_cache"] is flush
        assert kw["l2_flush_mode"] == "dirty"
        assert kw["repeat_iters"] == 3


@pytest.mark.parametrize("timer", ["event", "graph", "profiler"])
@pytest.mark.parametrize("cache", ["dirty", "clean", "hot"])
@pytest.mark.parametrize("rotate_mb", [0, 64])
def test_kda_report_describes_selected_timing(monkeypatch, capsys, timer, cache, rotate_mb):
    from benchmarks.utils import bench_mode_line

    spec = spec_from_file_location("benchmarks._kda_report_regression", ROOT / "benchmarks/benchmark_kda.py")
    bench = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, bench)
    with monkeypatch.context() as imports:
        imports.setitem(sys.modules, "deepklox", SimpleNamespace(
            kda_decode=None, kda_mtp=None, kda_prefill=None
        ))
        spec.loader.exec_module(bench)
    command = ["benchmark_kda.py", "--mode", "decode", "--timer", timer,
               "--rotate-mb", str(rotate_mb)]
    command += ["--hot-l2"] if cache == "hot" else ["--l2-flush", cache]
    monkeypatch.setattr(sys, "argv", command)
    monkeypatch.setattr(bench, "build_cases", lambda args: [SimpleNamespace(mode="decode", name="test")])
    monkeypatch.setattr(bench, "benchmark_case", lambda *args: {"backend": "-", "latency_us": 1.0})
    monkeypatch.setattr(bench, "record", lambda *args: None)
    monkeypatch.setattr(bench, "print_markdown", lambda *args: None)
    monkeypatch.setattr(bench.torch.xpu, "empty_cache", lambda: None)
    bench.main()
    text = capsys.readouterr().out
    expected = bench_mode_line(SimpleNamespace(
        timer=timer, hot_l2=cache == "hot", l2_flush=cache,
        warmup=5, iters=25
    ))
    assert f"Latency: {expected}" in text
    assert "summed XPU" not in text and "L2-hot" not in text
    assert ("including inter-kernel gaps" in text) == (timer == "profiler")
    assert ("inputs rotated over 64 MB" if rotate_mb else "one input set") in text


@pytest.mark.parametrize("cache", ["flush", "hot"])
def test_moe_permute_region_selects_dirty_sweep(monkeypatch, cache):
    bench = _load_timing_benchmark(monkeypatch, "benchmark_moe_permute_layer.py", {
        name: lambda: None for name in (
            "MoEPermuteWorkspace", "moe_gemm", "moe_permute", "moe_unpermute",
            "prepack_moe_weights_xe3"
        )
    })
    calls = []
    monkeypatch.setattr(bench.torch.xpu, "device_count", lambda: 1)
    monkeypatch.setattr(bench.torch.xpu, "get_device_name", lambda: "test device")
    monkeypatch.setattr(bench.deepklox, "__file__", "test runtime", raising=False)
    monkeypatch.setattr(bench, "partial", lambda fn, mode: calls.append((fn, mode)))
    assert bench.main(["--cases", "--cache", cache]) == 0
    assert calls == ([(bench.flush_l2_cache, "dirty")] if cache == "flush" else [])


@pytest.mark.parametrize("timer", ["event", "graph", "profiler"])
@pytest.mark.parametrize("warmup,iters", [(0, 0), (2, 3)])
@pytest.mark.parametrize("entrypoint", ["timed", "bench"])
def test_conv_timing_honors_backend_and_counts(monkeypatch, timer, warmup, iters, entrypoint):
    bench = _load_timing_benchmark(monkeypatch, "benchmark_conv1d_silu_cc1d.py", {
        name: lambda: None for name in (
            "causal_conv1d_prepare_weight", "causal_conv1d_varlen", "causal_conv1d_varlen_update"
        )
    })
    calls = []
    monkeypatch.setattr(bench, "bench_gpu_time", lambda fn, **kw: calls.append(kw) or [1., 2., 3.])
    args = SimpleNamespace(timer=timer, warmup=warmup, iters=iters, hot_l2=False,
                           l2_flush="dirty", kernel_name="CausalConv1d")
    getattr(bench, entrypoint)(args, lambda: None, warmup, iters)
    assert calls[0]["use_xpu_graph"] == (timer == "graph")
    assert calls[0]["enable_profiler"] == (timer == "profiler")
    assert calls[0]["dry_run_iters"] == (warmup or None)
    assert calls[0]["repeat_iters"] == (iters or None)


def test_settle_device_preserves_custom_and_disabled_warmup(monkeypatch):
    from benchmarks import utils

    calls = []
    monkeypatch.setattr(utils, "_PROCESS_SETTLED", [False])
    monkeypatch.setattr(utils.torch.xpu, "synchronize", lambda: None)
    clock = iter([0., .001])
    monkeypatch.setattr(utils.time, "perf_counter", lambda: next(clock))
    utils.settle_device(lambda: calls.append(1), warmup_ms=0)
    assert calls == [] and not utils._PROCESS_SETTLED[0]
    utils.settle_device(lambda: calls.append(1), warmup_ms=3)
    assert len(calls) == 5
    utils.settle_device(lambda: calls.append(1), warmup_ms=3)
    assert len(calls) == 5


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("active,extra", [(8, 4), (1, 1), (0, 0)])
@pytest.mark.parametrize("kv_format,extra_format", [("v32", "same"), ("v41", "same"), ("v41", "mxfp4")])
def test_sparse_decode_uses_swept_profiler_for_active_lengths(
    monkeypatch, graph, active, extra, kv_format, extra_format
):
    launches = []
    bench = _load_timing_benchmark(monkeypatch, "benchmark_flash_mla.py", {
        "flash_attn_with_kvcache": lambda: None,
        "flash_mla_sparse_fwd": lambda: None,
        "flash_mla_with_kvcache": lambda *args, **kw: launches.append(kw),
    })
    device = bench.torch.device("cpu")
    monkeypatch.setattr(bench.torch, "device", lambda name: device)
    monkeypatch.setattr(bench, "_pack_sparse_fp8_kv", lambda kv, fmt: kv)
    monkeypatch.setattr(bench, "SPARSE_INDICES_MODE", "contiguous")
    monkeypatch.setattr(bench, "DECODE_XPU_GRAPH", graph)
    monkeypatch.setattr(bench, "DECODE_EXTRA_KV_FORMAT", extra_format)
    calls = []

    def time_call(fn, **kw):
        calls.append(kw)
        fn(*kw["input_args"])
        return [1.]

    monkeypatch.setattr(bench, "bench_gpu_time", time_call)
    result = bench.run_flash_mla_sparse_decode_fp8_one(
        1, 1, 64, 16, 1, bench.KV_FORMAT_D_QK[kv_format], 512,
        8, 4, active, extra, bench.torch.bfloat16, kv_format
    )
    assert (result["topk_length"], result["extra_topk_length"]) == (active, extra)
    assert calls[0]["enable_profiler"] is True
    assert calls[0]["use_xpu_graph"] is graph
    assert calls[0]["cold_l2_cache"] is True
    assert launches[0]["topk_length"].tolist() == [active]
    assert launches[0]["extra_topk_length"].tolist() == [extra]
    extra_cache = launches[0]["extra_k_cache"]
    if extra_format == "mxfp4":
        assert extra_cache.dtype == bench.torch.uint8
        assert extra_cache.shape[-1] == bench.V41_MXFP4_HEAD_BYTES
    else:
        assert extra_cache.shape[-1] == bench.KV_FORMAT_D_QK[kv_format]


@pytest.fixture
def benchmark_l2_config(monkeypatch):
    from benchmarks import utils

    monkeypatch.delenv("DEEPKLOX_BENCHMARK_L2_BYTES", raising=False)
    monkeypatch.delenv("DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER", raising=False)
    monkeypatch.setattr(utils, "_FLUSH_BUFFERS", {})
    monkeypatch.setattr(utils.torch.xpu, "current_device", lambda: 0)
    monkeypatch.setattr(
        utils.torch.xpu, "get_device_properties",
        lambda index: SimpleNamespace(last_level_cache_size=32 << 20)
    )
    monkeypatch.setattr(
        utils.torch, "empty", lambda numel, **kwargs: SimpleNamespace(numel=lambda: numel)
    )
    return utils


def test_benchmark_l2_query_and_override(benchmark_l2_config, monkeypatch):
    utils = benchmark_l2_config
    assert utils.get_l2_cache_size() == 32 << 20
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_BYTES", str(16 << 20))
    assert utils.get_l2_cache_size() == 16 << 20
    monkeypatch.delenv("DEEPKLOX_BENCHMARK_L2_BYTES")
    monkeypatch.setattr(utils.torch.xpu, "get_device_properties", lambda index: SimpleNamespace())
    with pytest.raises(RuntimeError, match="DEEPKLOX_BENCHMARK_L2_BYTES"):
        utils.get_l2_cache_size()


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "nan", ""])
def test_benchmark_l2_rejects_invalid_override(benchmark_l2_config, monkeypatch, value):
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_BYTES", value)
    with pytest.raises(ValueError):
        benchmark_l2_config.get_l2_cache_size()


@pytest.mark.parametrize("value", ["0", "1", "1.5", "1.999", "-1", "nan", "inf", "bad", ""])
def test_benchmark_l2_rejects_invalid_multiplier(benchmark_l2_config, monkeypatch, value):
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER", value)
    with pytest.raises(ValueError):
        benchmark_l2_config.get_flush_buffer()


def test_benchmark_l2_flush_cache_tracks_configuration(benchmark_l2_config, monkeypatch):
    utils = benchmark_l2_config
    first = utils.get_flush_buffer(0)
    assert first.numel() * 4 == utils.get_l2_flush_size(0) == 64 << 20
    assert utils.get_flush_buffer(0) is first
    assert utils.get_flush_buffer(1) is not first
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_SIZE_MULTIPLIER", "2.5")
    second = utils.get_flush_buffer(0)
    assert second is not first
    assert second.numel() * 4 == utils.get_l2_flush_size(0) == 80 << 20
    assert utils.get_flush_buffer(0) is second
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_BYTES", "1048577")
    third = utils.get_flush_buffer(0)
    assert third is not second
    assert third.numel() * 4 == utils.get_l2_flush_size(0) == 2621444
    monkeypatch.setenv("DEEPKLOX_BENCHMARK_L2_BYTES", "1")
    assert utils.get_l2_flush_size(0) == 1 << 20
