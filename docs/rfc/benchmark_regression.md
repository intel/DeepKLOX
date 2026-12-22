# RFC: Benchmark regression harness for Intel GPU D-Series (formerly Crescent Island)

Status: draft

## Problem

Kernel PRs are benchmarked by hand: each author picks shapes, a timer and a
baseline, so results are not comparable across PRs and regressions in kernels
the PR did not target go unnoticed. The ~35 scripts in `benchmarks/` print
different tables and none can be compared automatically.

## Goals

1. One command A/B-tests a PR against its base on **any Intel GPU D-Series card** and reports
   a signed delta per case.
2. Every kernel group in `setup.py` has at least one benchmark entry.
3. The same command later runs from GitHub Actions (out of scope here).

Non-goals: absolute performance targets, projection models, dashboards.

## Methodology

| Rule | Why |
|---|---|
| Base and PR run on the same card, same session, interleaved per invocation, order alternating per round (A B, B A, ...). | Removes card-to-card, driver and clock drift from the delta. |
| Benchmark code comes from one checkout for both builds; only `deepklox` differs. | Same shapes, timer and case names on both sides. |
| Median over `--rounds` (default 2) processes per side; re-run a flagged entry with `--rounds 3`. | Repeated rounds provide a noise estimate. |
| Flag only if `abs(delta) > max(threshold, noise)` **and** the absolute change > `min_delta_us`; noise is half the larger relative range across rounds. Defaults per entry: 3% and 5 us (both must be exceeded). | Noisy cases and sub-5 us changes on tiny kernels do not raise false alarms. |
| Each record states its metric: `device` (profiler kernel sum) or `e2e` (event, launch included). Only like is compared with like. | The two differ a lot for small kernels. |
| Inputs built outside the timed region, L2 cleaned before each call, warmup first. | Excludes setup and cache-cleaning work from the measurement. |
| A case whose correctness check fails is `CHECK_FAIL`, never a speedup. | A fast wrong kernel is a regression. |
| Each run file carries a fingerprint (device, driver, torch, host, commits, `ZE_AFFINITY_MASK`); `compare` refuses mismatches unless `--force`. | Prevents comparing different cards or stacks. |

test_status_results: `REGRESSION`, `BROKEN` (OK on base, not OK on PR), `MISSING` (case
gone on PR), `IMPROVED`, `FIXED`, `NEW`, `SAME`, `SKIP` (not OK on both).
`compare` exits 1 on `REGRESSION`, `BROKEN` or `MISSING`.

## Tiers

- `smoke`: 1-4 served shapes per entry. Run for
  every kernel PR.
- `full`: the sweeps. Before a release or for a kernel-focused PR.

## Design

```
benchmarks/regression/
  reporter.py   record(case, latency_us, metric=, status=, **extra) -> JSONL
  entry.py      Entry(name, group, module, tiers, threshold, min_delta_us, timeout_s)
  entries/      one module per kernel family, each an ENTRIES list
  manifest.py   loads every entries/*.py; select by group or entry name
  run.py        runs entries per build, fingerprints, writes <label>.json
  compare.py    base vs PR -> test_status_results, markdown report
  __main__.py   CLI: list | run | compare | ab
  build_ref.sh  build a git ref (CI flags) into <dir>/site
```

- A benchmark reports through `reporter.record()`. It is a no-op unless the
  harness sets `DEEPKLOX_BENCH_OUT`, so scripts behave as before by hand.
- The harness runs each invocation as `python -P -m <module>` with
  `PYTHONPATH=<shim>:<build>`; the shim exposes only this checkout's
  `benchmarks`, so the build under test is the `deepklox` that gets imported.
- Process failures become `ERROR` / `TIMEOUT` / `NO_RESULTS` records, so a
  crash on the PR shows up as `BROKEN`.

## Usage

```bash
# Build base and PR (only the groups you bench).
MAX_JOBS=32 benchmarks/regression/build_ref.sh origin/main /tmp/dk_base gdn
MAX_JOBS=32 benchmarks/regression/build_ref.sh my-branch   /tmp/dk_pr   gdn

# A/B on the current card; report in bench_results/report.md.
ZE_AFFINITY_MASK=0 python -m benchmarks.regression ab \
    --base-lib /tmp/dk_base/site --pr-lib /tmp/dk_pr/site --kernels gdn --tier smoke

# Or record one build now and compare later, on the same card.
python -m benchmarks.regression run --lib /tmp/dk_pr/site --label pr
python -m benchmarks.regression compare bench_results/base.json bench_results/pr.json
```

## Onboarding a benchmark

1. Call `reporter.record()` once per case, with a case name that is stable
   and unique within the entry (failures included), and the script's status;
   `reporter.status_for(exc)` maps OOM / unsupported errors.
2. Add an `Entry` to `entries/<family>.py` with `smoke` (served shapes) and
   `full` invocations (each process under ~10 min).
3. Run `ab` with the same build on both sides (A/A); if the spread nears the
   threshold, raise that entry's `threshold` or switch it to `device` time.
4. If an arch cannot run it yet, set `unsupported_on={"<arch>": "<reason>"}`:
   it stays in the report as a `SKIP` placeholder there.

`tests/test_bench_regression.py` (CPU only) fails when a kernel group in
`setup.py` has no entry, or an entry names a missing module or group.

## Coverage

65 entries, every kernel group in `setup.py`. New benchmarks:
`benchmark_norm.py`, `benchmark_activation.py`, `benchmark_kpool.py`,
`benchmark_moe_aux.py`, `benchmark_megamoe_regression.py`, `benchmark_flash_mha_decode.py`
(shared runner `kernel_bench_common.py`).

| Group | Entries | Smoke / full invocations | Benchmark |
|---|---:|---:|---|
| activation | 1 | 1 / 10 | `benchmark_activation.py` |
| bsa | 1 | 3 / 26 | `bsa/sweep_bsa.py` |
| causal_conv1d | 6 | 7 / 21 | `benchmark_causal_conv1d.py`, `benchmark_conv1d_silu_cc1d.py` |
| gated_mla_gemm | 2 | 2 / 8 | `benchmark_gated_mla_gemm.py`, `benchmark_gemm.py` |
| gdn | 3 | 4 / 10 | `benchmark_op_gdn.py` |
| hc | 1 | 1 / 1 | `benchmark_hc.py` |
| ihc | 4 | 6 / 12 | `benchmark_ihc.py` |
| kda | 3 | 7 / 16 | `benchmark_kda.py` |
| kpool | 6 | 6 / 13 | `benchmark_kpool.py` |
| mha_decode | 2 | 2 / 6 | `benchmark_flash_mha_decode.py` |
| mha_prefill | 2 | 2 / 7 | `benchmark_flash_mha_prefill{,_fp8}.py` |
| mhc | 5 | 7 / 42 | `benchmark_mhc.py` |
| mla_decode, sparse_mla_decode, sparse_mla_prefill | 1 each | 2 / 4, 2 / 3, 2 / 2 | `benchmark_flash_mla.py` |
| moe | 4 | 5 / 13 | `benchmark_moe_aux.py`, `benchmark_megamoe_regression.py` |
| moe_gemm | 3 | 3 / 6 | `benchmark_moe_gemm.py` |
| mqa_logits | 2 | 4 / 6 | `benchmark_mqa_logits.py`, `benchmark_sparse_mqa_logits.py` |
| norm | 7 | 8 / 30 | `benchmark_norm.py` |
| ple | 1 | 1 / 1 | `benchmark_hc_ple_mqa.py` |
| qsa | 3 | 4 / 16 | `benchmark_qsa.py`, `benchmark_qsa_prepare.py`, `bench_qsa_prefill.py` |
| router_gemm | 2 | 2 / 6 | `benchmark_router_gemm.py`, `benchmark_gemm.py` |
| sageattn | 4 | 7 / 48 | `bench_sageattn_tops.py`, `bench_sageattn_v3{,_hybrid}_tops.py`, `bench_sageattn_phhybrid.py` |

Not entries: `profile_*.py`, `prefill_qsa_xpu_fp8.py`, `qsa_common.py`.

## Validation procedure

- Run the CPU harness tests.
- Run the smoke tier on a supported device to check entry coverage.
- Compare the same build against itself (A/A) to check for false regressions.
- Inject a slowdown into selected cases and check that only those cases are
  flagged.
- Keep performance measurements in the PR report.

## Rollout

1. This change: harness, RFC, all kernel groups, CPU tests.
2. A manual GitHub workflow that calls `ab`, then a nightly `full` run on
   `main`.

## Open questions

1. Should a `CHECK_FAIL` on base (a known bad reference) block, or be `SKIP`?
2. Who owns thresholds per entry: kernel owners, set from their A/A spread?
3. `full` tier runtimes are not yet measured; entries may need splitting.
