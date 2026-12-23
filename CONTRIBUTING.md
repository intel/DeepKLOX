# Contributing to DeepKLOX

DeepKLOX is a kernel library for Intel GPUs. Kernel optimizations, new ops,
bug fixes and code-quality work are welcome. This page is the contract
between authors and reviewers. Coding rules for agents and humans live in
[`AGENTS.md`](AGENTS.md).

## Principle: AI explores, the author decides

You may use AI in any step: writing code, analysis, tests, profiling. The
bar for the engineer does not change. Understanding the problem, choosing
the design and weighing the trade-offs (performance, code size,
maintainability, fit with the repository design) stay with the author, no
matter how much of the code AI produced.

- **The author does the first review.** Understanding, judging and
  validating the change is the author's job. Review is an independent second
  line of defense, not a place to finish that work.
- **Disclose AI use** in the PR template (none / assisted / substantial, and
  which parts).
- **Own the change, not just the code.** You must be able to explain,
  without the AI:
  - what problem it solves and why this approach (e.g. how the
    optimization works and where the gain comes from);
  - its limitations and the conditions it relies on;
  - whether it helps only the target case, and whether it regresses or
    changes behavior for other shapes, dtypes or callers;
  - why each part of the diff is needed for the change.

  "The model wrote it" is not an answer in review.

## Before you start

- Sync with the latest `main`; CI rejects PR branches that do not contain it.
- New public Python/C++ interfaces and new kernel families start with an
  RFC (see [RFCs](#rfcs)).
- Set up the environment as described in [`AGENTS.md`](AGENTS.md#environment).
  Iterate on one kernel group with `DEEPKLOX_ENABLED_KERNELS=<group>`
  (`docs/advanced_build_options.md`).

## Scope and size

- **One logical change per PR.** Do not mix refactors, formatting or
  unrelated fixes with behavior changes.
- **Size guideline:** aim for at most ~500 added + deleted lines of source
  (`csrc/`, `deepklox/`, `setup.py`, `CMakeLists.txt`, `ci/`) per PR. Tests
  and benchmarks are not counted but must stay focused. Where possible, split
  larger work into PRs that are each complete and reviewable on their own
  (e.g. params + launcher, then kernel, then dispatch). This is not a hard
  limit: a PR above it is fine if its description explains why it cannot
  reasonably be split (e.g. a new kernel that is only testable end to end, or
  generated instantiations).

  ```bash
  git diff --numstat origin/main... -- csrc deepklox setup.py CMakeLists.txt ci \
    | awk '{a+=$1; d+=$2} END {print a+d}'
  ```

- **Only necessary code.** Cleaning up is the author's job, whoever wrote
  the code. Reviewers may ask to remove any of these on sight, without
  proving harm:
  - drive-by refactors or formatting outside the change;
  - comments that restate the code, or carry ticket ids, measured data or
    history (see "Comments" in [`AGENTS.md`](AGENTS.md#general-development-rules));
  - re-implementations of helpers that already exist (`csrc/utils.h`,
    sibling kernels in the group, sycl-tla APIs);
  - defensive checks on internal call paths whose invariants already hold
    (validate at the public op entry, not at every layer);
  - abstraction layers, templates or options with a single user;
  - dead code, commented-out code, debug prints, local logs and CSV/profile
    artifacts.

## Core modules and major changes

These PRs need a written self-justification (next section):

| Category | Examples |
|---|---|
| Kernel or host-launcher behavior | any functional change under `csrc/` |
| Dispatch and specialization | new template instance, tile config, split-KV heuristic, head-dim / dtype / GQA dispatch |
| Synchronization or memory lifetime | barriers, atomics, cross-work-group reductions, side queues/events, workspace reuse, async paths |
| Public API and registration | `deepklox/*_interface.py`, `csrc/flash_api.cpp`, op schema, defaults, dtypes |
| Build | `setup.py`, `CMakeLists.txt`, build flags, kernel groups |
| Submodule bump | `third-party/sycl-tla` (also follow "Submodule" in [`AGENTS.md`](AGENTS.md#submodule-third-partysycl-tla)) |
| Performance claim | any PR that states a speedup |

Docs-only, test-only (no tolerance changes) and CI-script fixes need only
the short PR description.

## Self-justification

Write it yourself, from your own understanding and measurements. AI may
polish the wording; the key decisions and evidence must be ones you can
defend without it. Conclusions without evidence are not enough.

The PR description (see [the template](.github/pull_request_template.md))
must state:

1. **Intent** — the problem and the user-visible effect.
2. **Core logic** — how it works, in a few sentences, and the files /
   functions where the core change is.
3. **Assumptions and preconditions** — shapes, dtypes, alignment, layout,
   head dims, sizes the code relies on. Specialized paths also declare them
   at the code entry as a short comment plus a `TORCH_CHECK` or dispatch
   condition (see [Boundary conditions](#boundary-conditions)).
4. **Approach and trade-offs** — alternatives considered, why this one; what
   it costs (code size, build time, binary size, maintenance).
5. **Risks** — where it helps, where it can hurt, what it does not cover.
6. **Validation** — correctness and performance: baseline commit, device and
   driver, shapes/dtypes, exact commands to reproduce, results, and what is
   **not** covered.
7. **Review focus** — the parts you are unsure about. Leave inline comments
   on the diff for tricky spots.

If the self-justification is missing or insufficient, reviewers return the
PR without a line-by-line review.

## Tests

Tests are part of the self-justification. State what scenarios they cover,
which failure mode each group of cases targets, and what is not covered.
Test count or coverage numbers do not replace this.

Insufficient tests:

- **Same-source reference** — the expected value copies the kernel's
  algorithm (same tiling, same split, same accumulation order) instead of an
  independent reference (plain PyTorch math, a trusted library, or
  closed-form values).
- **Happy path only** — no tails, unaligned sizes, extreme shapes or
  rejected inputs.
- **Loosened checks** — tolerances raised or asserts weakened to make a test
  pass, without explaining the numerical reason (dtype, accumulation order,
  quantization error) in the PR.
- **Unexplained tolerances** — a new test (especially for a new op or
  feature) whose tolerance has no stated derivation (see below).

### Tolerances for new tests

The author shows the logic of every new tolerance, so a reviewer can tell
it would catch a real bug.

- **Reference precision.** Compute the reference in FP32 (FP64 for
  FP32 kernels) from the same inputs the kernel sees; for quantized
  operands, dequantize them with the same scales first. The tolerance then
  measures the kernel's own error, not input quantization.
- **Derive from the dtype path.** Base the tolerance on the lowest
  precision on the compute path (input dtype, FP8 format, quantized
  intermediates such as P in attention) and on the accumulation length
  (head dim, K, seqlen) when error grows with it. Write the formula, not
  only the number.
- **Define it once.** Use a per-dtype / per-mode helper shared by the
  tests of the op (model: the `tolerance` property in
  `tests/mha_test_utils.py`), not magic numbers per test case. CI and full
  scope use the same tolerance.
- **Exact where exact.** Integer outputs, indices, top-k / routing results,
  copies, layout and packing transforms, and deterministic paths compare
  with `atol=0, rtol=0` (or `torch.equal`).
- **Tight, with evidence.** In the PR, report the maximum observed error
  over the test sweep next to the chosen tolerance, and keep a small margin.
  Show sensitivity at least once: the test fails when a typical bug is
  injected (dropped tail tile, wrong scale, narrower accumulator).
- **Right metric.** Elementwise `atol`/`rtol` by default; `atol` must be
  small relative to the output magnitude. Aggregate metrics (cosine
  similarity, relative L2) are allowed for quantized paths only together
  with a max-abs bound or a stated reason.

Also:

- Use `tests/utils.py::get_scope_params` (`DEEPKLOX_KERNEL_TEST_SCOPE=ci|full`)
  so CI runs a fast subset and `full` runs the sweep.
- Ops whose grid or kernel choice depends on shapes get an XPUGraph
  capture/replay test (model: `tests/test_flash_mha_graph.py`).
- Stride / offset fixes ship with a test whose offset crosses 2^31 elements.
- Do not add a known failure to `ci/known_issue_ut_skiplist.txt` without a
  linked issue and the reason in the PR.

## Boundary conditions

Every op states where it is valid and what happens outside.

- **Declare** preconditions at the public op entry: a one-line comment and a
  `TORCH_CHECK` (or an explicit dispatch condition) for each one.
- **Handle or reject**: tail blocks and non-divisible sizes; unaligned
  pointers, strides and sequence lengths; extreme shapes (empty batch,
  seqlen 0/1, very long sequences, large block ids whose offsets pass 2^31);
  every supported head dim, GQA ratio, page size and dtype.
- **Never silently wrong.** Inputs outside the preconditions are rejected
  with a clear error, or routed to a general path for the same device.
  Architecture is never a routing criterion (DeepKLOX is Xe3P only; see
  [`AGENTS.md`](AGENTS.md#architecture-support-xe3p-only)).
- **Unit tests cover** the boundary cases and at least one rejected input
  per precondition (`pytest.raises`).

## Data types and precision

Precision is the user's decision. The user-facing contract is op rule
**OP-7** in [`AGENTS.md`](AGENTS.md#op-coding-rules-mandatory): the kernel
follows the input dtypes, unsupported combinations are rejected, inputs are
never quantized or downcast unless the API opts in, FP8 operands need
user-provided scales, the output dtype follows the query, and forced-FP8
benchmark flags are off by default and never used in tests or CI.

Inside the op, optimizations often lower precision without saying so.
Avoid implicit downcasts: a narrowing conversion must be explicit in code
and justified in the PR.

- **What counts:** fp32 accumulators, softmax max/sum, LSE, split-KV
  partials, reductions or GDN/KDA states stored or carried in bf16/fp16/fp8;
  a narrower type introduced by `auto`, template deduction, a register
  fragment or a smaller workspace dtype; a store converting before a final
  reduction; int64 sizes, strides or offsets narrowed to int32 (SO rules).
- **Rule:** keep accumulation and cross-tile / cross-split reductions in
  fp32 unless the interface declares otherwise. Write each intended
  narrowing as an explicit conversion (`static_cast`, a named convert
  helper) at a single point.
- **In the PR:** for each new narrowing, state where it happens, why it is
  safe (value range, error bound, what upstream or the reference does), and
  show a test that would catch the error (long sequences, large magnitudes,
  many splits) at the existing tolerance. A user-visible output dtype or
  default never changes silently.

## Synchronization and concurrency

Synchronization and resource lifetimes are where most hard bugs come from.
Any change that adds, removes or moves synchronization — host↔device,
queue↔queue, work-group↔work-group, sub-group↔sub-group — needs its own
paragraph in the PR answering:

1. Who produces and who consumes each shared buffer or value.
2. What establishes execution order and memory visibility (event, barrier
   and its fence scope, atomic with which memory order and scope, kernel
   boundary).
3. Which participants the synchronization covers (all work-items of the
   work-group? all work-groups of the grid? both queues?).
4. When a buffer can be reused or freed, and what guarantees nobody still
   reads it.
5. Whether correctness depends on scheduling (e.g. all work-groups resident
   at once, launch order), sub-group size, or a hardware feature.

Removing synchronization needs the same proof as adding it. Async
conversions, workspace reuse and lifetime changes alter the contract even
when no sync API appears in the diff. Host-device sync inside an op is
forbidden (OP-1); side queues follow OP-2.

## Performance, binary size and build time

Optimizations often speed up the target case and slow down others. A PR
that affects kernel code, launch configuration or dispatch must show it does
not regress the cases it did not target.

- Run the regression harness for every affected kernel group, PR against
  its base, on the same card (details: `docs/rfc/benchmark_regression.md`):

  ```bash
  benchmarks/regression/build_ref.sh origin/main /tmp/dk_base <groups>
  benchmarks/regression/build_ref.sh <pr-branch> /tmp/dk_pr <groups>
  python -m benchmarks.regression ab --base-lib /tmp/dk_base/site \
      --pr-lib /tmp/dk_pr/site --kernels <groups> --tier smoke
  ```

  Put `bench_results/report.md` in the PR. A `REGRESSION`, `BROKEN` or
  `MISSING` case (default threshold per entry: 3% and 5 us) must be
  explained: affected cases, root cause, and why it is acceptable or how it
  will be fixed.
- **Model- or shape-specific optimizations** report data for representative
  other cases too, not only the target.
- **New specializations** (template instances, tile configs, dispatch
  entries) state the cases they cover, the gain, and the cost: change in
  `deepklox/_C*.so` size and in the build time of the affected group against
  `main`. Explain increases above 2% binary size or 10% group build time.
- **Benchmark changes** (new or edited shapes, entries, thresholds) explain
  why the cases are representative; do not tune the suite to the change.

## Repository rules

The mandatory rules are in [`AGENTS.md`](AGENTS.md) and apply to every PR:
Xe3P-only code paths, op coding rules (OP-1..OP-7, TLA-1), int64 strides and
offsets (SO-1..SO-6), the sycl-tla submodule policy, file headers, comment
style, and `pre-commit run --files <changed files>`. CI and reviewers block
violations.

### License header

Every newly added source file (C/C++, Python, Shell, CMake, `Dockerfile`;
`third-party/` excluded) must begin with the Intel copyright notice and the
BSD-3-Clause SPDX identifier (shebang line may precede it in scripts):

- **C/C++** (`.c`, `.h`, `.cc`, `.cpp`, `.cxx`, `.hpp`, `.hxx`, `.inl`, `.ipp`, `.cu`, `.cuh`):

  ```cpp
  /***************************************************************************************************
   * Copyright (C) 2026 Intel Corporation, All rights reserved.
   * SPDX-License-Identifier: BSD-3-Clause
   **************************************************************************************************/
  ```

- **Python / Shell / CMake** (`.py`, `.pyi`, `.sh`, `.cmake`, `CMakeLists.txt`):

  ```python
  # Copyright (C) 2026 Intel Corporation, All rights reserved.
  # SPDX-License-Identifier: BSD-3-Clause
  ```

Code adapted from another project keeps its original copyright and license
lines, adds the Intel line, and is listed in
[`third-party-programs.txt`](third-party-programs.txt). Markdown, `.in`
configs, workflow `.yml`, `.json` and `third-party/` get no header.

Preserve existing headers on modified files, and do not alter third-party
license headers. Check locally before opening a PR:

```bash
python3 .github/scripts/license_check.py
```

The `License Check` workflow (`.github/workflows/license_check.yml`) enforces
this on every PR.

## Pull request title and description

- Title: specific and in the imperative, with area tags as used in history,
  e.g. `[CRI] [MHA] Support seqused_k in paged decode`,
  `[CRI/Xe3p] GDN conv: size the grid by real tiles`, `[CI] ...`.
  Avoid `fix bug`, `update`, `WIP`, `misc`.
- Description: fill in [the PR template](.github/pull_request_template.md).
  Call out new build flags, environment variables and requirements.
- Labels: kernel labels (`MHA`, `SparseAttn`, `GDN`, `Moe`, ...),
  `sycl-tla`, `CI` and `documentation` are added automatically from the
  changed paths (`.github/labeler.yml`). Set the type (`bug`,
  `enhancement`) yourself; reviewers add `need-author-clarification`.
- Keep generated logs, CSVs, dumps and local scripts out of the PR.

## RFCs

Agree on the problem, interface and design before writing the code when a
change adds or changes a public op or API, adds a kernel family or kernel
group, introduces a blocked layout or prepack API, or changes shared build,
CI or benchmark infrastructure.

- Open a PR that adds `docs/rfc/<topic>.md` with these sections: problem with
  evidence, API, preconditions, design, alternatives, costs, validation
  plan, rollout, open questions. Model: `docs/rfc/benchmark_regression.md`.
- The self-justification rules above apply: the problem, alternatives and
  trade-offs are the author's own; performance expectations state their
  basis.
- The RFC is accepted when a maintainer and an owner of the affected code
  (CODEOWNERS) approve it; merge it with status `accepted`.
- Implementation PRs link the RFC and follow it. A deviation updates the RFC
  first. Set the status to `implemented` with the last rollout PR.

## Review

### Authors

- Before requesting review, self-check size, clutter, boundaries, tests and
  the description.
- Answer comments with code or reasoning, not just "done". Re-run the
  relevant validation after substantial updates and update the numbers in
  the description.

### Reviewers

Review in this order and stop at the first step that fails:

1. **Self-justification** — present and sufficient for the change category.
   If not, return the PR with the list of missing items.
2. **Scope** — size guideline (or a reason for exceeding it), one logical
   change, no clutter.
3. **Mandatory rules** — scanners and checks from `AGENTS.md`.
4. **Correctness** — synchronization, boundaries, numerics (including
   implicit downcasts), test quality.
5. **Performance evidence** — harness report, untargeted cases, size and
   build cost.
6. **Details.**

If you suspect the author has not digested a piece of complex logic, ask
them to explain it. If they cannot explain the key logic, assumptions or
evidence, or the explanation does not match the code, pause the review and
add the `need-author-clarification` label. Review resumes after the author
updates the PR.

AI review (e.g. GitHub Copilot review) helps reviewers find issues; a human
reviewer makes the decision. When Copilot review detects any newly added
source file (outside `third-party/`) missing the Intel copyright notice or
`SPDX-License-Identifier: BSD-3-Clause` header, it must post an explicit
review comment flagging the file so the author adds the header before merge.

### Merge readiness

- Specific title; description complete for its change category, with AI use
  disclosed.
- Focused scope; within the size guideline, or the description explains why
  it cannot reasonably be split.
- Newly added source files (outside `third-party/`) include the Intel
  copyright and `SPDX-License-Identifier: BSD-3-Clause` header.
- CI green (including Leak Scan and License Check); known failures listed in
  `ci/known_issue_ut_skiplist.txt` with an issue.
- Tests cover boundaries and rejected inputs against an independent
  reference, with tolerances derived as in "Tolerances for new tests".
- Performance report for performance-relevant changes; regressions
  explained.
- All review threads resolved; no artifacts or unrelated edits.
