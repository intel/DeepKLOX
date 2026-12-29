# AGENTS.md — DeepKLOX

## Project in one paragraph

DeepKLOX is a kernel library for Intel GPUs exposing
FlashAttention-style Python APIs: MHA/GQA/MQA, dense and sparse MLA, MQA
logits, GDN/KDA, SageAttention, MoE GEMM, mHC and more. Kernels are SYCL C++
built on SYCL\*TLA (`third-party/sycl-tla`). The default CMake build
registers operators under `torch.ops.deepklox` when `deepklox/_C.py` loads
`libdeepklox_ops.so`. The build currently targets CRI (Xe3P)
only (see "Architecture support" under Shared review rules); future
architectures will be added.

Source of truth when docs disagree: `setup.py` (kernel groups, source lists,
env vars) > `CMakeLists.txt` > `requirements.txt` > `README.md` / `docs/`.

## Environment

- Use `uv`; do not use bare system `pip`. Install deps with
  `uv pip install -r requirements.txt`.
- `source /opt/intel/oneapi/setvars.sh` before any native build or GPU run.
- Build: `uv pip install --no-build-isolation -e . -v` (currently targets
  Intel GPU D-Series only).
- Iterate on one kernel group with `DEEPKLOX_ENABLED_KERNELS=<group>` (see
  `docs/advanced_build_options.md`). Full builds are slow; avoid them unless
  the change touches shared code.
- GPU tests need Intel GPU + Level Zero. If no device is available, say so —
  do not report it as a code failure.

## Code layout (per kernel group)

| Piece | Location |
|---|---|
| SYCL kernels / host launchers | `csrc/<group>/` (Xe3P-specific code in `xe_3/`) |
| Op declaration + `m.def` registration | `csrc/torch_bindings.cpp` for the dispatcher and `csrc/flash_api.cpp` for legacy pybind bindings, guarded by `DEEPKLOX_ENABLED_KERNELS_<GROUP>`; Xe3P-only ops check the device at run time (`is_xe3p_arch()`), not with a build macro |
| Kernel group name + source list | `setup.py` (`XPU_KERNEL_GROUPS`, `interface_sources`, `classify_cmake_family`) |
| Python API | `deepklox/<name>_interface.py`, exported in `deepklox/__init__.py` |
| Tests | `tests/test_<name>.py` or `tests/<group>/`, using `tests/utils.py::get_scope_params` (`DEEPKLOX_KERNEL_TEST_SCOPE=ci\|full`) |
| Benchmarks | `benchmarks/benchmark_<name>.py`, timing via `benchmarks/utils.py` |
| Kernel docs | `docs/<name>.md` (optional), README "Core Features" |

## General development rules

- Keep changes focused. Do not refactor unrelated kernels.
- Inline `asm`: before adding it, check whether it can be a new API in the
  sycl-tla headers. If it can, open that PR in the sycl-tla repo and call the
  API from here.
- In new code, reuse instead of copy: code several kernels need goes into a
  common kernel function of the group, or into the sycl-tla tools APIs when it
  is not DeepKLOX specific.
- Never edit `third-party/`; bump submodules only when explicitly asked (see
  "Submodule" under Shared review rules).
- Every newly added source file (C/C++, Python, Shell, CMake; excluding
  `third-party/`) must include the Intel header:
  `Copyright (C) <year> Intel Corporation, All rights reserved.` +
  `SPDX-License-Identifier: BSD-3-Clause` (checked by
  `python3 .github/scripts/license_check.py`). Preserve existing headers.
- Format with pre-commit (clang-format for C/C++, ruff for Python):
  `pre-commit run --files <changed files>`.
- Before claiming a kernel change works, build the affected group and run its
  test file. Known-flaky cases live in `ci/known_issue_ut_skiplist.txt`.
- Comments: few and short. Say how to use the code (what it does, what it
  expects, a constraint that is not obvious) in a line or two. Do not put
  Jira or other ticket ids, measured data (timings, TFLOPS, speedups) or
  background (history, motivation, what it replaced, PR numbers, comparisons
  with other implementations) in comments; that belongs in the commit message
  or the PR description.
- No internal URLs, hostnames, user paths, or credentials in source.
- Commit subjects follow `<area>: summary`, with
  `(#PR)` added by merge. Do not commit, push, or create branches unless the
  user asks. Do not revert changes you did not make.
- When changing ownership-sensitive paths, check `CODEOWNERS`.

## Contributing with AI

PR policy is in [`CONTRIBUTING.md`](CONTRIBUTING.md): AI explores, the author
decides and must understand what the change solves, how, its limitations,
and its effect on untargeted cases. For agents this means:

- Write only necessary code: no drive-by refactors, restating comments,
  re-implemented helpers, defensive checks on internal paths, or
  single-use abstractions.
- Declare each op precondition at the entry (comment + `TORCH_CHECK` or
  dispatch condition); reject inputs outside it, never return wrong results
  silently. Test boundaries and rejected inputs against an independent
  reference.
- When a change adds, removes or moves synchronization, workspace reuse or
  async work, tell the user who produces/consumes, what orders it, and when
  buffers are reused.
- When drafting a PR description, state only facts verified in the session
  (commands run, real output). Leave intent, trade-offs, risks and review
  focus to the author as questions; never invent results.

## Op coding rules (mandatory)

Apply when writing, optimizing or reviewing any op under `csrc/` or
`deepklox/`. An op (host launcher + kernel) is a pure function of its
inputs: stateless and XPUGraph compatible.

- **OP-1** No host-device sync (`.item()`, `.cpu()`, `.tolist()`,
  `.numpy()`, `wait()`, `synchronize()`, `sycl::free`, D2H copies).
- **OP-2** XPUGraph compatible: grid/kernel choice only from host-known info;
  launch on the current XPU stream queue; side queues only from
  `c10::xpu::getStreamFromPool()`, joined back via events.
- **OP-3** SYCL-TLA API layer: CuTe encouraged, Collective allowed, Kernel
  API discouraged (justify in PR), Device API (`cutlass::*::device::`,
  `GemmUniversalAdapter`) disallowed.
- **OP-4** Plain tensor layouts unless the interface declares otherwise;
  weights packed only via a dedicated prepack API.
- **OP-5** All outputs and workspaces via torch allocation; no
  `sycl::malloc_*` / `sycl::free` / `DeviceAllocation`.
- **OP-6** No device tensors or device pointers kept across calls
  (`static`, `thread_local`, globals, members); constant tensors are
  explicit op arguments.
- **OP-7** Respect the user's input data types (no silent precision
  reduction): kernel choice from input dtypes,
  unsupported combinations rejected; no downcast or quantization of inputs
  unless the API opts in; FP8 operands need user scales (never default 1.0);
  output dtype follows the query; FP32 accumulation; a forced-FP8 env flag
  is benchmark-only, off by default, read once, never in tests/CI.
- **TLA-1** Only sycl-tla public `include/` headers; never include kernel
  code from sycl-tla `applications/` or `examples/`.

Never trade a rule for speed; ask the user if a violation seems necessary.

## Shared review rules

- Check the self-justification first and return the PR without a detailed
  review if it is insufficient.
- Report only evidence-backed findings with `path:line`; no style nitpicks
  beyond what pre-commit enforces.
- Check numerics: dtype paths, accumulation precision, test tolerances, and
  that the reference implementation is independent of the kernel. Flag any
  implicit downcast an optimization introduces (fp32 accumulator, softmax
  stats, LSE, split-KV partials or state held in a narrower type; int64 to
  int32): it must be an explicit, justified conversion (CONTRIBUTING.md
  "Data types and precision").
- Check boundaries: tails, non-aligned seq lens, empty batches, paged/varlen
  layouts, head-dim and GQA-ratio dispatch.
- Check that strides and global offsets cannot overflow int32: strides are
  `int64_t` from `t.stride()` through params to the kernel, and
  `index * stride` is widened before the multiply.
- New ops need a test in `tests/` and, for perf-relevant kernels, a benchmark.
- Check the op coding rules above on every changed line and report
  findings as `[RULE-ID] path:line`.
- Check newly added source files (outside `third-party/`) for the Intel
  copyright and `SPDX-License-Identifier: BSD-3-Clause` header
  (`python3 .github/scripts/license_check.py`). Always leave an explicit
  review comment on every newly added file missing either line.
- Ask to remove comments that carry ticket ids, measured data or background,
  and comments that only restate the code.
- Hints, not blockers: when the diff adds inline `asm`, ask the author whether
  it could be a sycl-tla API; when it copies code another kernel already has,
  suggest sharing it. Leave these as comments; do not block the PR on them.

### Architecture support: Xe3P only

DeepKLOX supports Intel GPU D-Series (Xe3P) only.
Xe2 (BMG/PVC) is removed; the tag
`xe2-final` keeps the last tree that had it. There is one code path, written
for Xe3P. **A PR whose diff tells architectures apart in code is blocked from
merging.**

**How to check the device.** An architecture check may reject a device; it
must never choose between paths.

| Where | Use | Notes |
|---|---|---|
| C++ op / host launcher | `TORCH_CHECK(is_xe3p_arch(q.device().index()), "<op>: requires an Xe3P (CRI) device");` | The first check of every public op that launches an Xe3P kernel, before any allocation or launch. Use the operand's device, not the current one. `is_xe3p_arch()` is in `csrc/utils.h`. |
| Python wrapper | `_C.is_xe3p(device.index)`, then `raise RuntimeError("<op> is supported on CRI (Xe3P) only")` | Only where the C++ op does not already reject. |
| Tests | `deepklox._C.is_xe3p()`; `pytest.skip("...")` with a clear reason when false or when there is no XPU | Never match device names or PCI ids. A missing Xe3P device is reported as missing, not as a failure. |
| Device code | Write it for Xe3P directly (DPAS atoms, block-2D messages, inline `asm`) with no architecture `#if` | `#if defined(__SYCL_DEVICE_ONLY__)` for the host/device compile passes is fine. |

**Block the PR if the diff adds any of these:**

1. A compile-time architecture switch: `XPU_ENABLED_XE2`, `XPU_ENABLED_XE3P`,
   `INTEL_TARGET_XE35`, `SYCL_INTEL_TARGET` compared to a value,
   `__SYCL_TARGET_INTEL_GPU_*`, a `GPU_ARCHS` value other than `native` or
   `cri`, or a new use of `XPU_BUILD_WITH_XE3P`.
2. A run-time branch that picks between working paths by device:
   `if (is_xe3p_arch()) { A } else { B }` where B runs; `is_xe3p_arch()` or
   `syclex::architecture` passed down as a flag or used in a dispatch
   condition; a "generic kernel for other devices"; an env var that skips or
   overrides the architecture check.
3. Xe2/BMG/PVC code: an `xe_2` (or any non-Xe3P architecture) directory,
   `xe2` / `bmg` / `pvc` identifiers, tuning tables for non-Xe3P cards.
   Comments that credit an upstream source are fine.
4. Device detection by name or id (`get_device_name`, `"cri" in name`, PCI
   ids), including in tests and benchmarks.

Also request changes when a new op has no device check, or checks after it
allocates or launches.

**Not violations:** the reject-only check above (also written as
`if (is_xe3p_arch()) { A } else { TORCH_CHECK(false, ...); }`, but prefer the
`TORCH_CHECK` form); shape, dtype and head-dim dispatch; `__SYCL_DEVICE_ONLY__`
guards.

**Quick check for reviewers.** Each hit must be one of: a reject-only
`is_xe3p_arch` check, a comment, or `get_device_name` used only to print the
device. Anything else is a violation:

```bash
git diff origin/main... | grep -E '^\+' | grep -n -E \
  'XPU_ENABLED_|INTEL_TARGET_XE|SYCL_INTEL_TARGET *[!=]=|__SYCL_TARGET_INTEL_GPU|is_xe3p|architecture::intel_gpu|get_device_name|\bxe_?2\b|\bbmg\b|\bpvc\b'
```

**Legacy, do not extend:** `defined(SYCL_INTEL_TARGET)` device-pass guards
around inline `asm` (new code needs only `__SYCL_DEVICE_ONLY__`);
`setup.py` still accepts `XPU_BUILD_WITH_XE3P=1`
so scripts that build old refs keep working.

When another (future) architecture is added, the maintainers will extend this
section. Until then, do not add abstraction or hooks for it.

### Submodule: `third-party/sycl-tla`

The repo has one submodule, sycl-tla. The superproject records one commit of
it. For XPU builds in a regular clone (`.git` is a directory), `setup.py`
runs `git submodule update --init` to restore that commit before applying
any configured ref overrides.

**It stays a submodule.** `third-party/sycl-tla` must remain a
gitlink (mode `160000`). Never replace it with a symlink, a copy or a vendored
directory: a link target is a path on one machine, and a copy bypasses the
pinned commit. Do not edit files inside it, and do not change `.gitmodules`
(path, URL), unless the task says so. A fix needed in sycl-tla goes to the
sycl-tla repo first; then the pointer is bumped.

**To build against another sycl-tla commit locally, do not link or copy it.**
In a regular clone, set `DEEPKLOX_SYCL_TLA_REF=<branch|tag|sha>` for the build
(`uv pip install --no-build-isolation -e . -v`); `setup.py` checks that ref out
inside the submodule after the sync. In a linked Git worktree (`.git` is a
file), `setup.py` skips both the sync and the override: initialize the
submodule with `git submodule update --init third-party/sycl-tla`,
then run `git -C third-party/sycl-tla checkout <branch|tag|sha>`
before building. If the selected commit differs from the pin, `git status`
shows the submodule as modified: do not `git add` it unless the task is a
bump. Restore the pin with
`git submodule update --init third-party/sycl-tla`.

**Bumping the pointer** needs an explicit request. Then:

1. Use a commit that is on the sycl-tla remote, never a local-only one; CI
   fetches it. `git -C third-party/sycl-tla branch -r --contains <sha>`
   must list a branch.
2. Build **all** kernel groups with the `ci/ci_env.sh` settings. A change to a
   sycl-tla header touches every translation unit that includes it, and a
   subset build skips the groups that do.
3. Run the **whole** test suite on an Intel GPU D-Series device, on the PR and on current
   main, and compare per test (CI scope at least; full scope for the groups
   that use the changed parts). A test that fails only on the PR blocks it.
   Known failures are the ones in `ci/known_issue_ut_skiplist.txt` or failing
   identically on main.
4. Run the performance harness against main on the same Intel GPU D-Series card, for all
   kernels (smoke tier), with both builds made from committed refs:

   ```bash
   benchmarks/regression/build_ref.sh origin/main /tmp/dk_base
   benchmarks/regression/build_ref.sh <pr-branch> /tmp/dk_pr
   python -m benchmarks.regression ab --base-lib /tmp/dk_base/site --pr-lib /tmp/dk_pr/site
   ```

   It exits 0 when no case is a `REGRESSION`, `BROKEN` or `MISSING`, and
   writes `bench_results/report.md`. If it passes, performance does not block
   the PR; if not, it does. Put the report in the PR description. Details:
   `docs/rfc/benchmark_regression.md`.
5. Title it `upgrade sycl-tla from <old> to <new>: <effect>` and list
   the sycl-tla commits it brings in. Keep the bump in its own commit unless
   code in the same PR needs it, and say so. `/third-party/` is covered by
   CODEOWNERS.

**Block the PR if** this prints anything but nothing or one `M` line
(`:160000 160000 <old> <new> M third-party/sycl-tla`):

```bash
git diff --raw origin/main... -- third-party .gitmodules
git ls-files -s third-party | awk '$1 != "160000"'   # must print nothing
```

A `T`, `A` or `D` line, an extra path or a `.gitmodules` change means the
submodule was replaced or edited. Also block a bump whose description lacks the
old and new SHAs, the full-suite results and the performance-harness result, or
whose harness run is not clean.

## By goal

| Goal | Read first |
|---|---|
| Prepare a PR (self-check, PR description) or review a PR / branch diff | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| Write or review an op against the op coding rules / SYCL-TLA usage rules | "Op coding rules" above |
| Bump sycl-tla | "Submodule" under Shared review rules above |
