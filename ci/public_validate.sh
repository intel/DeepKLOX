#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
PR_BASE_REF="${PR_BASE_REF:-main}"

run_ut() {
    local suite selected_files excluded_files
    local result=0

    for suite in dk_ut sycltla_ut; do
        selected_files=""
        excluded_files=""
        if [[ "${suite}" == dk_ut ]]; then
            excluded_files="${WORKSPACE}/ci/sycl_tla_kernel_ut_list.txt"
        else
            selected_files="${WORKSPACE}/ci/sycl_tla_kernel_ut_list.txt"
        fi
        if ! bash "${WORKSPACE}/ci/run_pytest_by_file.sh" \
            "${WORKSPACE}/tests" "${WORKSPACE}" "${WORKSPACE}" \
            "${WORKSPACE}/logs/deepklox_ci/${suite}" \
            "${WORKSPACE}/ci/known_issue_ut_skiplist.txt" \
            "${VIRTUAL_ENV}/bin/python" 600 3600 "" "${PR_BASE_REF}" \
            "${selected_files}" "${excluded_files}"; then
            result=1
        fi
    done
    return "${result}"
}

run_microbench() (
    set -euo pipefail
    local bench_root result_root kernels compare_result validation_result cleanup_result base_lib base_source
    local -a compare_status validation_status bench_args
    [[ "${BASE_SHA:-}" =~ ^[0-9a-fA-F]{40}$ ]] || { echo 'Missing valid benchmark base commit' >&2; exit 1; }
    git -C "${WORKSPACE}" cat-file -e "${BASE_SHA}^{commit}"
    kernels=$(sed -e 's/#.*//' -e 's/[[:space:]]//g' -e '/^$/d' "${WORKSPACE}/ci/micobench_kernels_list.txt" | paste -sd, -)
    [[ -n "${kernels}" ]] || { echo 'Benchmark kernel list is empty' >&2; exit 1; }
    result_root="${WORKSPACE}/logs/deepklox_ci/microbench"
    mkdir -p "${WORKSPACE}/.ci-validation" "${result_root}/results"
    bench_root=$(mktemp -d "${WORKSPACE}/.ci-validation/microbench.XXXXXXXX")
    trap '
        cleanup_result=$?
        if [[ -f "${bench_root}/base_build/build.log" ]]; then
            cp "${bench_root}/base_build/build.log" "${result_root}/base_build.log" || cleanup_result=1
        fi
        if [[ -d "${bench_root}/base_build/src" ]]; then
            if ! git -C "${WORKSPACE}" worktree remove --force "${bench_root}/base_build/src"; then
                echo "Unable to remove benchmark base worktree" >&2
                cleanup_result=1
            fi
        fi
        exit "${cleanup_result}"
    ' EXIT
    mkdir -p "${bench_root}/pr_site"

    base_source=local-build
    base_lib="${bench_root}/base_build/site"
    if [[ -n "${BASE_WHEEL_PATH:-}" && -f "${BASE_WHEEL_PATH}" ]]; then
        mkdir -p "${bench_root}/base_site"
        if uv pip install --no-deps --target "${bench_root}/base_site" "${BASE_WHEEL_PATH}" && \
            PYTHONPATH="${bench_root}/base_site" "${VIRTUAL_ENV}/bin/python" -P -c 'import torch; from deepklox import _C'; then
            base_source=merge-artifact
            base_lib="${bench_root}/base_site"
            echo "Using merge wheel for benchmark base: ${BASE_WHEEL_PATH}"
        else
            echo 'Unable to use merge wheel; building benchmark base' >&2
        fi
    fi
    printf 'BASE_REF=%s\nBASE_COMMIT=%s\nBASE_SOURCE=%s\nPR_COMMIT=%s\n' \
        "${BENCHMARK_BASE_REF:-main}" "${BASE_SHA}" "${base_source}" \
        "$(git -C "${WORKSPACE}" rev-parse HEAD)" > "${result_root}/metadata.env"
    if [[ "${base_source}" == local-build ]]; then
        echo "Building benchmark base at ${BASE_SHA}"
        (
            source "${WORKSPACE}/ci/ci_env.sh"
            PYTHON="${VIRTUAL_ENV}/bin/python" MAX_JOBS="${MICROBENCH_MAX_JOBS:-32}" \
                bash "${WORKSPACE}/benchmarks/regression/build_ref.sh" "${BASE_SHA}" "${bench_root}/base_build"
        )
    fi
    uv pip install --no-deps --target "${bench_root}/pr_site" "${PR_WHEEL_PATH}"

    bench_args=(
        --base-lib "${base_lib}" --pr-lib "${bench_root}/pr_site" \
        --kernels "${kernels}" --tier smoke --rounds 2 --out-dir "${result_root}/results" \
        --entry-threshold bsa.sweep=0.045 --entry-threshold sageattn.v3=0.045 \
        --entry-threshold sageattn.v2=0.045
    )
    [[ ",${kernels}," != *",all,"* && ",${kernels}," != *",bsa,"* ]] || bench_args+=(--group-rounds bsa=4)
    [[ ",${kernels}," != *",all,"* && ",${kernels}," != *",sageattn,"* ]] || bench_args+=(--group-rounds sageattn=4)
    [[ ",${kernels}," != *",all,"* && ",${kernels}," != *",sparse_mla_prefill,"* ]] || bench_args+=(--group-rounds sparse_mla_prefill=4)

    set +e
    "${VIRTUAL_ENV}/bin/python" -m benchmarks.regression ab "${bench_args[@]}" \
        2>&1 | tee "${result_root}/microbench.log"
    compare_status=("${PIPESTATUS[@]}")
    compare_result=${compare_status[0]}
    "${VIRTUAL_ENV}/bin/python" - "${result_root}/results/base.json" "${result_root}/results/pr.json" <<'PY' 2>&1 | tee "${result_root}/validation.log"
import json
import sys

allowed = {"OK", "SKIP", "UNSUPPORTED", "OOM"}
try:
    results = []
    for path in sys.argv[1:]:
        with open(path, encoding="utf-8") as result_file:
            results.append(json.load(result_file)["results"])
except (OSError, ValueError, KeyError) as error:
    sys.exit(f"Invalid benchmark results: {error}")
measured = []
entries = {}
for records in results:
    if not records:
        sys.exit("Benchmark returned no results")
    current = set()
    for record in records:
        status = record.get("status")
        entry = record.get("entry")
        entries.setdefault(entry, []).append(status)
        if status not in allowed:
            sys.exit(f"Benchmark failed: {entry} {record.get('case')} {status}")
        if status == "OK" and record.get("latency_us") is not None:
            current.add((entry, record.get("case"), record.get("metric")))
    measured.append(current)
shared = measured[0] & measured[1]
if not shared:
    sys.exit("No benchmark case was measured successfully on both builds")
exercised = {entry for entry, _, _ in shared}
for entry, statuses in entries.items():
    if entry not in exercised and any(status != "SKIP" for status in statuses):
        sys.exit(f"No case for {entry} was measured successfully on both builds")
print(f"Validated {len(shared)} shared benchmark cases")
PY
    validation_status=("${PIPESTATUS[@]}")
    validation_result=${validation_status[0]}
    set -e
    [[ "${compare_result}" -eq 0 && "${compare_status[1]}" -eq 0 && \
       "${validation_result}" -eq 0 && "${validation_status[1]}" -eq 0 ]]
)

run_enabled_validation() {
    local result=0 validation_result
    if [[ "${RUN_UT:-false}" == true ]]; then
        set +e
        ( export DEEPKLOX_KERNEL_TEST_SCOPE=ci; run_ut )
        validation_result=$?
        set -e
        [[ "${validation_result}" -eq 0 ]] || result=1
    fi
    if [[ "${RUN_MICROBENCH:-false}" == true ]]; then
        set +e
        run_microbench
        validation_result=$?
        set -e
        [[ "${validation_result}" -eq 0 ]] || result=1
    fi
    return "${result}"
}

main() {
    local python_bin
    if [[ "${RUN_UT:-false}" != true && "${RUN_MICROBENCH:-false}" != true ]]; then
        echo 'UT and microbenchmark are disabled'
        return 0
    fi
    : "${PR_WHEEL_PATH:?PR_WHEEL_PATH is required}"
    [[ -f "${PR_WHEEL_PATH}" ]] || { echo 'PR wheel is missing' >&2; return 1; }
    cd "${WORKSPACE}"
    export HOME=/tmp/deepklox-validation-home
    export UV_CACHE_DIR=/tmp/deepklox-validation-uv-cache
    export UV_LINK_MODE=copy UV_INDEX_STRATEGY=unsafe-best-match
    mkdir -p "${HOME}"
    git config --global --add safe.directory "${WORKSPACE}"
    set +u
    source /opt/intel/oneapi/setvars.sh
    set -u
    python_bin=$(command -v python3.14)
    export VIRTUAL_ENV=/tmp/deepklox-validation-venv
    uv venv --seed --python "${python_bin}" "${VIRTUAL_ENV}"
    export PATH="${VIRTUAL_ENV}/bin:${PATH}"
    uv pip install -r requirements.txt
    uv pip install --no-deps "${PR_WHEEL_PATH}"
    "${VIRTUAL_ENV}/bin/python" -P -c 'import torch; from deepklox import _C; assert torch.xpu.is_available() and _C.is_xe3p(), "A CRI XPU is required"'
    run_enabled_validation
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi