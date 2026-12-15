#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail

TESTS_ROOT="${1:?tests root is required}"
WORK_ROOT="${2:?test work root is required}"
REPO_ROOT="${3:?git repository root is required}"
LOG_ROOT="${4:?log root is required}"
SKIPLIST_FILE="${5:?known-issue skiplist is required}"
PYTHON_BIN="${6:-python3}"
COLLECTION_TIMEOUT_SECONDS="${7:-600}"
TEST_TIMEOUT_SECONDS="${8:-3600}"
SELECTED_FILE_LIST="${11:-}"
EXCLUDED_FILE_LIST="${12:-}"
BASE_REF="${10:-main}"

cd "${WORK_ROOT}"
mkdir -p "${LOG_ROOT}/ut_by_file" "${LOG_ROOT}/collect_by_file"
: > "${LOG_ROOT}/ut.log"
: > "${LOG_ROOT}/fail.log"
: > "${LOG_ROOT}/ci_ut_collect_raw.txt"
: > "${LOG_ROOT}/ci_ut_list.txt"
: > "${LOG_ROOT}/ci_ut_selected_list.txt"
: > "${LOG_ROOT}/known_issue_ut_cases.txt"
: > "${LOG_ROOT}/ut_case_status.tsv"
: > "${LOG_ROOT}/ut_file_status.tsv"
[[ -f "${SKIPLIST_FILE}" ]] || { echo "[ERROR] known-issue skiplist missing: ${SKIPLIST_FILE}" >&2; exit 2; }

known_issue_nodes=()
clean_skiplist="${LOG_ROOT}/known_issue_ut_skiplist.clean.txt"
sed -e 's/\r$//' -e 's/[[:space:]]*#.*$//' -e '/^[[:space:]]*$/d' "${SKIPLIST_FILE}" > "${clean_skiplist}"
mapfile -t known_issue_nodes < "${clean_skiplist}"

read_file_list() {
    local file_list="$1"
    local output_file="$2"
    if [[ -n "${file_list}" ]]; then
        [[ -f "${file_list}" ]] || { echo "[ERROR] file list missing: ${file_list}" >&2; exit 2; }
        sed -e 's/\r$//' -e 's/[[:space:]]*#.*$//' \
            -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' \
            -e '/^[[:space:]]*$/d' "${file_list}" > "${output_file}"
    else
        : > "${output_file}"
    fi
}

read_file_list "${SELECTED_FILE_LIST}" "${LOG_ROOT}/selected_ut_files.clean.txt"
read_file_list "${EXCLUDED_FILE_LIST}" "${LOG_ROOT}/excluded_ut_files.clean.txt"
selected_files=()
excluded_files=()
mapfile -t selected_files < "${LOG_ROOT}/selected_ut_files.clean.txt"
mapfile -t excluded_files < "${LOG_ROOT}/excluded_ut_files.clean.txt"

is_selected_file() {
    local file_path="$1"
    local selected
    (( ${#selected_files[@]} == 0 )) && return 0
    for selected in "${selected_files[@]}"; do
        [[ "${file_path}" == "${selected}" ]] && return 0
    done
    return 1
}

is_excluded_file() {
    local file_path="$1"
    local excluded
    for excluded in "${excluded_files[@]}"; do
        [[ "${file_path}" == "${excluded}" ]] && return 0
    done
    return 1
}

MATCHED_KNOWN_ISSUE_ENTRY=""
is_known_issue() {
    local nodeid="$1"
    local file_path="${nodeid%%::*}"
    local known
    for known in "${known_issue_nodes[@]}"; do
        if [[ "${nodeid}" == "${known}" || "${nodeid}" == "${known}["* || "${file_path}" == "${known}" ]]; then
            MATCHED_KNOWN_ISSUE_ENTRY="${known}"
            return 0
        fi
    done
    return 1
}

record_case() {
    local nodeid="$1" status="$2" duration="$3" rc="$4" file_path="$5"
    printf '%s\t%s\t%s\t%s\t%s\n' "${nodeid}" "${status}" "${duration}" "${rc}" "${file_path}" >> "${LOG_ROOT}/ut_case_status.tsv"
    case "${status}" in
        PASS) ut_pass=$((ut_pass + 1)) ;;
        FAIL) ut_fail=$((ut_fail + 1)) ;;
        SKIP) ut_skip=$((ut_skip + 1)) ;;
        XFAILED) ut_xfailed=$((ut_xfailed + 1)) ;;
        XPASSED) ut_xpassed=$((ut_xpassed + 1)) ;;
        ERROR) ut_error=$((ut_error + 1)) ;;
        TIMEOUT) ut_timeout=$((ut_timeout + 1)) ;;
        NOT_RUN) ut_not_run=$((ut_not_run + 1)) ;;
        KNOWN_ISSUE_SKIP) ut_known_issue_skip=$((ut_known_issue_skip + 1)) ;;
        SUITE_SKIP) ut_suite_skip=$((ut_suite_skip + 1)) ;;
    esac
}

write_summary() {
    local temp_file="${LOG_ROOT}/pytest_file_summary.env.tmp"
    cat > "${temp_file}" <<EOF
UT_TOTAL=$((ut_pass + ut_fail + ut_skip + ut_xfailed + ut_xpassed + ut_error + ut_timeout + ut_not_run + ut_known_issue_skip + ut_suite_skip))
UT_PASS=${ut_pass}
UT_FAIL=${ut_fail}
UT_SKIP=${ut_skip}
UT_TIMEOUT=${ut_timeout}
UT_NOT_RUN=${ut_not_run}
UT_ERROR=${ut_error}
UT_XFAILED=${ut_xfailed}
UT_XPASSED=${ut_xpassed}
UT_KNOWN_ISSUE_SKIP=${ut_known_issue_skip}
UT_SUITE_SKIP=${ut_suite_skip}
FILE_TOTAL=${file_total}
FILE_PASS=${file_pass}
FILE_FAIL=${file_fail}
FILE_TIMEOUT=${file_timeout}
FILE_SKIP=${file_skip}
FILE_COLLECT_TIMEOUT=${file_collect_timeout}
FILE_COLLECT_FAIL=${file_collect_fail}
FILE_SELECTED_MISSING=${missing_selected_files}
EOF
    mv -f "${temp_file}" "${LOG_ROOT}/pytest_file_summary.env"
}

junit_case_results() {
    "${PYTHON_BIN}" - "$1" "$2" <<'PY'
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from _pytest.junitxml import bin_xml_escape, mangle_test_address

xml_path, nodeids_path = sys.argv[1:]
try:
    expected = {}
    for nodeid in Path(nodeids_path).read_text().splitlines():
        # Use pytest's own encoding, including parameter IDs and XML escapes.
        names = mangle_test_address(nodeid)
        key = (".".join(names[:-1]), bin_xml_escape(names[-1]))
        if key in expected:
            raise ValueError(f"ambiguous JUnit identity: {nodeid}")
        expected[key] = nodeid

    results = {}
    priority = {"PASS": 0, "XFAILED": 1, "SKIP": 2, "FAIL": 3, "ERROR": 4}
    for case in ET.parse(xml_path).iter("testcase"):
        key = (case.get("classname"), case.get("name"))
        if key not in expected:
            raise ValueError(f"unexpected JUnit testcase: {key}")
        skipped = case.find("skipped")
        if case.find("error") is not None:
            status = "ERROR"
        elif case.find("failure") is not None:
            status = "FAIL"
        elif skipped is not None:
            status = (
                "XFAILED" if skipped.get("type") == "pytest.xfail" else "SKIP"
            )
        else:
            # Pytest also encodes non-strict XPASS as a passing testcase.
            status = "PASS"
        nodeid = expected[key]
        # A call failure and a teardown error can produce two testcase entries.
        previous = results.get(nodeid, "PASS")
        results[nodeid] = max((previous, status), key=priority.__getitem__)
except (OSError, ET.ParseError, ValueError) as exc:
    print(f"[ERROR][JUNIT] {xml_path}: {exc}", file=sys.stderr)
    sys.exit(1)

for nodeid, status in results.items():
    print(f"{nodeid}\t{status}")
PY
}

ut_pass=0
ut_fail=0
ut_skip=0
ut_timeout=0
ut_not_run=0
ut_error=0
ut_xfailed=0
ut_xpassed=0
ut_known_issue_skip=0
ut_suite_skip=0
file_total=0
file_pass=0
file_fail=0
file_timeout=0
file_skip=0
file_collect_timeout=0
file_collect_fail=0
files_with_missing_results=0
missing_selected_files=0
known_issue_matched=()

base_ref="refs/remotes/origin/${BASE_REF}"
if ! git -C "${REPO_ROOT}" rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null; then
    echo "[INFO] fetching base branch for test-file classification: origin/${BASE_REF}"
    set +e
    timeout 30s git -C "${REPO_ROOT}" fetch --no-tags origin "+refs/heads/${BASE_REF}:${base_ref}" >> "${LOG_ROOT}/ut.log" 2>&1
    fetch_rc=$?
    set -e
    if [[ "${fetch_rc}" -ne 0 ]]; then
        echo "[WARN] could not fetch origin/${BASE_REF}; new-file classification will be UNKNOWN (git fetch rc=${fetch_rc})" | tee -a "${LOG_ROOT}/ut.log"
    fi
fi
base_available=0
if git -C "${REPO_ROOT}" rev-parse --verify --quiet "${base_ref}^{commit}" >/dev/null; then
    base_available=1
fi

mapfile -d '' discovered_files < <(
    find "${TESTS_ROOT}" \
        -type d \( -name '.*' -o -name '__pycache__' \) -prune -o \
        -type f \( -name 'test_*.py' -o -name '*_test.py' \) -print0 | sort -z
)
test_files=()
for absolute_path in "${discovered_files[@]}"; do
    relative_path="${absolute_path#"${WORK_ROOT}/"}"
    if is_selected_file "${relative_path}"; then
        test_files+=("${relative_path}")
    fi
done
for selected in "${selected_files[@]}"; do
    found=0
    for absolute_path in "${discovered_files[@]}"; do
        relative_path="${absolute_path#"${WORK_ROOT}/"}"
        if [[ "${relative_path}" == "${selected}" ]]; then
            found=1
            break
        fi
    done
    if (( found == 0 )); then
        echo "[ERROR] selected test file is not present in this checkout: ${selected}" | tee -a "${LOG_ROOT}/ut.log"
        missing_selected_files=$((missing_selected_files + 1))
    fi
done
file_total=${#test_files[@]}
if (( file_total == 0 )); then
    echo "[ERROR] no pytest files selected under ${TESTS_ROOT}" | tee -a "${LOG_ROOT}/ut.log"
    write_summary
    exit 2
fi

main_file_count=0
pr_file_count=0
unknown_file_count=0
echo "[PYTEST_PLAN] files=${file_total} base=origin/${BASE_REF} collection_timeout=${COLLECTION_TIMEOUT_SECONDS}s test_timeout=${TEST_TIMEOUT_SECONDS}s"
for test_file in "${test_files[@]}"; do
    if (( base_available )) && git -C "${REPO_ROOT}" cat-file -e "${base_ref}:${test_file}" 2>/dev/null; then
        file_origin=MAIN
        main_file_count=$((main_file_count + 1))
    elif (( base_available )); then
        file_origin=PR_ADDED
        pr_file_count=$((pr_file_count + 1))
    else
        file_origin=UNKNOWN
        unknown_file_count=$((unknown_file_count + 1))
    fi
    printf '[PYTEST_FILE] origin=%s path=%s\n' "${file_origin}" "${test_file}" | tee -a "${LOG_ROOT}/ut.log"
done
echo "[PYTEST_PLAN_SUMMARY] main_existing=${main_file_count} pr_added=${pr_file_count} unknown=${unknown_file_count}" | tee -a "${LOG_ROOT}/ut.log"

runnable_files=()
collected_nodes=0
file_index=0
for test_file in "${test_files[@]}"; do
    file_index=$((file_index + 1))
    echo "[INFO][COLLECT_START] index=${file_index}/${file_total} file=${test_file}"
    collect_log="${LOG_ROOT}/collect_by_file/${test_file}.log"
    mkdir -p "$(dirname "${collect_log}")"
    : > "${collect_log}"

    set +e
    timeout --signal=TERM --kill-after=8s "${COLLECTION_TIMEOUT_SECONDS}s" \
        "${PYTHON_BIN}" -P -m pytest --import-mode=append --collect-only -q -s --color=no \
        "${test_file}" > "${collect_log}" 2>&1
    collect_rc=${PIPESTATUS[0]}
    set -e
    printf '\n[INFO][COLLECT_LOG] file=%s\n' "${test_file}" >> "${LOG_ROOT}/ci_ut_collect_raw.txt"
    cat "${collect_log}" >> "${LOG_ROOT}/ci_ut_collect_raw.txt"

    nodeids=()
    while IFS= read -r nodeid; do
        [[ -n "${nodeid}" ]] && nodeids+=("${nodeid}")
    done < <(awk -v prefix="${test_file}::" 'index($0, prefix) == 1 { print }' "${collect_log}")
    for nodeid in "${nodeids[@]}"; do
        printf '%s\n' "${nodeid}" >> "${LOG_ROOT}/ci_ut_list.txt"
    done
    collected_nodes=$((collected_nodes + ${#nodeids[@]}))
    printf '[INFO][COLLECT_FILE] file=%s nodes=%s rc=%s log=%s\n' "${test_file}" "${#nodeids[@]}" "${collect_rc}" "${collect_log}" | tee -a "${LOG_ROOT}/ut.log"

    if [[ "${collect_rc}" -eq 124 || "${collect_rc}" -eq 137 ]]; then
        file_status=COLLECT_TIMEOUT
        file_collect_timeout=$((file_collect_timeout + 1))
        for nodeid in "${nodeids[@]}"; do record_case "${nodeid}" NOT_RUN 0 125 "${test_file}"; done
        file_row="${test_file}\t${file_status}\t${#nodeids[@]}\t0\t0\t${collect_rc}"
        printf '%b\n' "${file_row}" >> "${LOG_ROOT}/ut_file_status.tsv"
        echo "[INFO][COLLECT_ERROR] status=${file_status} file=${test_file} log=${collect_log}" | tee -a "${LOG_ROOT}/ut.log"
        tail -n 40 "${collect_log}"
        write_summary
        continue
    elif [[ "${collect_rc}" -ne 0 && "${collect_rc}" -ne 5 ]]; then
        file_status=COLLECT_FAIL
        file_collect_fail=$((file_collect_fail + 1))
        for nodeid in "${nodeids[@]}"; do record_case "${nodeid}" NOT_RUN 0 125 "${test_file}"; done
        file_row="${test_file}\t${file_status}\t${#nodeids[@]}\t0\t0\t${collect_rc}"
        printf '%b\n' "${file_row}" >> "${LOG_ROOT}/ut_file_status.tsv"
        echo "[INFO][COLLECT_ERROR] status=${file_status} file=${test_file} log=${collect_log}" | tee -a "${LOG_ROOT}/ut.log"
        tail -n 40 "${collect_log}"
        write_summary
        continue
    elif (( ${#nodeids[@]} == 0 )); then
        file_status=NO_TESTS
        file_skip=$((file_skip + 1))
        file_row="${test_file}\t${file_status}\t0\t0\t0\t${collect_rc}"
        printf '%b\n' "${file_row}" >> "${LOG_ROOT}/ut_file_status.tsv"
        echo "[INFO][COLLECT_FILE] status=${file_status} file=${test_file}" | tee -a "${LOG_ROOT}/ut.log"
        write_summary
        continue
    fi

    runnable_nodeids=()
    deselect_args=()
    runnable_list="${collect_log%.log}.runnable"
    deselect_list="${collect_log%.log}.deselect"
    : > "${runnable_list}"
    : > "${deselect_list}"
    known_in_file=0
    suite_skipped_in_file=0
    for nodeid in "${nodeids[@]}"; do
        if is_known_issue "${nodeid}"; then
            known_in_file=$((known_in_file + 1))
            known_issue_matched+=("${MATCHED_KNOWN_ISSUE_ENTRY}")
            printf '%s\n' "${nodeid}" >> "${LOG_ROOT}/known_issue_ut_cases.txt"
            record_case "${nodeid}" KNOWN_ISSUE_SKIP 0 0 "${test_file}"
            deselect_args+=("--deselect=${nodeid}")
            printf '%s\n' "--deselect=${nodeid}" >> "${deselect_list}"
        elif is_excluded_file "${test_file}"; then
            suite_skipped_in_file=$((suite_skipped_in_file + 1))
            record_case "${nodeid}" SUITE_SKIP 0 0 "${test_file}"
        else
            runnable_nodeids+=("${nodeid}")
            printf '%s\n' "${nodeid}" >> "${LOG_ROOT}/ci_ut_selected_list.txt"
            printf '%s\n' "${nodeid}" >> "${runnable_list}"
        fi
    done
    echo "[INFO][COLLECT_SELECTED] file=${test_file} collected=${#nodeids[@]} known_issue_skipped=${known_in_file} suite_skipped=${suite_skipped_in_file} runnable=${#runnable_nodeids[@]}" | tee -a "${LOG_ROOT}/ut.log"

    if (( ${#runnable_nodeids[@]} == 0 )); then
        file_status=KNOWN_ISSUES_ONLY
        if (( suite_skipped_in_file > 0 )); then
            file_status=EXCLUDED_BY_SUITE
        fi
        file_skip=$((file_skip + 1))
        file_row="${test_file}\t${file_status}\t${#nodeids[@]}\t${known_in_file}\t0\t0"
        printf '%b\n' "${file_row}" >> "${LOG_ROOT}/ut_file_status.tsv"
        echo "[INFO][COLLECT_FILE] status=${file_status} file=${test_file}" | tee -a "${LOG_ROOT}/ut.log"
        write_summary
        continue
    fi

    runnable_files+=("${test_file}")
    write_summary
done

echo "[INFO][COLLECT_SUMMARY] mode=per_file files=${file_total} collected_nodes=${collected_nodes} runnable_files=${#runnable_files[@]} known_issue_skipped=${ut_known_issue_skip} collect_timeout=${file_collect_timeout} collect_fail=${file_collect_fail} selected_file_missing=${missing_selected_files} list=${LOG_ROOT}/ci_ut_list.txt" | tee -a "${LOG_ROOT}/ut.log"

file_index=0
for test_file in "${runnable_files[@]}"; do
    file_index=$((file_index + 1))
    file_log="${LOG_ROOT}/ut_by_file/${test_file}.log"
    junit_xml="${LOG_ROOT}/ut_by_file/${test_file}.xml"
    mkdir -p "$(dirname "${file_log}")"
    : > "${file_log}"
    rm -f -- "${junit_xml}"
    junit_args=("--junitxml=${junit_xml}" -o junit_family=xunit2)
    echo "[PYTEST_FILE] START [${file_index}/${#runnable_files[@]}] ${test_file}" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
    collect_log="${LOG_ROOT}/collect_by_file/${test_file}.log"
    mapfile -t runnable_nodeids < "${collect_log%.log}.runnable"
    mapfile -t deselect_args < "${collect_log%.log}.deselect"
    nodeids_count=$(( ${#runnable_nodeids[@]} + ${#deselect_args[@]} ))
    known_in_file=${#deselect_args[@]}
    file_run_start=$(date +%s)
    repro_command=""
    printf -v repro_command '%q ' "${PYTHON_BIN}" -P -m pytest --import-mode=append -v -s --color=no "${test_file}" "${deselect_args[@]}" "${junit_args[@]}"
    echo "[LOCAL REPRO COMMAND] cd $(printf '%q' "${WORK_ROOT}") && ${repro_command% }" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
    echo "[INFO][FILE_RUN] timeout=${TEST_TIMEOUT_SECONDS}s path=${test_file} log=${file_log}" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
    set +e
    timeout --signal=TERM --kill-after=8s "${TEST_TIMEOUT_SECONDS}s" \
        "${PYTHON_BIN}" -P -m pytest --import-mode=append -v -s --color=no \
        "${test_file}" "${deselect_args[@]}" "${junit_args[@]}" 2>&1 | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
    run_rc=${PIPESTATUS[0]}
    set -e
    file_duration=$(( $(date +%s) - file_run_start ))
    run_timed_out=0
    [[ "${run_rc}" -eq 124 || "${run_rc}" -eq 137 ]] && run_timed_out=1

    file_failed=0
    file_incomplete=0
    file_completed=0
    timeout_assigned=0
    declare -A junit_statuses=()
    junit_results="${junit_xml%.xml}.results.tsv"
    if junit_case_results "${junit_xml}" "${collect_log%.log}.runnable" > "${junit_results}" 2>> "${file_log}"; then
        while IFS=$'\t' read -r nodeid case_status; do
            junit_statuses["${nodeid}"]="${case_status}"
        done < "${junit_results}"
    else
        echo "[ERROR][JUNIT] missing or invalid report for ${test_file}; see ${file_log}" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
        file_failed=1
        file_incomplete=$((1 - run_timed_out))
    fi
    for nodeid in "${runnable_nodeids[@]}"; do
        case_status="${junit_statuses["${nodeid}"]:-}"
        case_rc=0
        case "${case_status}" in
            PASS|SKIP|XFAILED) ;;
            FAIL) case_rc=1; file_failed=1 ;;
            ERROR) case_status=ERROR; case_rc=1; file_failed=1 ;;
            "")
                if (( run_timed_out && timeout_assigned == 0 )); then
                    case_status=TIMEOUT
                    case_rc=124
                    timeout_assigned=1
                elif (( run_timed_out )); then
                    case_status=NOT_RUN
                    case_rc=125
                else
                    echo "[ERROR][JUNIT] missing testcase result: ${nodeid}" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
                    case_status=ERROR
                    case_rc=1
                    file_failed=1
                    file_incomplete=1
                fi
                ;;
        esac
        record_case "${nodeid}" "${case_status}" "${file_duration}" "${case_rc}" "${test_file}"
        if [[ "${case_status}" != NOT_RUN && "${case_status}" != TIMEOUT ]]; then
            file_completed=$((file_completed + 1))
        fi
    done
    files_with_missing_results=$((files_with_missing_results + file_incomplete))

    if (( run_timed_out )); then
        printf '\n' | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
        file_status=TIMEOUT
        file_timeout=$((file_timeout + 1))
    elif (( run_rc != 0 || file_failed )); then
        file_status=FAIL
        file_fail=$((file_fail + 1))
    else
        file_status=PASS
        file_pass=$((file_pass + 1))
    fi
    file_row="${test_file}\t${file_status}\t${nodeids_count}\t${known_in_file}\t${file_completed}\t${file_duration}\t${run_rc}"
    printf '%b\n' "${file_row}" >> "${LOG_ROOT}/ut_file_status.tsv"
    echo "[INFO][FILE_RESULT] index=${file_index}/${#runnable_files[@]} file=${test_file} status=${file_status} completed=${file_completed} cases=${nodeids_count} duration_seconds=${file_duration} rc=${run_rc} log=${file_log}" | tee -a "${file_log}" "${LOG_ROOT}/ut.log"
    write_summary
done

for known in "${known_issue_nodes[@]}"; do
    matched=0
    for matched_nodeid in "${known_issue_matched[@]}"; do
        if [[ "${matched_nodeid}" == "${known}" ]]; then
            matched=1
            break
        fi
    done
    if (( matched == 0 )); then
        echo "[WARN] known-issue node ID did not match collected tests: ${known}" | tee -a "${LOG_ROOT}/ut.log"
    fi
done
write_summary
summary_args=(
    "ut_fail=${ut_fail}" "ut_timeout=${ut_timeout}" "ut_not_run=${ut_not_run}"
    "ut_error=${ut_error}" "file_fail=${file_fail}" "file_timeout=${file_timeout}"
    "file_collect_timeout=${file_collect_timeout}" "file_collect_fail=${file_collect_fail}"
)
printf '[PYTEST_SUMMARY]'
printf ' %s' "${summary_args[@]}"
printf '\n'
result_total=$((ut_pass + ut_fail + ut_skip + ut_xfailed + ut_xpassed + ut_error + ut_timeout + ut_not_run + ut_known_issue_skip + ut_suite_skip))
result_pass=$((ut_pass + ut_xpassed))
result_fail=$((ut_fail + ut_error))
result_skip=$((ut_skip + ut_xfailed + ut_known_issue_skip))
missing_summaries=$((file_collect_timeout + file_collect_fail + file_timeout + files_with_missing_results))
printf '\n======================================\nSUMMARY\n======================================\n' | tee -a "${LOG_ROOT}/ut.log"
grep -F '[INFO][FILE_RESULT]' "${LOG_ROOT}/ut.log" || true
echo "[INFO][COLLECT_SUMMARY] mode=per_file files=${file_total} collected_nodes=${collected_nodes} runnable_files=${#runnable_files[@]} known_issue_skipped=${ut_known_issue_skip} collect_timeout=${file_collect_timeout} collect_fail=${file_collect_fail} list=${LOG_ROOT}/ci_ut_list.txt" | tee -a "${LOG_ROOT}/ut.log"
printf '[INFO][CI_RESULT] total=%d pass=%d fail=%d skip=%d timeout=%d not_run=%d missing_summaries=%d known_issue_skip=%d selected_file_missing=%d files=%d file_pass=%d file_fail=%d\n' \
    "${result_total}" "${result_pass}" "${result_fail}" "${result_skip}" "${ut_timeout}" "${ut_not_run}" "${missing_summaries}" "${ut_known_issue_skip}" "${missing_selected_files}" "${file_total}" "${file_pass}" "${file_fail}" | tee -a "${LOG_ROOT}/ut.log"
"${PYTHON_BIN}" - "${LOG_ROOT}" "${COLLECTION_TIMEOUT_SECONDS}" <<'PY' | tee "${LOG_ROOT}/fail.log" | tee -a "${LOG_ROOT}/ut.log"
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

from _pytest.junitxml import bin_xml_escape, mangle_test_address

root = Path(sys.argv[1])
collect_timeout = sys.argv[2]
sections = {"Collect fail": [], "UT fail": [], "UT timeout": []}
case_failures = {}
for row in (root / "ut_case_status.tsv").read_text().splitlines():
    nodeid, status, _, _, filename = row.split("\t")
    if status in {"FAIL", "ERROR", "NOT_RUN"}:
        case_failures.setdefault(filename, []).append((nodeid, status))


def one_line(text):
    return " ".join(text.split())


def log_errors(text):
    errors = []
    for line in text.splitlines():
        if re.match(r"^(?:E\s+|.*(?:Error|Exception):|INTERNALERROR>|Fatal Python error:|\[ERROR\])", line):
            message = one_line(re.sub(r"^E\s+", "", line))
            if message not in errors:
                errors.append(message)
    return "; ".join(errors)


for row in (root / "ut_file_status.tsv").read_text().splitlines():
    columns = row.split("\t")
    filename, status = columns[:2]
    if status in {"COLLECT_FAIL", "COLLECT_TIMEOUT"}:
        log = root / "collect_by_file" / f"{filename}.log"
        reason = (
            f"collection timeout {collect_timeout}s"
            if status == "COLLECT_TIMEOUT"
            else log_errors(log.read_text(errors="replace")) or f"collection exited {columns[-1]}; error detail unavailable"
        )
        sections["Collect fail"].append(f"{filename} error: {reason} (log={log})")
        continue
    if status not in {"FAIL", "TIMEOUT"}:
        continue
    log = root / "ut_by_file" / f"{filename}.log"
    text = log.read_text(errors="replace")
    if status == "TIMEOUT":
        match = re.search(r"\[INFO\]\[FILE_RUN\] timeout=(\d+)s", text)
        if match is None:
            raise ValueError(f"missing configured timeout in {log}")
        sections["UT timeout"].append(f"{filename} timeout {match[1]}s (log={log})")
    reasons = {}
    xml = log.with_suffix(".xml")
    report_error = ""
    try:
        for case in ET.parse(xml).iter("testcase"):
            key = (case.get("classname"), case.get("name"))
            for tag in ("failure", "error"):
                for failure in case.findall(tag):
                    message = one_line(failure.get("message") or failure.text or f"{tag}: detail unavailable")
                    reasons.setdefault(key, []).append(message)
    except (OSError, ET.ParseError) as exc:
        report_error = f"JUnit report unavailable: {exc}"
    reported = False
    for nodeid, case_status in case_failures.get(filename, []):
        if case_status == "NOT_RUN" and status == "TIMEOUT":
            continue
        names = mangle_test_address(nodeid)
        key = (".".join(names[:-1]), bin_xml_escape(names[-1]))
        messages = reasons.get(key)
        reason = "; ".join(dict.fromkeys(messages)) if messages else (
            report_error or "JUnit testcase result missing"
        )
        sections["UT fail"].append(f"{nodeid} {reason} (log={log})")
        reported = True
    if status == "FAIL" and not reported:
        reason = log_errors(text) or report_error or "pytest process failed without a failed testcase"
        sections["UT fail"].append(f"{filename} exit={columns[-1]} {reason} (log={log})")

for title, entries in sections.items():
    if entries:
        print(f"\n{title}:")
        print("\n".join(entries))
PY
if (( ut_fail || ut_timeout || ut_not_run || ut_error || file_fail || file_timeout || file_collect_timeout || file_collect_fail || missing_selected_files )); then
    exit 1
fi
