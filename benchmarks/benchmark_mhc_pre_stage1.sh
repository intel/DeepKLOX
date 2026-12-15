#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
set -euo pipefail
umask 077

# Examples:
#   TOKENS="1 16 32 64 127" ./benchmarks/benchmark_mhc_pre_stage1.sh
#   TOKENS="128 256 1024" ./benchmarks/benchmark_mhc_pre_stage1.sh
#   OP=mhc_pre TOKENS="1 16 24" ./benchmarks/benchmark_mhc_pre_stage1.sh
#   TOKENS="1 2 4 8 16" ./benchmarks/benchmark_mhc_pre_stage1.sh --op mhc_fused_post_pre
#   TOKENS="1 8 32 1024" ./benchmarks/benchmark_mhc_pre_stage1.sh --delayed --fuse-norm
#   DELAYED=1 OP=mhc_pre ./benchmarks/benchmark_mhc_pre_stage1.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

HIDDEN_SIZE="${HIDDEN_SIZE:-4096}"
WARMUP="${WARMUP:-10}"
ITERS="${ITERS:-300}"
ROTATE_MB="${ROTATE_MB:-256}"
OP="${OP:-mhc_fused_post_pre}"
DELAYED="${DELAYED:-0}"
FUSE_NORM="${FUSE_NORM:-0}"
read -r -a TOKENS <<< "${TOKENS:-1 2 4 8 16 32 64 96 127 128 256 1024}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --op)
            [[ $# -ge 2 ]] || {
                echo "error: --op requires a value" >&2
                exit 1
            }
            OP="$2"
            shift 2
            ;;
        --delayed)
            DELAYED=1
            shift
            ;;
        --fuse-norm)
            FUSE_NORM=1
            shift
            ;;
        *)
            echo "error: unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

if [[ ${#TOKENS[@]} -eq 0 ]]; then
    echo "error: TOKENS must contain at least one token count" >&2
    exit 1
fi

command -v unitrace >/dev/null 2>&1 || {
    echo "error: unitrace not found in PATH" >&2
    exit 1
}

EXTRA_ARGS=()
[[ "$DELAYED" == "1" ]] && EXTRA_ARGS+=(--delayed)
[[ "$FUSE_NORM" == "1" ]] && EXTRA_ARGS+=(--fuse-norm)

TMP_DIR="$(mktemp -d)"
chmod 0700 "${TMP_DIR}"
trap 'rm -rf "$TMP_DIR"' EXIT

kernel_avg_ns() {
    local pattern="$1"
    local log="$2"
    awk -F',' -v pattern="$pattern" '
        $0 ~ pattern {
            # Unitrace quotes the kernel name, but awk does not implement CSV
            # quoting. Template commas therefore add fields. Timing columns
            # are stable from the right: ..., Average, Min, Max.
            value = $(NF - 2)
            gsub(/[[:space:]]/, "", value)
            print value
            exit
        }
    ' "$log"
}

ROW_FMT="%-12s %14s %20s %22s %14s %14s %18s %15s %19s %23s %24s %19s %16s\n"
printf "$ROW_FMT" \
    "num_tokens" "post_opt_ns" "stage1_vector_ns" "fused_post_stage1_ns" "stage2_avg_ns" \
    "b_split_ns" "bf16x2_gemm_ns" "tf32_gemm_ns" "fused_stage2_ns" \
    "delayed_stage1_ns" "delayed_post_collapse_ns" "delayed_stage2_ns" "total_ns"
for n in "${TOKENS[@]}"; do
    if [[ ! "$n" =~ ^[1-9][0-9]*$ ]]; then
        echo "error: invalid token count: $n" >&2
        exit 1
    fi

    log="$TMP_DIR/${OP}_n${n}.log"

    if ! unitrace --device-timing \
        python3 "$REPO_ROOT/benchmarks/benchmark_mhc.py" \
            --op "$OP" \
            --num-tokens "$n" \
            --hidden-size "$HIDDEN_SIZE" \
            --warmup "$WARMUP" \
            --iters "$ITERS" \
            --rotate-mb "$ROTATE_MB" \
            ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
        >"$log" 2>&1; then
        cat "$log" >&2
        exit 1
    fi

    post_opt_ns="$(kernel_avg_ns 'MhcPostOptKernel<[0-9]+>' "$log")"
    vector_ns="$(kernel_avg_ns 'MhcPreStage1Vector<' "$log")"
    fused_post_stage1_ns="$(kernel_avg_ns 'MhcFusedPostPreStage1Vector<' "$log")"
    standalone_stage2_ns="$(kernel_avg_ns 'MhcPreStage2<[0-9]+>' "$log")"
    b_split_ns="$(kernel_avg_ns 'MhcPreBSplit<[0-9]+>' "$log")"
    bf16x2_gemm_ns="$(kernel_avg_ns 'MhcPreSplitKGemm<[0-9]+>' "$log")"
    tf32_gemm_ns="$(kernel_avg_ns 'MhcPreSplitKGemmTf32<[0-9]+>' "$log")"
    fused_stage2_ns="$(kernel_avg_ns 'MhcPreFusedReduceStage2<' "$log")"
    # Delayed fused post+pre (Xe3P only, mhc_fused_post_pre_delayed.cpp).
    delayed_stage1_ns="$(kernel_avg_ns 'MhcDelayedSmallStage1<' "$log")"
    delayed_post_ns="$(kernel_avg_ns 'MhcDelayedPostCollapse<' "$log")"
    delayed_stage2_ns="$(kernel_avg_ns 'MhcDelayedStage2(SgPerToken)?<' "$log")"

    if [[ -z "$post_opt_ns$vector_ns$fused_post_stage1_ns$standalone_stage2_ns$b_split_ns$bf16x2_gemm_ns$tf32_gemm_ns$fused_stage2_ns$delayed_stage1_ns$delayed_post_ns$delayed_stage2_ns" ]]; then
        echo "error: no Mhc kernel timing was found for op=$OP num_tokens=$n" >&2
        cat "$log" >&2
        exit 1
    fi

    # Sum the reported kernel averages; absent stages contribute zero.
    # This is device kernel time, not end-to-end latency (no host/launch gaps).
    total_ns="$(printf '%s\n' \
        "$post_opt_ns" "$vector_ns" "$fused_post_stage1_ns" \
        "$standalone_stage2_ns" "$b_split_ns" "$bf16x2_gemm_ns" \
        "$tf32_gemm_ns" "$fused_stage2_ns" \
        "$delayed_stage1_ns" "$delayed_post_ns" "$delayed_stage2_ns" \
        | awk '{ total += $1 } END { printf "%.0f", total }')"

    printf "$ROW_FMT" \
        "$n" "${post_opt_ns:--}" "${vector_ns:--}" "${fused_post_stage1_ns:--}" \
        "${standalone_stage2_ns:--}" "${b_split_ns:--}" \
        "${bf16x2_gemm_ns:--}" "${tf32_gemm_ns:--}" \
        "${fused_stage2_ns:--}" "${delayed_stage1_ns:--}" \
        "${delayed_post_ns:--}" "${delayed_stage2_ns:--}" "$total_ns"
done
