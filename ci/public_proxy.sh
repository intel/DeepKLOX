#!/usr/bin/env bash
# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

configure_ci_proxy() {
    local proxy_value
    proxy_value="${CI_HTTP_PROXY:-${http_proxy:-${HTTP_PROXY:-}}}"
    if [[ -n "${proxy_value}" ]]; then
        export http_proxy="${proxy_value}" HTTP_PROXY="${proxy_value}"
    fi
    proxy_value="${CI_HTTPS_PROXY:-${https_proxy:-${HTTPS_PROXY:-}}}"
    if [[ -n "${proxy_value}" ]]; then
        export https_proxy="${proxy_value}" HTTPS_PROXY="${proxy_value}"
    fi
    proxy_value="${CI_NO_PROXY:-${no_proxy:-${NO_PROXY:-}}}"
    if [[ -n "${proxy_value}" ]]; then
        export no_proxy="${proxy_value}" NO_PROXY="${proxy_value}"
    fi
}

docker_build_user() {
    local security_options
    security_options=$(docker info --format '{{range .SecurityOptions}}{{println .}}{{end}}') || return 1
    if grep -Fxq 'name=rootless' <<< "${security_options}"; then
        echo '0:0'
    else
        echo "$(id -u):$(id -g)"
    fi
}

docker_build_with_proxy() {
    local proxy_name
    local -a proxy_args=()
    for proxy_name in http_proxy https_proxy no_proxy HTTP_PROXY HTTPS_PROXY NO_PROXY; do
        if [[ -n "${!proxy_name:-}" ]]; then
            proxy_args+=(--build-arg "${proxy_name}")
        fi
    done
    docker build "${proxy_args[@]}" "$@"
}