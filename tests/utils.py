# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import os


_VALID_TEST_SCOPES = {"ci", "full"}


def get_test_scope() -> str:
    """Resolve the active test scope.

    Priority:
      1. DEEPKLOX_KERNEL_TEST_SCOPE
      2. Default: full
    """
    scope = os.getenv("DEEPKLOX_KERNEL_TEST_SCOPE", "").strip().lower()
    if scope:
        if scope not in _VALID_TEST_SCOPES:
            raise ValueError(
                "Unsupported DEEPKLOX_KERNEL_TEST_SCOPE value: "
                f"{scope!r}. Supported values are: ci, full"
            )
        return scope

    return "full"


_MISSING = object()


def _lookup_scope_params(scope_params, key):
    if key in scope_params:
        return scope_params[key]
    if "default" in scope_params:
        return scope_params["default"]
    return _MISSING


def get_scope_params(full_scope_params, ci_scope_params, key="default"):
    full_active = _lookup_scope_params(full_scope_params, key)

    if get_test_scope() == "ci":
        ci_active = _lookup_scope_params(ci_scope_params, key)
        if ci_active is not _MISSING:
            if ci_active is None:
                return None
            if isinstance(full_active, dict) and isinstance(ci_active, dict):
                return {**full_active, **ci_active}
            return ci_active

    if full_active is not _MISSING:
        return full_active

    return None
