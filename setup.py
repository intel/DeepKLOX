# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
import sys
import functools
import importlib
import warnings
import os
import re
import ast
import glob
import shlex
import shutil
from pathlib import Path
import platform
from datetime import datetime, timezone

from setuptools import Extension, setup, find_packages
from setuptools.command.build_ext import build_ext

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    try:
        from wheel.bdist_wheel import bdist_wheel as _bdist_wheel
    except ImportError:
        _bdist_wheel = None
import subprocess

import torch
from torch.utils.cpp_extension import (
    BuildExtension,
    SyclExtension,
    SYCL_HOME,
    _SYCL_DLINK_FLAGS,
)

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()


# ---------------------------------------------------------------------------
# Kernel-selection CLI flags
# ---------------------------------------------------------------------------
# Which kernels go into the binary is a *build* decision, so the variables that
# carry it are read here and nowhere else. They stay environment variables for
# two load-bearing reasons: the kernel generators below run as subprocesses that
# inherit this process's environment, and every existing build (CI scripts,
# docs, wheel recipes) already speaks the env form.
#
# The flags below are therefore thin aliases, not a second mechanism: each one
# translates to the canonical variable and is then removed from sys.argv so
# setuptools never sees it. That keeps the env form authoritative and means a
# flag can never do something the variable cannot.
#
# Scope: a direct ``python setup.py build_ext --kernels=...`` invocation only.
# ``pip install .`` consumes its own arguments, so through pip the environment
# variable is still the only way to select kernels.
_KERNEL_SELECTION_FLAGS = {
    "--kernels": "DEEPKLOX_ENABLED_KERNELS",
    "--sageattn-head-dims": "DEEPKLOX_SAGEATTN_HEAD_DIMS",
    "--sageattn-dtypes": "DEEPKLOX_SAGEATTN_DTYPES",
    "--sageattn-v2-head-dims": "DEEPKLOX_SAGEATTN_V2_HEAD_DIMS",
    "--sageattn-v2-backends": "DEEPKLOX_SAGEATTN_V2_BACKENDS",
    "--sageattn-only": "DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY",
}

# ``--sageattn-only`` is the one flag whose value is not passed through
# verbatim: the variable behind it is a boolean, so the flag names the family to
# keep (or "none" to disable the shortcut) instead of taking a 0/1.
_SAGEATTN_ONLY_VALUES = {
    "v3-hybrid": "1",
    "v3_hybrid": "1",
    "none": "0",
    "off": "0",
}


def consume_kernel_selection_flags(argv):
    """Apply ``--kernels``-style flags to the environment; return clean argv.

    ``argv`` is ``sys.argv``; the returned list has the consumed flags removed.
    A flag whose value disagrees with an already-exported variable is an error
    rather than a silent override: CI exports e.g. ``DEEPKLOX_BSA=1`` and a
    developer passing ``--kernels`` on top of that would otherwise spend a lot
    of time wondering why the binary differs from what they asked for.
    """
    remaining = []
    index = 0
    while index < len(argv):
        arg = argv[index]
        flag, sep, inline_value = arg.partition("=")
        if flag not in _KERNEL_SELECTION_FLAGS:
            remaining.append(arg)
            index += 1
            continue

        if sep:
            value = inline_value
            index += 1
        else:
            if index + 1 >= len(argv):
                raise SystemExit(f"{flag} requires a value")
            value = argv[index + 1]
            index += 2

        if flag == "--sageattn-only":
            try:
                value = _SAGEATTN_ONLY_VALUES[value.strip().lower()]
            except KeyError:
                raise SystemExit(
                    f"{flag} accepts {sorted(_SAGEATTN_ONLY_VALUES)}, got {value!r}"
                )
        elif not value.strip():
            raise SystemExit(f"{flag} requires a non-empty value")

        name = _KERNEL_SELECTION_FLAGS[flag]
        existing = os.environ.get(name)
        if existing is not None and existing != value:
            raise SystemExit(
                f"{flag}={value} conflicts with {name}={existing} in the "
                f"environment; unset {name} or drop the flag"
            )
        os.environ[name] = value

    return remaining


if __name__ == "__main__":
    # Only a direct `python setup.py ...` run owns sys.argv. Under pip the
    # arguments below are pip's, so leave them alone.
    sys.argv = consume_kernel_selection_flags(sys.argv)


# ninja build does not work unless include_dirs are abs path
this_dir = os.path.dirname(os.path.abspath(__file__))

sys.path.insert(0, this_dir)
sys.path.insert(0, os.path.join(this_dir, "csrc", "mha", "xe_3", "tools"))
import mha_build_helper  # noqa: E402


def configure_sycl_ccache():
    """Put a ccache-backed icpx launcher in PATH for PyTorch's SYCL build."""
    mode = os.getenv("DEEPKLOX_USE_CCACHE", "auto").strip().lower()
    disabled_values = {"0", "false", "no", "off"}
    enabled_values = {"1", "true", "yes", "on"}
    if mode in disabled_values:
        print("SYCL ccache is disabled by DEEPKLOX_USE_CCACHE")
        return
    if mode not in enabled_values | {"auto"}:
        raise ValueError(
            "Unsupported DEEPKLOX_USE_CCACHE value: "
            f"{mode}. Supported values are: auto, 1, 0"
        )

    ccache = shutil.which("ccache")
    sycl_compiler_name = "icx" if sys.platform == "win32" else "icpx"
    sycl_compiler = shutil.which(sycl_compiler_name)
    missing = []
    if ccache is None:
        missing.append("ccache")
    if sycl_compiler is None:
        missing.append(sycl_compiler_name)
    if missing:
        message = f"Cannot enable SYCL ccache; missing: {', '.join(missing)}"
        if mode in enabled_values:
            raise RuntimeError(message)
        print(f"{message}. Continuing without ccache.")
        return

    if os.name == "nt":
        message = "The DeepKLOX SYCL ccache launcher currently requires POSIX"
        if mode in enabled_values:
            raise RuntimeError(message)
        print(f"{message}. Continuing without ccache.")
        return

    launcher_dir = Path(this_dir) / "build" / "compiler-launchers"
    launcher_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    launcher_dir.chmod(0o700)
    launcher = launcher_dir / sycl_compiler_name
    # icpx preprocessing emits #line entries for temporary /tmp/icpx-* files
    # that are gone before ccache parses the output. Depend mode hashes the
    # compiler-generated depfile instead and avoids bad_input_file fallbacks.
    launcher_text = (
        "#!/bin/sh\n"
        "is_compile=0\n"
        "expect_output=0\n"
        "has_depfile=0\n"
        "output=\n"
        'for arg in "$@"; do\n'
        '    if [ "$expect_output" = 1 ]; then\n'
        "        output=$arg\n"
        "        expect_output=0\n"
        "        continue\n"
        "    fi\n"
        '    case "$arg" in\n'
        "        -c) is_compile=1 ;;\n"
        "        -MD|-MMD|-MF) has_depfile=1 ;;\n"
        "        -o) expect_output=1 ;;\n"
        "    esac\n"
        "done\n"
        'if [ "$is_compile" = 1 ] && [ -n "$output" ]; then\n'
        "    export CCACHE_DEPEND=1\n"
        '    if [ "$has_depfile" = 1 ]; then\n'
        f'        exec {shlex.quote(ccache)} {shlex.quote(sycl_compiler)} "$@"\n'
        "    fi\n"
        f"    exec {shlex.quote(ccache)} {shlex.quote(sycl_compiler)} "
        '"$@" -MD -MF "$output.d"\n'
        "fi\n"
        f'exec {shlex.quote(sycl_compiler)} "$@"\n'
    )
    if not launcher.exists() or launcher.read_text() != launcher_text:
        launcher.write_text(launcher_text)
    launcher.chmod(0o700)

    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    launcher_dir_str = os.fspath(launcher_dir)
    if launcher_dir_str not in path_entries:
        os.environ["PATH"] = os.pathsep.join([launcher_dir_str, *path_entries])

    os.environ.setdefault("CCACHE_BASEDIR", this_dir)
    os.environ.setdefault("CCACHE_MAXSIZE", "20G")
    if "CCACHE_STATSLOG" not in os.environ:
        stats_log = Path(this_dir) / "build" / "ccache-stats.log"
        stats_log.unlink(missing_ok=True)
        os.environ["CCACHE_STATSLOG"] = os.fspath(stats_log)
    cache_dir = os.environ.get("CCACHE_DIR", "the ccache default")
    print(
        f"Using ccache for SYCL compilation: {sycl_compiler_name} -> "
        f"{ccache} {sycl_compiler} (depend mode, cache: {cache_dir}). "
        f"Ninja commands still display '{sycl_compiler_name}' because that "
        "name resolves to the launcher above."
    )


THIRD_PARTY_DIR = Path("third-party")
SUBMODULE_DIRS = {
    "sycl_tla": THIRD_PARTY_DIR / "sycl-tla",
}
# The only sycl-tla DeepKLOX builds against.
sycl_tla_submodule = "sycl_tla"


def submodule_rel_path(name):
    return SUBMODULE_DIRS[name]


def submodule_abs_path(name):
    return Path(this_dir) / SUBMODULE_DIRS[name]


IS_XPU = True

# temporary name for now
PACKAGE_NAME = "deepklox"
BINARY_NAME = "deepklox._C"
BUILD_BACKEND = os.getenv("DEEPKLOX_BUILD_BACKEND", "cmake").strip().lower()
if BUILD_BACKEND not in {"cmake", "legacy"}:
    raise ValueError(
        f"DEEPKLOX_BUILD_BACKEND must be 'cmake' or 'legacy', got: {BUILD_BACKEND!r}"
    )

# FORCE_BUILD: Force a fresh build locally, instead of attempting to find prebuilt wheels
FORCE_BUILD = os.getenv("DEEPKLOX_FORCE_BUILD", "FALSE") == "TRUE"
# For CI, we want the option to build with C++11 ABI since the nvcr images use C++11 ABI
FORCE_CXX11_ABI = os.getenv("DEEPKLOX_FORCE_CXX11_ABI", "FALSE") == "TRUE"
DEFAULT_MAX_JOBS = 64
DEFAULT_LINK_JOBS = 64
DEFAULT_HEAVY_JOBS = 1
# Per MHA job: one light (< 6 GB) plus half a heavy (< 10 GB) compile job.
MHA_COMPILE_GB_PER_JOB = 11

DEEPKLOX_HEAVY_COMPILE_SOURCES = frozenset(
    {
        "csrc/gdn/xe_3/gdn_decode_xe3.cpp",
        "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_bf16.cpp",
        "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_f32.cpp",
        "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_f32_blocked.cpp",
        "csrc/gdn/xe_3/instances/gdn_conv_mtp_state_bf16.cpp",
        "csrc/gdn/xe_3/instances/gdn_conv_mtp_state_f32.cpp",
        "csrc/sageattn/v2/instantiations/sageattn_v2_mxfp8_k128_bf16.cpp",
        "csrc/sageattn/v2/instantiations/sageattn_v2_mxfp8_k128_fp16.cpp",
        "csrc/sageattn/v2/instantiations/sageattn_v2_mxfp8_k256_bf16.cpp",
        "csrc/sageattn/v2/instantiations/sageattn_v2_mxfp8_k256_fp16.cpp",
        "csrc/sageattn/v3_pure/sageattn_v3_pure_fwd.cpp",
    }
)


def get_positive_int_env(name, default):
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{name} must be a positive integer, got: {raw_value!r}"
        ) from exc
    if value < 1:
        raise ValueError(f"{name} must be a positive integer, got: {raw_value!r}")
    return value


LINK_JOBS = get_positive_int_env("DEEPKLOX_LINK_JOBS", DEFAULT_LINK_JOBS)

# DeepKLOX only builds for Xe3P (CRI). XPU_BUILD_WITH_XE3P used to select between the
# Xe2 and Xe3P builds; it is still accepted when unset or 1 so existing scripts keep
# working, and rejected otherwise because the Xe2 build no longer exists.
if os.getenv("XPU_BUILD_WITH_XE3P", "1") not in ("", "1"):
    raise ValueError(
        "XPU_BUILD_WITH_XE3P="
        f"{os.getenv('XPU_BUILD_WITH_XE3P')!r}: the Xe2 build was removed and "
        "DeepKLOX only builds for Xe3P (CRI). Unset XPU_BUILD_WITH_XE3P or set it to 1."
    )

# Extra device-link flags per extension name. torch shares ONE device-link flag
# list across every extension it builds (_SYCL_DLINK_FLAGS), so per-extension
# flags are added around each build_extension() call (NinjaBuildExtension).
EXTENSION_DLINK_FLAGS = {}

# The IGC option the sycl-tla 01_grouped_gemm benchmark target links with
# (benchmarks/applications/01_grouped_gemm/CMakeLists.txt, 10000 there).
# DEEPKLOX_IGC_VECTOR_ALIAS_BB_THRESHOLD=<n> applies it to _C -- opt-in, because
# it changes code generation for every kernel in _C, not just the MoE tiles.
IGC_VECTOR_ALIAS_BB_THRESHOLD = os.getenv("DEEPKLOX_IGC_VECTOR_ALIAS_BB_THRESHOLD", "")


def igc_vector_alias_flag(threshold):
    return f'-Xs "-options \\"-igc_opts \'VectorAliasBBThreshold={int(threshold)}\'\\""'


# Check the sycl-tla submodule out at this ref (branch/tag/SHA) after syncing it.
# Without this, `git submodule update` below silently resets the submodule to the
# SHA pinned in the superproject index on every build.
SYCL_TLA_REF = os.getenv("DEEPKLOX_SYCL_TLA_REF", "")

# Restrict the `sageattn` kernel group to a specific SageAttention family.
# Disabling a family skips its interface TU and generated instantiations, and
# the matching Python bindings are not registered (the Python layer raises a
# clear error if an unbuilt backend is requested).
SAGEATTN_V3_HYBRID_ONLY = os.getenv("DEEPKLOX_SAGEATTN_V3_HYBRID_ONLY", "0") == "1"
# SageAttention V1 (INT8 QK + MXFP8 PV) is a Xe3P engine, OFF BY DEFAULT (opt in
# with DEEPKLOX_SAGEATTN_V1=1). CI opts in via ci/ci_env.sh so the V1 unit tests
# have a kernel to exercise; the nightly/default build stays off, which keeps V1
# out of the artifact that does not test it. Being built only makes it
# available; it is still NOT what sageattn() picks on its own --
# precision="auto" resolves to V2 MXFP8, and V1 is selected by
# precision="int8"/"v1" or by the fmt="int8_mxfp8" quant/attend split.
SAGEATTN_V1 = (
    not SAGEATTN_V3_HYBRID_ONLY and os.getenv("DEEPKLOX_SAGEATTN_V1", "0") == "1"
)
SAGEATTN_V2 = (
    not SAGEATTN_V3_HYBRID_ONLY and os.getenv("DEEPKLOX_SAGEATTN_V2", "1") == "1"
)
# Sage V3 Hybrid (MXFP4 Q/K + MXFP8 E4M3 P/V) is a CRI-only prefill variant,
# ON BY DEFAULT (opt out with DEEPKLOX_SAGEATTN_V3_HYBRID=0). Standalone path:
# never selected by sageattn(), independent of the V1/V2 families.
SAGEATTN_V3_HYBRID = SAGEATTN_V3_HYBRID_ONLY or (
    os.getenv("DEEPKLOX_SAGEATTN_V3_HYBRID", "1") == "1"
)
# Sage V3 pure-MXFP4 (E2M1 QK + E2M1 PV) is a
# CRI-only prefill variant, ON BY DEFAULT (opt out with DEEPKLOX_SAGEATTN_V3=0).
# Standalone like the hybrid: never selected by sageattn(), independent of the
# V1/V2 families and of DEEPKLOX_SAGEATTN_V3_HYBRID.
SAGEATTN_V3_PURE = (
    not SAGEATTN_V3_HYBRID_ONLY and os.getenv("DEEPKLOX_SAGEATTN_V3", "1") == "1"
)
if SAGEATTN_V3_HYBRID_ONLY:
    os.environ["DEEPKLOX_ENABLED_KERNELS"] = "sageattn"
SAGEATTN_PHYBRID = os.getenv("DEEPKLOX_SAGEATTN_PHYBRID", "0") == "1"
# BSA (block-sparse FMHA, ported from the cutlass-bsa examples) is a CRI-only
# backend family fed by a clone of the hybrid sparse router. DEEPKLOX_BSA
# enables both FP8 Q64 and BF16; it defaults on for Xe3P builds and is ignored
# for other targets.
# (The FP8-Q128 backend was retired 2026-10-03; Q64 supersedes it.)
BSA_REQUESTED = os.getenv("DEEPKLOX_BSA", "1") == "1"
BSA_ALL = False
# Sparge (CRI): the router's pool/self-similarity kernel and, when the
# mha_prefill group is built, the block-sparse XE3 prefill. The v3_hybrid
# block-sparse path is part of the DEEPKLOX_SAGEATTN_V3_HYBRID TU.
SPARGE_REQUESTED = os.getenv("DEEPKLOX_SPARGE", "1") == "1"
SPARGE_ALL = False
BLOCK_SPARSE_FA = False

XPU_KERNEL_GROUPS = {
    "norm",
    "gdn",
    "sparse_mla_prefill",
    "sparse_mla_decode",
    "mqa_logits",
    "mla_decode",
    "mha_decode",
    "mha_prefill",
    "mhc",
    "ihc",
    "kpool",
    "moe_gemm",
    "moe",
    "gated_mla_gemm",
    "router_gemm",
    "kda",
    "sageattn",
    "activation",
    "bsa",
    "causal_conv1d",
    "conv3d",
    "qsa",
    "hc",
    "ple",
}

XPU_MHA_HEAD_DIMS = (64, 72, 96, 128, 192, 256, 512)
XPU_MHA_PAGE_SIZES = (16, 32, 64, 128, 256, 512, 1024)
XPU_MHA_DTYPES = (
    "bf16",
    "fp8_e5m2",
    "fp8_e4m3",
    "fp4_e2m1",
    "mxfp8_e5m2",
    "mxfp8_e4m3",
    "mxfp4_e2m1",
    "qfp16_kvfp8_e4m3_mmafp16",
    "qfp16_kvmxfp8_e4m3_mmafp16",
    "qbf16_kvfp8_e4m3_mmabf16",
    "qbf16_kvfp8_e5m2_mmabf16",
)
XPU_GENERATED_SAGE_INSTANTIATION_FILES = set()
# QSA attention's HEAD_GROUP_NUM is the exact num_heads_q/num_heads_kv ratio,
# not a rounded-up bucket. Qwen3.8-Flash-Next needs 12 (TP=1 and TP=2) and 6
# (TP=4), and 3 (TP=8 with replicated KV); full-FP8 also supports16.
# Only the Xe3P attention instantiations depend on it.
XPU_QSA_HEAD_GROUP_NUMS = (3, 4, 6, 8, 12, 16)
XPU_GENERATED_QSA_INSTANTIATION_FILES = set()


def parse_xpu_mha_bool_variants(env_name, default_value):
    raw_value = os.getenv(env_name, default_value)
    requested = {
        value.strip().lower()
        for value in re.split(r"[,;\s]+", raw_value)
        if value.strip()
    }

    if not requested or "all" in requested:
        return {False, True}
    if "none" in requested:
        return set()

    normalized = set()
    truthy = {"1", "true", "t", "yes", "y", "on", "paged", "varlen"}
    falsy = {"0", "false", "f", "no", "n", "off", "nonpaged", "nonvarlen"}
    invalid_values = []
    for value in requested:
        if value in truthy:
            normalized.add(True)
        elif value in falsy:
            normalized.add(False)
        else:
            invalid_values.append(value)

    if invalid_values:
        raise ValueError(
            f"Unsupported {env_name} value(s): {', '.join(sorted(invalid_values))}. "
            "Supported values are: true, false, all, none"
        )

    return normalized


def get_xpu_kernel_groups():
    raw_groups = os.getenv("DEEPKLOX_ENABLED_KERNELS", "all")
    requested = {
        group.strip().lower().replace("-", "_")
        for group in re.split(r"[,;\s]+", raw_groups)
        if group.strip()
    }

    if not requested or "all" in requested:
        return set(XPU_KERNEL_GROUPS)
    if "none" in requested:
        return set()

    unknown = requested - XPU_KERNEL_GROUPS
    if unknown:
        raise ValueError(
            "Unsupported DEEPKLOX_ENABLED_KERNELS value(s): "
            f"{', '.join(sorted(unknown))}. Supported values are: "
            f"{', '.join(sorted(XPU_KERNEL_GROUPS | {'all', 'none'}))}"
        )
    return requested


def get_xpu_kernel_macros(enabled_groups):
    return [
        f"-DDEEPKLOX_ENABLED_KERNELS_{group.upper()}=1"
        for group in sorted(enabled_groups)
    ]


def write_build_config_header(filename, macros):
    """Write a stable generated header for one build-configuration domain."""
    output_dir = Path(this_dir) / "build" / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / filename
    definitions = []
    for macro in macros:
        if not macro.startswith("-D"):
            raise ValueError(f"Expected a -D build macro, got: {macro}")
        name_value = macro[2:]
        name, separator, value = name_value.partition("=")
        definitions.append(f"#define {name} {value if separator else '1'}\n")
    content = "// Generated by setup.py. Do not edit.\n#pragma once\n\n" + "".join(
        sorted(definitions)
    )
    # Preserve mtime when this domain's configuration is unchanged so only
    # consumers of a changed config header are invalidated.
    if not output.exists() or output.read_text() != content:
        output.write_text(content)
    return output


def get_xpu_mha_head_dims():
    # default only build kernel for head dim 128 to reduce build time
    raw_head_dims = os.getenv("DEEPKLOX_MHA_HEAD_DIMS", "all")
    requested = {
        value.strip().lower()
        for value in re.split(r"[,;\s]+", raw_head_dims)
        if value.strip()
    }

    if not requested or "all" in requested:
        return set(XPU_MHA_HEAD_DIMS)
    if "none" in requested:
        return set()

    invalid_values = sorted(
        value
        for value in requested
        if not value.isdigit() or int(value) not in XPU_MHA_HEAD_DIMS
    )
    if invalid_values:
        supported_values = [str(head_dim) for head_dim in XPU_MHA_HEAD_DIMS]
        raise ValueError(
            "Unsupported DEEPKLOX_MHA_HEAD_DIMS value(s): "
            f"{', '.join(invalid_values)}. Supported values are: "
            f"{', '.join(supported_values + ['all', 'none'])}"
        )

    return {int(value) for value in requested}


def get_xpu_mha_head_dim_macros(enabled_head_dims):
    return [
        f"-DDEEPKLOX_ENABLED_MHA_HEAD_DIM_{head_dim}=1"
        for head_dim in sorted(enabled_head_dims)
    ]


def get_xpu_mha_dtypes():
    """Selected MHA data formats; None (`all`) builds every format, unfiltered."""
    raw_dtypes = os.getenv("DEEPKLOX_MHA_DTYPES", "all")
    requested = {
        value.strip().lower()
        for value in re.split(r"[,;\s]+", raw_dtypes)
        if value.strip()
    }

    if not requested or "all" in requested:
        return None

    invalid_values = sorted(requested - set(XPU_MHA_DTYPES))
    if invalid_values:
        raise ValueError(
            "Unsupported DEEPKLOX_MHA_DTYPES value(s): "
            f"{', '.join(invalid_values)}. Supported values are: "
            f"{', '.join(XPU_MHA_DTYPES + ('all',))}"
        )

    return requested


def get_xpu_mha_page_sizes():
    raw_page_sizes = os.getenv("DEEPKLOX_MHA_PAGE_SIZES", "all")
    requested = {
        value.strip().lower()
        for value in re.split(r"[,;\s]+", raw_page_sizes)
        if value.strip()
    }

    if not requested or "all" in requested:
        return set(XPU_MHA_PAGE_SIZES)
    if "none" in requested:
        return set()

    invalid_values = sorted(
        value
        for value in requested
        if not value.isdigit() or int(value) not in XPU_MHA_PAGE_SIZES
    )
    if invalid_values:
        supported_values = [str(page_size) for page_size in XPU_MHA_PAGE_SIZES]
        raise ValueError(
            "Unsupported DEEPKLOX_MHA_PAGE_SIZES value(s): "
            f"{', '.join(invalid_values)}. Supported values are: "
            f"{', '.join(supported_values + ['all', 'none'])}"
        )

    return {int(value) for value in requested}


def get_xpu_mha_page_size_macros(enabled_page_sizes):
    return [
        f"-DDEEPKLOX_ENABLED_MHA_PAGE_SIZE_{page_size}=1"
        for page_size in sorted(enabled_page_sizes)
    ]


def get_xpu_mha_varlen_variants():
    return parse_xpu_mha_bool_variants("DEEPKLOX_MHA_VARLEN", "all")


def get_xpu_mha_paged_variants():
    return parse_xpu_mha_bool_variants("DEEPKLOX_MHA_PAGED", "all")


def get_xpu_mha_variant_macros(enabled_varlen_variants, enabled_paged_variants):
    macros = []
    if True in enabled_varlen_variants:
        macros.append("-DDEEPKLOX_ENABLED_MHA_VARLEN=1")
    if False in enabled_varlen_variants:
        macros.append("-DDEEPKLOX_ENABLED_MHA_NONVARLEN=1")
    if True in enabled_paged_variants:
        macros.append("-DDEEPKLOX_ENABLED_MHA_PAGED=1")
    if False in enabled_paged_variants:
        macros.append("-DDEEPKLOX_ENABLED_MHA_NONPAGED=1")
    return macros


@functools.lru_cache(maxsize=None)
def ensure_xpu_sage_instantiations_generated():
    pattern = os.path.join(this_dir, "csrc/sageattn/instantiations/sageattn_*.cpp")
    generator = Path(this_dir) / "csrc/sageattn/generate_sage_kernels.py"
    subprocess.check_call([sys.executable, str(generator)], cwd=this_dir)
    generated_sources = set(glob.glob(pattern))
    XPU_GENERATED_SAGE_INSTANTIATION_FILES.update(generated_sources)
    return tuple(sorted(generated_sources))


@functools.lru_cache(maxsize=None)
def ensure_xpu_sage_v2_instantiations_generated():
    pattern = os.path.join(
        this_dir, "csrc/sageattn/v2/instantiations/sageattn_v2_*.cpp"
    )
    generator = Path(this_dir) / "csrc/sageattn/v2/generate_sage_v2_kernels.py"
    subprocess.check_call([sys.executable, str(generator)], cwd=this_dir)
    generated_sources = set(glob.glob(pattern))
    XPU_GENERATED_SAGE_INSTANTIATION_FILES.update(generated_sources)
    return tuple(sorted(generated_sources))


@functools.lru_cache(maxsize=None)
def ensure_xpu_mla_instantiations_generated():
    """Regenerate the sparse/dense MLA instantiation files before building."""
    generator = Path(this_dir) / "csrc/mla/generate_mla_kernels.py"
    subprocess.check_call([sys.executable, str(generator)], cwd=this_dir)


def get_xpu_qsa_head_group_nums():
    raw_values = os.getenv("DEEPKLOX_QSA_HEAD_GROUP_NUMS", "all")
    requested = {
        value.strip().lower()
        for value in re.split(r"[,;\s]+", raw_values)
        if value.strip()
    }

    if not requested or "all" in requested:
        return set(XPU_QSA_HEAD_GROUP_NUMS)
    if "none" in requested:
        return set()

    invalid_values = sorted(
        value
        for value in requested
        if not value.isdigit() or int(value) not in XPU_QSA_HEAD_GROUP_NUMS
    )
    if invalid_values:
        supported_values = [str(value) for value in XPU_QSA_HEAD_GROUP_NUMS]
        raise ValueError(
            "Unsupported DEEPKLOX_QSA_HEAD_GROUP_NUMS value(s): "
            f"{', '.join(invalid_values)}. Supported values are: "
            f"{', '.join(supported_values + ['all', 'none'])}"
        )

    return {int(value) for value in requested}


def get_xpu_qsa_head_group_num_macros(enabled_head_group_nums):
    return [
        f"-DDEEPKLOX_ENABLED_QSA_HEAD_GROUP_{head_group_num}=1"
        for head_group_num in sorted(enabled_head_group_nums)
    ]


@functools.lru_cache(maxsize=None)
def ensure_xpu_qsa_instantiations_generated():
    pattern = os.path.join(this_dir, "csrc/qsa/instantiations/qsa_*.cpp")
    generator = Path(this_dir) / "csrc/qsa/generate_qsa_kernels.py"
    subprocess.check_call([sys.executable, str(generator)], cwd=this_dir)
    generated_sources = set(glob.glob(pattern))
    XPU_GENERATED_QSA_INSTANTIATION_FILES.update(generated_sources)
    return tuple(sorted(generated_sources))


def get_xpu_qsa_instantiation_sources(enabled_head_group_nums):
    """Select the generated QSA attention instantiations for the build matrix."""
    ensure_xpu_qsa_instantiations_generated()
    filename_pattern = re.compile(
        r"^qsa_(?:sparse_attn|fp8_prefill)_k(?P<head_dim>\d+)_g(?P<head_group>\d+)\.cpp$"
    )

    selected = []
    for source in sorted(glob.glob("csrc/qsa/instantiations/qsa_*.cpp")):
        match = filename_pattern.fullmatch(os.path.basename(source))
        if match is None:
            raise ValueError(f"Unexpected QSA instantiation filename: {source}")
        if int(match.group("head_group")) in enabled_head_group_nums:
            selected.append(source)
    return selected


# Xe3P MoE grouped-GEMM flavors: deepklox's own copy of the sycl-tla MoE
# application layer (csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/, include
# paths rewritten only). Each runner/moe_kernels/*.cpp TU self-registers a
# flavor at static init, so no per-build generation is needed; glob them
# directly. runner/moe_api.cpp is a separate TU compiled alongside them.


def get_xpu_moe_xe3_kernel_sources():
    kernel_dir = Path("csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/runner")
    sources = sorted(glob.glob(os.fspath(kernel_dir / "moe_kernels" / "*.cpp")))
    assert sources, f"no MoE flavor TUs found under {kernel_dir / 'moe_kernels'}"
    sources.append(os.fspath(kernel_dir / "moe_api.cpp"))
    return sources


def get_platform():
    """Returns the platform name as used in wheel filenames."""
    if sys.platform.startswith("linux"):
        return f"linux_{platform.uname().machine}"
    if sys.platform == "darwin":
        mac_version = ".".join(platform.mac_ver()[0].split(".")[:2])
        return f"macosx_{mac_version}_x86_64"
    if sys.platform == "win32":
        return "win_amd64"
    raise ValueError(f"Unsupported platform: {sys.platform}")


def check_if_xpu_home_none(global_option: str) -> None:
    if SYCL_HOME is not None:
        return
    # warn instead of error because user could be downloading prebuilt wheels, so icpx won't be necessary
    # in that case.
    warnings.warn(f"{global_option} was requested, but icpx was not found.")


def rename_cpp_to_sycl(cpp_files):
    for entry in cpp_files:
        dst = os.path.splitext(entry)[0] + ".sycl"
        src_stat = os.stat(entry)
        if os.path.exists(dst):
            dst_stat = os.stat(dst)
            if (
                dst_stat.st_mtime == src_stat.st_mtime
                and dst_stat.st_size == src_stat.st_size
            ):
                continue
        # copy2 keeps the mtime so ninja can skip translation units that did not change
        shutil.copy2(entry, dst)


def remove_sycl_files(sycl_files):
    for entry in sycl_files:
        os.remove(entry)


def remove_generated_sage_instantiation_files(instantiation_files):
    for entry in instantiation_files:
        if os.path.exists(entry):
            os.remove(entry)


DEEPKLOX_CMAKE_FAMILIES = (
    "mha",
    "sparse_attn",
    "sage_attn",
    "linear",
    "moe_gemm",
    "core",
)
DEEPKLOX_ENABLED_CMAKE_FAMILIES = ()
# Non-empty MHA compile tiers ("light", "heavy"), set by write_cmake_source_manifest().
DEEPKLOX_MHA_COMPILE_TIERS = ()


def classify_cmake_family(source):
    """Return the independently device-linked family for one SYCL source."""
    source = source.replace(os.sep, "/")
    if (
        source == "csrc/mha_fwd.cpp"
        or source == "csrc/mla/mla_decode_interface.cpp"
        or source.startswith("csrc/mha/")
        # The block-sparse prefill forks the mha mainloop/kernel and reuses its
        # epilogue and tile scheduler, so it links into the mha family.
        or source.startswith("csrc/sparge/mha/")
        or source.startswith("build/generated/mha/")
        or source.startswith("csrc/mla/dense/instantiations/mla_decode_")
    ):
        return "mha"
    if (
        source == "csrc/sparse_mla_fwd.cpp"
        or source.startswith("csrc/mla/instantiations/sparse_mla_")
        or source == "csrc/mla/xe_3/mla_window_prefill.cpp"
        or source == "csrc/mla/xe_3/sparse_mla_splitkv.cpp"
        or source == "csrc/mla/xe_3/sparse_mla_prefill_v4.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_dsplit.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_hsplit.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_hsplit_narrow.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_hsplit_576.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_hsplit_v32.cpp"
        or source == "csrc/mla/xe_3/flash_mla_bf16_splitk.cpp"
        or source.startswith("csrc/qsa/")
    ):
        return "sparse_attn"
    if source.startswith("csrc/bsa/"):
        return "sparse_attn"
    if source.startswith("csrc/sageattn/"):
        return "sage_attn"
    if source.startswith(("csrc/kda/", "csrc/gdn/", "csrc/causal_conv1d/")):
        return "linear"
    if source.startswith("csrc/grouped_gemm/"):
        return "moe_gemm"
    return "core"


def _repo_relative_source(source):
    path = Path(source)
    if path.is_absolute():
        try:
            return path.relative_to(this_dir).as_posix()
        except ValueError:
            return path.as_posix()
    return source


def write_cmake_source_manifest(sycl_sources, host_sources, compile_macros):
    """Write stable CMake source lists after all generators have run."""
    global DEEPKLOX_ENABLED_CMAKE_FAMILIES, DEEPKLOX_MHA_COMPILE_TIERS
    normalized_sycl = [source.replace(os.sep, "/") for source in sycl_sources]
    normalized_host = [source.replace(os.sep, "/") for source in host_sources]
    all_sources = normalized_sycl + normalized_host
    duplicates = sorted(
        source for source in set(all_sources) if all_sources.count(source) > 1
    )
    if duplicates:
        raise ValueError(
            "DeepKLOX build sources must belong to exactly one compile domain; "
            f"duplicates: {', '.join(duplicates)}"
        )

    missing = [
        source for source in all_sources if not (Path(this_dir) / source).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Generated DeepKLOX source manifest contains missing files: "
            + ", ".join(missing)
        )

    families = {name: [] for name in DEEPKLOX_CMAKE_FAMILIES}
    heavy_families = {name: [] for name in DEEPKLOX_CMAKE_FAMILIES}
    for source in normalized_sycl:
        family = classify_cmake_family(source)
        if _repo_relative_source(source) in DEEPKLOX_HEAVY_COMPILE_SOURCES:
            heavy_families[family].append(source)
        else:
            families[family].append(source)

    # mqa_logits_interface.cpp is intentionally host-only today. Keep that
    # property after its device implementation moves into deepklox_core.
    host_families = {name: [] for name in DEEPKLOX_CMAKE_FAMILIES}
    for source in normalized_host:
        host_families[classify_cmake_family(source)].append(source)
    DEEPKLOX_ENABLED_CMAKE_FAMILIES = tuple(
        family
        for family in DEEPKLOX_CMAKE_FAMILIES
        if families[family] or heavy_families[family] or host_families[family]
    )

    # MHA kernels compile in two job pools by compile memory, before the other families.
    mha_tiers = {"light": [], "heavy": []}
    rest = []
    for source in families["mha"]:
        if source.startswith(("build/generated/mha/", "csrc/mha/")):
            mha_tiers[mha_build_helper.compile_tier(source)].append(source)
        else:
            rest.append(source)
    families["mha"] = rest
    DEEPKLOX_MHA_COMPILE_TIERS = tuple(tier for tier in mha_tiers if mha_tiers[tier])

    definitions = []
    for macro in compile_macros:
        if macro.startswith("-D"):
            definitions.append(macro[2:])

    def emit_list(name, values, key=None):
        lines = [f"set({name}\n"]
        lines.extend(f"  [==[{value}]==]\n" for value in sorted(values, key=key))
        lines.append(")\n")
        return "".join(lines)

    content = ["# Generated by setup.py. Do not edit.\n"]
    for family in DEEPKLOX_CMAKE_FAMILIES:
        cmake_name = family.upper()
        content.append(
            emit_list(f"DEEPKLOX_{cmake_name}_SYCL_SOURCES", families[family])
        )
        content.append(
            emit_list(
                f"DEEPKLOX_{cmake_name}_HEAVY_SYCL_SOURCES", heavy_families[family]
            )
        )
        content.append(
            emit_list(f"DEEPKLOX_{cmake_name}_HOST_SOURCES", host_families[family])
        )
    # An empty list would unset the CMake variable, so only non-empty tiers are listed.
    content.append(emit_list("DEEPKLOX_MHA_COMPILE_TIERS", DEEPKLOX_MHA_COMPILE_TIERS))
    for tier in DEEPKLOX_MHA_COMPILE_TIERS:
        content.append(
            emit_list(
                f"DEEPKLOX_MHA_{tier.upper()}_SOURCES",
                mha_tiers[tier],
                key=mha_build_helper.compile_order,
            )
        )
    content.append(emit_list("DEEPKLOX_COMPILE_DEFINITIONS", sorted(set(definitions))))

    output = Path(this_dir) / "build" / "generated" / "deepklox_sources.cmake"
    output.parent.mkdir(parents=True, exist_ok=True)
    rendered = "".join(content)
    if not output.exists() or output.read_text() != rendered:
        output.write_text(rendered)
    return output


class CMakeExtension(Extension):
    def __init__(self, name, sources):
        super().__init__(name=name, sources=sources)


def ensure_max_jobs():
    if os.environ.get("MAX_JOBS"):
        return int(os.environ["MAX_JOBS"])

    psutil = importlib.import_module("psutil")
    max_num_jobs_cores = min(DEFAULT_MAX_JOBS, max(1, os.cpu_count() or 1))
    free_memory_gb = psutil.virtual_memory().available / (1024**3)
    max_num_jobs_memory = max(1, int(free_memory_gb / 16))
    max_jobs = max(1, min(max_num_jobs_cores, max_num_jobs_memory))
    os.environ["MAX_JOBS"] = str(max_jobs)
    print(
        f"Auto set MAX_JOBS to `{max_jobs}` assuming each compile job may "
        "require about 16GB of memory. If you see memory pressure, please use "
        "a lower `MAX_JOBS=N` value."
    )
    return max_jobs


def get_mha_max_jobs(max_jobs):
    if os.getenv("DEEPKLOX_MHA_MAX_JOBS") is not None:
        return get_positive_int_env("DEEPKLOX_MHA_MAX_JOBS", max_jobs)
    psutil = importlib.import_module("psutil")
    free_memory_gb = psutil.virtual_memory().available / (1024**3)
    mha_jobs = max(
        max_jobs,
        min(
            DEFAULT_MAX_JOBS,
            os.cpu_count() or 1,
            int(free_memory_gb / MHA_COMPILE_GB_PER_JOB),
        ),
    )
    print(
        f"Auto set DEEPKLOX_MHA_MAX_JOBS to `{mha_jobs}` assuming each MHA job may "
        f"require about {MHA_COMPILE_GB_PER_JOB}GB of memory. If you see memory "
        "pressure, please use a lower `DEEPKLOX_MHA_MAX_JOBS=N` value."
    )
    return mha_jobs


def cleanup_generated_build_sources():
    if not IS_XPU:
        return
    remove_sycl_files(glob.glob("csrc/**/*.sycl", recursive=True))
    remove_generated_sage_instantiation_files(XPU_GENERATED_SAGE_INSTANTIATION_FILES)
    mha_build_helper.cleanup_generated_files()


def xpu_validate_and_update_archs(archs):
    # List of allowed architectures
    allowed_archs = ["native", "cri"]

    # Validate if each element in archs is in allowed_archs
    assert all(arch in allowed_archs for arch in archs), (
        f"GPU_ARCHS={';'.join(archs)!r} is not supported: DeepKLOX only builds for "
        f"Xe3P (CRI); allowed values are {allowed_archs}"
    )


def resolve_xpu_archs():
    archs = os.getenv("GPU_ARCHS", "native").split(";")
    xpu_validate_and_update_archs(archs)

    if archs == ["native"]:
        return archs, "cri"

    return archs, ";".join(archs)


def sycl_compiler_uses_legacy_grf_mode():
    compiler_name = "icx" if sys.platform == "win32" else "icpx"
    compiler = shutil.which(compiler_name)
    if compiler is None:
        raise RuntimeError(
            f"Cannot detect the XPU register mode: {compiler_name} is not on PATH. "
            "Initialize the Intel oneAPI compiler environment before building."
        )
    result = subprocess.run(
        [compiler, "-v"],
        text=True,
        capture_output=True,
        check=False,
    )
    output = "\n".join((result.stdout, result.stderr))
    match = re.search(r"Intel\(R\) oneAPI DPC\+\+/C\+\+ Compiler (\d+)\.(\d+)", output)
    if result.returncode or match is None:
        raise RuntimeError(
            f"Cannot determine the XPU compiler version from {compiler}: "
            f"{output.strip()}"
        )
    return (int(match.group(1)), int(match.group(2))) < (2026, 3)


cmdclass = {}
ext_modules = []

resolved_archs = ["native"]
arch_str = None

if IS_XPU:
    configure_sycl_ccache()
    resolved_archs, arch_str = resolve_xpu_archs()

# We keep submodule checks even for source distribution so required headers are included.
# files included in the source distribution, in case the user compiles from source.
if os.path.isdir(".git") and IS_XPU:
    subprocess.run(
        [
            "git",
            "submodule",
            "update",
            "--init",
            os.fspath(submodule_rel_path(sycl_tla_submodule)),
        ],
        check=True,
    )
    if SYCL_TLA_REF:
        subprocess.run(
            ["git", "checkout", SYCL_TLA_REF],
            cwd=submodule_abs_path(sycl_tla_submodule),
            check=True,
        )
elif IS_XPU:
    assert (submodule_abs_path(sycl_tla_submodule) / "include").exists(), (
        f"{submodule_rel_path(sycl_tla_submodule)} is missing, please use source distribution or git clone"
    )

if IS_XPU:
    assert SYCL_HOME is not None, (
        "SYCL_HOME environment variable is not set. Please make sure torch xpu package is installed properly."
    )
    archs = resolved_archs
    print(f"Building for XPU architectures: {archs}")

    enabled_kernel_groups = get_xpu_kernel_groups()
    xpu_kernel_groups = enabled_kernel_groups
    xpu_kernel_macros = get_xpu_kernel_macros(xpu_kernel_groups)
    BSA_ALL = BSA_REQUESTED and "bsa" in xpu_kernel_groups
    xpu_sageattn_macros = []
    if SAGEATTN_V1:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SAGEATTN_V1=1")
    if SAGEATTN_V2:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SAGEATTN_V2=1")
    if SAGEATTN_V3_HYBRID:
        # The hybrid production configuration (branchless exact-bit power-of-two
        # panel scales, all-INT probability producer, packed FP8 P reorder) is
        # compiled unconditionally inside csrc/sageattn/v3_hybrid/, so only the
        # opt-in gate is a build macro. The FA2-path switches the vendored
        # headers rely on (PREFILL, CUTLASS_TEST_FOR_CRI) are defined and
        # undefined locally around the include block in
        # sageattn_v3_hybrid_fwd.cpp: this build has one extension, so a
        # global -D would leak into every other TU (HEAD_DIM even collides
        # with same-named declarations in the mha_xe3 interfaces).
        xpu_sageattn_macros += [
            "-DDEEPKLOX_ENABLED_SAGEATTN_V3_HYBRID=1",
        ]
    if SAGEATTN_V3_PURE:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SAGEATTN_V3=1")
    if SAGEATTN_PHYBRID:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SAGEATTN_PHYBRID=1")
    # Shared MXFP4 Q/K quantizer. Selection is by FORMAT, not by which engine
    # happens to be compiled: every engine that consumes MXFP4 Q/K takes the
    # same bytes, so this TU exists whenever any of them can be reached. Without
    # it a `--sageattn-only=v3-hybrid` build would have no Q/K quantizer binding
    # even though Hybrid consumes exactly those bytes.
    SAGEATTN_MX_QUANT = SAGEATTN_V2 or SAGEATTN_V3_PURE or SAGEATTN_V3_HYBRID
    if SAGEATTN_MX_QUANT:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SAGE_MX_QUANT=1")
    if BSA_ALL:
        xpu_sageattn_macros += [
            "-DDEEPKLOX_ENABLED_BSA_Q64=1",
            "-DDEEPKLOX_ENABLED_BSA_BF16=1",
        ]
        # Umbrella macro for code shared by every member (bsa_device.hpp
        # launch helpers; the flash_api.cpp declarations reachable from any
        # bridge). Bindings and bridge TUs gate on the per-family macros.
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_BSA=1")
        print("Building BSA backends (CRI): Q64, BF16.")
        print("Building optimized BSA64 routing and Sage FP8 quantization.")
    SPARGE_ALL = SPARGE_REQUESTED
    BLOCK_SPARSE_FA = SPARGE_ALL and "mha_prefill" in xpu_kernel_groups
    if SPARGE_ALL:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_SPARGE=1")
        print("Building Sparge router (CRI).")
    if BLOCK_SPARSE_FA:
        xpu_sageattn_macros.append("-DDEEPKLOX_ENABLED_BLOCK_SPARSE_FA=1")
        print("Building block-sparse XE3 MHA prefill (CRI).")
    xpu_mha_head_dims = get_xpu_mha_head_dims()
    xpu_mha_head_dim_macros = get_xpu_mha_head_dim_macros(xpu_mha_head_dims)
    xpu_mha_dtypes = get_xpu_mha_dtypes()
    xpu_mha_page_sizes = get_xpu_mha_page_sizes()
    xpu_mha_page_size_macros = get_xpu_mha_page_size_macros(xpu_mha_page_sizes)
    xpu_mha_varlen_variants = get_xpu_mha_varlen_variants()
    xpu_mha_paged_variants = get_xpu_mha_paged_variants()
    xpu_mha_variant_macros = get_xpu_mha_variant_macros(
        xpu_mha_varlen_variants, xpu_mha_paged_variants
    )
    mha_group_macros = [
        macro
        for macro in xpu_kernel_macros
        if macro.removeprefix("-DDEEPKLOX_ENABLED_KERNELS_").split("=", 1)[0]
        in {"MHA_DECODE", "MHA_PREFILL", "MLA_DECODE"}
    ]
    sparse_mla_group_macros = [
        macro
        for macro in xpu_kernel_macros
        if macro.removeprefix("-DDEEPKLOX_ENABLED_KERNELS_").split("=", 1)[0]
        in {"SPARSE_MLA_DECODE", "SPARSE_MLA_PREFILL"}
    ]
    kda_config_macros = []
    if (
        "kda" in xpu_kernel_groups
        and os.getenv("DEEPKLOX_KDA_DISABLE_FLASHKDA", "0") == "1"
    ):
        kda_config_macros.append("-DDEEPKLOX_KDA_DISABLE_FLASHKDA=1")
    write_build_config_header(
        "deepklox_bindings_config.h",
        xpu_kernel_macros + xpu_sageattn_macros,
    )
    write_build_config_header("deepklox_mha_config.h", mha_group_macros)
    write_build_config_header(
        "deepklox_sparse_mla_dispatch_config.h", sparse_mla_group_macros
    )
    write_build_config_header("deepklox_kda_config.h", kda_config_macros)
    print(f"Building XPU kernel groups: {sorted(xpu_kernel_groups)}")
    print(f"Building XPU MHA head dims: {sorted(xpu_mha_head_dims)}")
    print(
        "Building XPU MHA data formats: "
        f"{'all' if xpu_mha_dtypes is None else sorted(xpu_mha_dtypes)}"
    )
    print(f"Building XPU MHA page sizes: {sorted(xpu_mha_page_sizes)}")
    print(f"Building XPU MHA varlen variants: {sorted(xpu_mha_varlen_variants)}")
    print(f"Building XPU MHA paged variants: {sorted(xpu_mha_paged_variants)}")
    xpu_qsa_head_group_nums = get_xpu_qsa_head_group_nums()
    xpu_qsa_head_group_num_macros = get_xpu_qsa_head_group_num_macros(
        xpu_qsa_head_group_nums
    )
    print(f"Building XPU QSA head group nums: {sorted(xpu_qsa_head_group_nums)}")

    if archs == ["native"]:
        arch_str = "cri"
        print("Building for XE3P/CRI")
    else:
        arch_str = ";".join(archs)

    # override Torch default AOT device list
    os.environ["TORCH_XPU_ARCH_LIST"] = arch_str

    # hack for disable -g option derived from torch cpp extension to reduce binary size
    os.environ["CFLAGS"] = "-O3 -DNDEBUG -g0"
    os.environ["CXXFLAGS"] = "-O3 -DNDEBUG -g0"

    # HACK: The compiler flag -D_GLIBCXX_USE_CXX11_ABI is set to be the same as
    # torch._C._GLIBCXX_USE_CXX11_ABI
    # https://github.com/pytorch/pytorch/blob/8472c24e3b5b60150096486616d98b7bea01500b/torch/utils/cpp_extension.py#L920
    if FORCE_CXX11_ABI:
        torch._C._GLIBCXX_USE_CXX11_ABI = True

    xpu_sparse_mla_prefill_enabled = "sparse_mla_prefill" in xpu_kernel_groups
    xpu_sparse_mla_decode_enabled = "sparse_mla_decode" in xpu_kernel_groups
    # SplitKV owns separate packed-gather/attention/reduction instantiations and
    # can coexist with either non-split implementation selected by the header.
    xpu_sparse_mla_decode_splitkv_enabled = xpu_sparse_mla_decode_enabled
    xpu_mqa_logits_enabled = "mqa_logits" in xpu_kernel_groups
    xpu_mla_decode_enabled = "mla_decode" in xpu_kernel_groups
    xpu_mha_decode_enabled = "mha_decode" in xpu_kernel_groups
    xpu_mha_prefill_enabled = "mha_prefill" in xpu_kernel_groups
    xpu_mhc_enabled = "mhc" in xpu_kernel_groups
    xpu_ihc_enabled = "ihc" in xpu_kernel_groups
    xpu_kpool_enabled = "kpool" in xpu_kernel_groups
    xpu_moe_gemm_enabled = "moe_gemm" in xpu_kernel_groups
    xpu_gated_mla_gemm_enabled = "gated_mla_gemm" in xpu_kernel_groups
    xpu_router_gemm_enabled = "router_gemm" in xpu_kernel_groups
    xpu_moe_enabled = "moe" in xpu_kernel_groups
    xpu_activation_enabled = "activation" in xpu_kernel_groups
    xpu_causal_conv1d_enabled = "causal_conv1d" in xpu_kernel_groups
    xpu_conv3d_enabled = "conv3d" in xpu_kernel_groups
    xpu_sageattn_enabled = "sageattn" in xpu_kernel_groups
    xpu_kda_enabled = "kda" in xpu_kernel_groups
    xpu_gdn_enabled = "gdn" in xpu_kernel_groups
    xpu_norm_enabled = "norm" in xpu_kernel_groups
    xpu_qsa_enabled = "qsa" in xpu_kernel_groups
    xpu_hc_enabled = "hc" in xpu_kernel_groups
    xpu_ple_enabled = "ple" in xpu_kernel_groups

    interface_sources = []
    instantiation_sources = []

    if xpu_norm_enabled:
        interface_sources += [
            "csrc/norm/grouped_gemma_rmsnorm.cpp",
            "csrc/norm/add_rms_norm_dynamic_quant_kernel.cpp",
            "csrc/norm/fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert.cpp",
            "csrc/norm/head_rms_norm_kernel.cpp",
            "csrc/norm/head_rms_norm_dynamic_quant_kernel.cpp",
            "csrc/norm/fused_norm_rope_quant.cpp",
            "csrc/norm/fused_add_layer_norm_quant.cpp",
            "csrc/norm/add_rms_norm_mxfp4_quant.cpp",
            "csrc/norm/qk_rms_norm_kernel.cpp",
        ]

    if (
        xpu_sparse_mla_prefill_enabled
        or xpu_sparse_mla_decode_enabled
        or xpu_mla_decode_enabled
    ):
        ensure_xpu_mla_instantiations_generated()

    if xpu_sparse_mla_prefill_enabled:
        instantiation_sources += [
            "csrc/mla/instantiations/sparse_mla_prefill_fwd_k512.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_fwd_topklen_k512.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_fwd_k576.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_fwd_topklen_k576.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41_mxfp4.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_raw512.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_bf16.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_fp8_v32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_bf16_576.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41_mxfp4_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_raw512_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_bf16_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_fp8_v32_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_bf16_576_h32.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41_h16.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_v41_mxfp4_h16.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_raw512_h16.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_bf16_h16.cpp",
            "csrc/mla/instantiations/sparse_mla_prefill_v4_fp8_v32_h16.cpp",
            "csrc/mla/xe_3/sparse_mla_prefill_v4.cpp",
            "csrc/mla/xe_3/mla_window_prefill.cpp",
        ]
    if xpu_sparse_mla_decode_enabled:
        instantiation_sources += [
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_k512_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_topklen_k512_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_k576_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_topklen_k576_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_k512_v41_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_topklen_k512_v41_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_k512_v32_no_rope_raw_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fwd_topklen_k512_v32_no_rope_raw_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k576_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k576_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_v41_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_v41_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_v32_no_rope_raw_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_k512_v32_no_rope_raw_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k576_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k576_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_v41_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_v41_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_v32_no_rope_raw_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_fused_topklen_k512_v32_no_rope_raw_npow2_qbf16.cpp",
        ]

    if xpu_sparse_mla_decode_splitkv_enabled:
        instantiation_sources += [
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_k512_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_topklen_k512_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_k576_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_topklen_k576_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_k512_v41_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_topklen_k512_v41_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_k512_v32_no_rope_raw_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_topklen_k512_v32_no_rope_raw_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k576_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k576_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_v41_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_v41_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_v32_no_rope_raw_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_k512_v32_no_rope_raw_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k576_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k576_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_v41_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_v41_npow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_v32_no_rope_raw_pow2_qbf16.cpp",
            "csrc/mla/instantiations/sparse_mla_decode_fp8_splitkv_fused_topklen_k512_v32_no_rope_raw_npow2_qbf16.cpp",
        ]
    if xpu_sparse_mla_prefill_enabled or xpu_sparse_mla_decode_enabled:
        instantiation_sources += [
            "csrc/mla/xe_3/sparse_mla_splitkv.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_dsplit.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_hsplit.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_hsplit_narrow.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_hsplit_576.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_hsplit_v32.cpp",
            "csrc/mla/xe_3/flash_mla_bf16_splitk.cpp",
        ]

    if xpu_sparse_mla_prefill_enabled or xpu_sparse_mla_decode_enabled:
        interface_sources += [
            "csrc/sparse_mla_fwd.cpp",
        ]

    if xpu_mla_decode_enabled:
        interface_sources += [
            "csrc/mla/mla_decode_interface.cpp",
        ]
        instantiation_sources += [
            "csrc/mla/dense/instantiations/mla_decode_k576_varlen_splitkv_qbf16_kvbf16.cpp",
            "csrc/mla/dense/instantiations/mla_decode_k576_varlen_qbf16_kvbf16.cpp",
            "csrc/mla/dense/instantiations/mla_decode_k512_varlen_splitkv_qbf16_kvbf16.cpp",
            "csrc/mla/dense/instantiations/mla_decode_k512_varlen_qbf16_kvbf16.cpp",
        ]

    # MHA is Xe3P only (see csrc/mha/xe_3/tools/mha_build_helper.py)
    xe3_mha_interfaces, xe3_mha_instantiations = mha_build_helper.get_sources(
        xpu_mha_prefill_enabled,
        xpu_mha_decode_enabled,
        xpu_mha_head_dims,
        xpu_mha_page_sizes,
        xpu_mha_varlen_variants,
        xpu_mha_paged_variants,
        xpu_mha_dtypes,
    )
    interface_sources += xe3_mha_interfaces
    instantiation_sources += xe3_mha_instantiations

    if xpu_mha_prefill_enabled or xpu_mha_decode_enabled or xpu_mla_decode_enabled:
        interface_sources += ["csrc/mha_fwd.cpp"]

    if xpu_mqa_logits_enabled:
        interface_sources += [
            "csrc/mqa_logits/xe_3/mqa_logits_fp8.cpp",
            "csrc/mqa_logits/xe_3/mqa_logits_fp4.cpp",
            "csrc/mqa_logits/xe_3/sparse_mqa_logits.cpp",
        ]

    if xpu_mhc_enabled:
        interface_sources += [
            "csrc/mhc/mhc_pre.cpp",
            "csrc/mhc/mhc_pre_delayed.cpp",
            "csrc/mhc/mhc_post.cpp",
            "csrc/mhc/hc_head_fused.cpp",
            "csrc/mhc/mhc_fused_post_pre.cpp",
            "csrc/mhc/mhc_fused_post_pre_delayed.cpp",
        ]

    if xpu_ihc_enabled:
        interface_sources += [
            "csrc/ihc/ihc_pre.cpp",
            "csrc/ihc/ihc_post.cpp",
            "csrc/ihc/ihc_head.cpp",
            "csrc/ihc/ihc_fused_post_pre.cpp",
        ]

    if xpu_kpool_enabled:
        interface_sources += [
            "csrc/kpool/kpool_fwht_quant.cpp",
            "csrc/kpool/kpool_compress_write.cpp",
            "csrc/kpool/kpool_seed_tail.cpp",
            "csrc/kpool/kpool_decode_update.cpp",
            "csrc/kpool/kpool_expand_tail.cpp",
        ]

    if xpu_moe_gemm_enabled:
        # grouped_gemm.cpp is the platform-neutral torch entry point
        # (argument checks only); it dispatches to the Xe3p backend,
        # grouped_gemm_xe3.cpp, deepklox's own copy of the sycl-tla MoE
        # application layer (csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/).

        # grouped_gemm_xe3.cpp maps the operands to a dtype tag and picks a
        # flavor with the shared host selector (deepklox::moe::select_flavor),
        # on shape scalars only: the token counts stay on the device (no
        # count read-back) unless the caller passes a uniform_m hint. Expert
        # weights arrive prepacked (deepklox.prepack_moe_weights_xe3, the
        # layout the kernel reads since sycl-tla #1405). The kernels come
        # from the copied runner/moe_kernels/*.cpp flavor TUs.
        interface_sources += [
            "csrc/grouped_gemm/grouped_gemm.cpp",
            "csrc/grouped_gemm/xe_3/grouped_gemm_xe3.cpp",
        ]
        instantiation_sources += get_xpu_moe_xe3_kernel_sources()
        # mxfp4 down kernels.
        instantiation_sources += [
            "csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/runner/greedy_mxfp4_w2.cpp",
            "csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/runner/greedy_mxfp4_aligned.cpp",
            "csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/runner/greedy_mxfp4_w2_prefill.cpp",
            "csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/runner/greedy_mxfp4_decode.cpp",
            "csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm/mxfp4_down/mxfp4_down.cpp",
        ]

    if xpu_gated_mla_gemm_enabled:
        interface_sources += [
            "csrc/gated_mla/gated_mla_gemm.cpp",
        ]

    if xpu_kda_enabled:
        interface_sources += [
            "csrc/kda/kda_interface.cpp",
            "csrc/kda/kda_optimized.cpp",
            "csrc/kda/kda_mtp.cpp",
            "csrc/kda/kda_short_prefill.cpp",
        ]
        interface_sources += [
            "csrc/kda/xe_3/flash_kda_xe3.cpp",
        ]

    if xpu_router_gemm_enabled:
        interface_sources += [
            "csrc/router_gemm/router_gemm.cpp",
        ]

    if xpu_activation_enabled:
        interface_sources += [
            "csrc/activation/swiglu_dynamic_quant.cpp",
        ]
        interface_sources += [
            "csrc/scale_dynamic_quant/scale_dynamic_quant.cpp",
        ]

    if xpu_causal_conv1d_enabled:
        # Wraps the sycl-tla causal_conv1d application.
        interface_sources += [
            "csrc/causal_conv1d/causal_conv1d_xe3.cpp",
        ]

    if xpu_causal_conv1d_enabled or xpu_gdn_enabled:
        # The causal_conv1d forward instances, shared by the causal_conv1d and
        # gdn adapters. One kernel instance per file, so no single compile job
        # exceeds the per-job memory budget.
        instantiation_sources += [
            "csrc/causal_conv1d/instances/fwd_state_bf16.cpp",
            "csrc/causal_conv1d/instances/fwd_state_f32_aligned.cpp",
            "csrc/causal_conv1d/instances/fwd_state_f32_unaligned.cpp",
        ]
        if xpu_gdn_enabled:
            # Gate-copy variants, called only by the GDN conv route.
            instantiation_sources += [
                "csrc/causal_conv1d/instances/fwd_gates_bf16.cpp",
                "csrc/causal_conv1d/instances/fwd_gates_f32.cpp",
            ]

    if xpu_conv3d_enabled:
        # BF16 conv3d (implicit GEMM): channels-last (all configs in one instance file), channels-first.
        interface_sources += [
            "csrc/conv3d/conv3d_xe3.cpp",
        ]
        instantiation_sources += [
            "csrc/conv3d/instances/conv3d_cl.cpp",
            "csrc/conv3d/instances/conv3d_cf_mt96.cpp",
        ]

    if xpu_moe_enabled:
        interface_sources += [
            "csrc/moe_scatter_dynamic_quant/moe_scatter_dynamic_quant.cpp",
        ]
        interface_sources += [
            "csrc/grouped_gemm/xe_3/moe_permute_xe3.cpp",
        ]
        interface_sources += [
            "csrc/moe_softmax_topk/moe_softmax_topk.cpp",
        ]
        interface_sources += [
            "csrc/megamoe/megamoe.cpp",
            "csrc/megamoe/megamoe_mx8.cpp",
            "csrc/megamoe/megamoe_pair.cpp",
            "csrc/megamoe/megamoe_routed_mx8.cpp",
            "csrc/megamoe/megamoe_one.cpp",
            "csrc/megamoe/megamoe_sigmoid.cpp",
            "csrc/megamoe/megamoe_sqrtsoftplus.cpp",
            "csrc/megamoe/megamoe_softmax256.cpp",
            "csrc/megamoe/megamoe_sigmoid_mx8.cpp",
            "csrc/megamoe/small/megamoe_small.cpp",
            "csrc/megamoe/small/megamoe_small_ids.cpp",
            "csrc/megamoe/megamoe_w16.cpp",
        ]

    if xpu_sageattn_enabled:
        if (
            not SAGEATTN_V1
            and not SAGEATTN_V2
            and not SAGEATTN_V3_HYBRID
            and not SAGEATTN_V3_PURE
            and not SAGEATTN_PHYBRID
        ):
            raise ValueError(
                "sageattn was enabled but DEEPKLOX_SAGEATTN_V1, "
                "DEEPKLOX_SAGEATTN_V2, "
                "DEEPKLOX_SAGEATTN_V3_HYBRID, DEEPKLOX_SAGEATTN_V3 and "
                "DEEPKLOX_SAGEATTN_PHYBRID are all 0; nothing to build."
            )
        if SAGEATTN_V1:
            interface_sources += [
                "csrc/sageattn/sageattn_fwd.cpp",
            ]
            instantiation_sources += list(ensure_xpu_sage_instantiations_generated())
        if SAGEATTN_V2:
            interface_sources += [
                "csrc/sageattn/v2/sageattn_v2_fwd.cpp",
            ]
            instantiation_sources += list(ensure_xpu_sage_v2_instantiations_generated())
        if SAGEATTN_V3_HYBRID:
            # Self-contained: the vendored mainloop, kernel, and device
            # quant/pad/crop headers are pulled in by the bridge TU.
            interface_sources += [
                "csrc/sageattn/v3_hybrid/sageattn_v3_hybrid_fwd.cpp",
            ]
        if SAGEATTN_V3_PURE:
            interface_sources += [
                "csrc/sageattn/v3_pure/sageattn_v3_pure_fwd.cpp",
                "csrc/sageattn/v3_pure/sageattn_v3_tqk_fold.cpp",
                "csrc/sageattn/v3_pure/sageattn_v3_tqk_fold_guard.cpp",
            ]
        if SAGEATTN_PHYBRID:
            interface_sources += [
                "csrc/sageattn/xe_3_phhybrid/phhybrid_fwd.cpp",
            ]
        if SAGEATTN_MX_QUANT:
            # Shared MXFP4 Q/K quantizer (see the macro block above). Its own
            # TU so the binding exists for every MX engine, not just the one
            # whose source happens to hold the helper.
            interface_sources += [
                "csrc/sageattn/sageattn_mx_qk_quant.cpp",
            ]

    if xpu_gdn_enabled:
        interface_sources += [
            "csrc/gdn/gdn_prefill.cpp",
            "csrc/gdn/gdn_decode.cpp",
            "csrc/gdn/gdn_verify.cpp",
            "csrc/gdn/common/gdn_aux.cpp",
            "csrc/gdn/common/gdn_conv.cpp",
        ]
        # Thin adapters over the sycl-tla GDN kernels.
        interface_sources += [
            "csrc/gdn/xe_3/gdn_prefill_xe3.cpp",
            # Own TU so the SmallBatch Stage-2 checkpoint instances compile in
            # a separate IGC device module from the plain v2 prefill kernels.
            "csrc/gdn/xe_3/gdn_prefill_smallbatch_ckpt_xe3.cpp",
            "csrc/gdn/xe_3/gdn_prefill_single_launch_xe3.cpp",
            # Not merged into the plain unit (checkpoint, bf16-row checkpoint,
            # kL1 instances): IGC compiles a TU's kernels as one module, and
            # beside these the plain bf16 single-launch kernels compile to
            # different code.
            "csrc/gdn/xe_3/gdn_prefill_single_launch_checkpoint_xe3.cpp",
            "csrc/gdn/xe_3/gdn_prefill_single_launch_bf16_rows_xe3.cpp",
            "csrc/gdn/xe_3/gdn_prefill_single_launch_l1_xe3.cpp",
            # Its own unit for the same reason: the conv-in-single-launch
            # instances.
            "csrc/gdn/xe_3/gdn_prefill_single_launch_conv_xe3.cpp",
            "csrc/gdn/xe_3/gdn_prefill_single_launch_flags_xe3.cpp",
            "csrc/gdn/xe_3/gdn_decode_xe3.cpp",
            "csrc/gdn/xe_3/gdn_verify_xe3.cpp",
            "csrc/gdn/xe_3/gdn_conv_xe3.cpp",
        ]
        # Kernel instances of the adapters above, one or two per file, so no
        # single compile job exceeds the per-job memory budget.
        instantiation_sources += [
            "csrc/gdn/xe_3/instances/gdn_cgdr_state_bf16.cpp",
            "csrc/gdn/xe_3/instances/gdn_cgdr_state_f32.cpp",
            "csrc/gdn/xe_3/instances/gdn_with_conv_state_bf16_conv_bf16.cpp",
            "csrc/gdn/xe_3/instances/gdn_with_conv_state_bf16_conv_f32.cpp",
            "csrc/gdn/xe_3/instances/gdn_with_conv_state_f32_conv_bf16.cpp",
            "csrc/gdn/xe_3/instances/gdn_with_conv_state_f32_conv_f32.cpp",
            "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_bf16.cpp",
            "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_f32.cpp",
            "csrc/gdn/xe_3/instances/gdn_chunk_conv_state_f32_blocked.cpp",
            "csrc/gdn/xe_3/instances/gdn_conv_mtp_state_bf16.cpp",
            "csrc/gdn/xe_3/instances/gdn_conv_mtp_state_f32.cpp",
        ]

    # BSA is a standalone backend family (not gated by the sageattn kernel
    # group; family flags at the top of this file). Self-contained like the
    # hybrid family: the vendored mainloop, kernel, and scheduler headers plus
    # the quant/pad/pool device helpers are pulled in by the bridge TUs - the
    # BF16 bridge shares the bsa64 header tree with Q64, mirroring how the
    # source example instantiates one kernel path per element type.
    if BSA_ALL:
        interface_sources += [
            "csrc/bsa/bsa_fp8_q64_fwd.cpp",
            "csrc/bsa/bsa_bf16_q128_fwd.cpp",
        ]
    if SPARGE_ALL:
        interface_sources += ["csrc/sparge/sparge_router.cpp"]
    if BLOCK_SPARSE_FA:
        interface_sources += ["csrc/sparge/mha/mha_xe3_prefill_block_sparse.cpp"]

    if xpu_qsa_enabled:
        interface_sources += [
            "csrc/qsa/qsa_prepare.cpp",
            "csrc/qsa/qsa_sparse_attn_interface.cpp",
            "csrc/qsa/qsa_mqa_paged_interface.cpp",
        ]
        interface_sources += [
            "csrc/qsa/qsa_merge.cpp",
            "csrc/qsa/qsa_fp8_interface.cpp",
            "csrc/qsa/qsa_mqa_paged_fp8_interface.cpp",
        ]
        instantiation_sources += get_xpu_qsa_instantiation_sources(
            xpu_qsa_head_group_nums
        )

    if xpu_hc_enabled:
        interface_sources += [
            "csrc/hc/hc_ops.cpp",
            "csrc/hc/hc_combine_down.cpp",
            "csrc/hc/hc_up_gate_mix.cpp",
        ]
    if xpu_ple_enabled:
        interface_sources += ["csrc/ple/ple_gate.cpp"]

    sycl_sources = interface_sources + instantiation_sources
    host_sources = []
    if xpu_mqa_logits_enabled:
        host_sources.append("csrc/mqa_logits/mqa_logits_interface.cpp")

    sycl_tla_compile_flags = [
        "-DCUTLASS_ENABLE_SYCL",
        "-DCUTLASS_ENABLE_HEADERS_ONLY",
        "-DCUTLASS_VERSIONS_GENERATED",
        "-ftemplate-backtrace-limit=0",
        "-fdiagnostics-color=always",
    ]

    # SyclExtension already adds its compile target list. Adding spir64_gen
    # here again produces -Woffload-target on every translation unit.
    sycl_compile_flags = ["-fno-sycl-instrument-device-code"]
    dlink_only_flags = [
        # Device linking emits host registration code inside the shared
        # extension too; compile it as PIC to avoid DT_TEXTREL relocations.
        "-fsycl-targets=spir64_gen",
        "-fno-sycl-instrument-device-code",
        "-fPIC",
        "-Xspirv-translator",
        "-spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate,+SPV_KHR_bfloat16,+SPV_INTEL_float4,+SPV_INTEL_sigmoid",
    ]

    sycl_tla_compile_flags += [
        "-D__SYCL_TARGET_INTEL_GPU_CRI__=1",
        "-DSYCL_TARGET_INTEL_GPU_CRI=1",
        "-DSYCL_INTEL_TARGET=35",
        "-DXPU_ENABLED_XE3P=1",
    ]
    # A/B switch for the kernel launch path in csrc/sycl_launch.h; unset
    # follows the compiler's enqueue-functions support.
    use_enqueue_functions = os.environ.get("DEEPKLOX_USE_ENQUEUE_FUNCTIONS", "")
    if use_enqueue_functions:
        if use_enqueue_functions not in ("0", "1"):
            raise ValueError(
                "DEEPKLOX_USE_ENQUEUE_FUNCTIONS must be 0 or 1, got: "
                f"{use_enqueue_functions}"
            )
        sycl_tla_compile_flags.append(
            f"-DDEEPKLOX_USE_ENQUEUE_FUNCTIONS={use_enqueue_functions}"
        )
    compiler_options = "-cl-intel-512-GRF-per-thread"

    dlink_only_flags += [
        f"-fsycl-max-parallel-link-jobs={LINK_JOBS}",
    ]
    if BUILD_BACKEND == "legacy" and sycl_compiler_uses_legacy_grf_mode():
        dlink_only_flags.append(f"-Xs '-internal_options {compiler_options}'")
    print(f"Using up to {LINK_JOBS} parallel SYCL device-link jobs.")

    # Prints per-kernel GRF allocation and register spill counts at device-link time.
    if os.environ.get("XPU_PRINT_GRF_USAGE", "0") == "1":
        dlink_only_flags.append("-Xs '-options -cl-intel-print-grf-usage'")

    common_compile_macros = (
        sycl_tla_compile_flags
        + xpu_mha_head_dim_macros
        + xpu_mha_page_size_macros
        + xpu_mha_variant_macros
        + xpu_qsa_head_group_num_macros
    )
    legacy_include_dirs = [
        Path(this_dir) / "build" / "generated",
        Path(this_dir) / "csrc",
        Path(this_dir) / "csrc" / "gdn",
        Path(this_dir) / "csrc" / "gdn" / "common",
        Path(this_dir) / "csrc" / "gdn" / "xe_3",
        Path(this_dir) / "csrc" / "mha" / "xe_3",
        submodule_abs_path(sycl_tla_submodule) / "include",
        submodule_abs_path(sycl_tla_submodule) / "tools" / "util" / "include",
        submodule_abs_path(sycl_tla_submodule) / "applications",
    ]
    legacy_include_dirs += [
        submodule_abs_path(sycl_tla_submodule) / "examples",
        submodule_abs_path(sycl_tla_submodule) / "examples" / "common",
    ]

    if BUILD_BACKEND == "cmake":
        source_manifest = write_cmake_source_manifest(
            sycl_sources, host_sources, common_compile_macros
        )
        ext_modules.append(
            CMakeExtension(
                BINARY_NAME,
                sources=[
                    "CMakeLists.txt",
                    "csrc/torch_bindings.cpp",
                    *sycl_sources,
                    *host_sources,
                ],
            )
        )
        print(f"Using CMake split-library build manifest: {source_manifest}")
    else:
        rename_cpp_to_sycl(sycl_sources)
        renamed_sources = [
            "csrc/flash_api.cpp",
            "csrc/torch_bindings.cpp",
            *host_sources,
        ]
        renamed_sources += [os.path.splitext(src)[0] + ".sycl" for src in sycl_sources]

        # Common to every extension; restored after each build_extension().
        _SYCL_DLINK_FLAGS += dlink_only_flags
        if IGC_VECTOR_ALIAS_BB_THRESHOLD:
            EXTENSION_DLINK_FLAGS.setdefault(BINARY_NAME, []).append(
                igc_vector_alias_flag(IGC_VECTOR_ALIAS_BB_THRESHOLD)
            )

        ext_modules.append(
            SyclExtension(
                name=BINARY_NAME,
                sources=renamed_sources,
                extra_compile_args={
                    "cxx": ["-O3"] + common_compile_macros,
                    "sycl": ["-O3", "-DNDEBUG"]
                    + sycl_tla_compile_flags
                    + sycl_compile_flags
                    + xpu_mha_head_dim_macros
                    + xpu_mha_page_size_macros
                    + xpu_mha_variant_macros
                    + xpu_qsa_head_group_num_macros,
                },
                include_dirs=legacy_include_dirs,
            )
        )


# Starting point for the .devN counter in package versions.
DEV_BASE_COMMIT = "ab7c46c1fd1e99d5f3e71c36efc540b23db0d371"


def get_package_version():
    root = Path(this_dir)
    with open(root / "deepklox" / "__init__.py", "r") as f:
        version_match = re.search(r"^__version__\s*=\s*(.*)$", f.read(), re.MULTILINE)
    public_version = ast.literal_eval(version_match.group(1))
    if os.getenv("DEEPKLOX_RELEASE_BUILD") == "1":
        return str(public_version)
    # Preserve sdist metadata without picking up an enclosing Git repository.
    # exists() also accepts the .git file used by worktrees.
    if not (root / ".git").exists():
        pkg_info = root / "PKG-INFO"
        if pkg_info.is_file():
            match = re.search(
                r"^Version: (.+)$", pkg_info.read_text(encoding="utf-8"), re.MULTILINE
            )
            if match:
                return match.group(1).strip()
        return str(public_version)

    git = functools.partial(
        subprocess.check_output, cwd=root, stderr=subprocess.DEVNULL, text=True
    )
    try:
        commit = git(["git", "rev-parse", "--short=7", "HEAD"]).strip()
        # Commits since DEV_BASE_COMMIT make wheels sort chronologically, like setuptools_scm's .devN.
        distance = git(
            ["git", "rev-list", "--count", f"{DEV_BASE_COMMIT}..HEAD"]
        ).strip()
        dirty = git(
            [
                "git",
                "status",
                "--porcelain",
                "--untracked-files=no",
                "--ignore-submodules=untracked",
            ]
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        warnings.warn("Cannot determine Git version; using the base package version")
        return str(public_version)

    suffix = datetime.now(timezone.utc).strftime(".d%Y%m%d") if dirty else ""
    return f"{public_version}.dev{distance}+g{commit}{suffix}"


def parse_sycl_depfile(depfile, build_temp):
    """Return dependencies from a compiler-generated Makefile depfile."""
    try:
        contents = Path(depfile).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return None

    # GCC-style depfiles fold long dependency lists with backslash-newline.
    contents = re.sub(r"\\\r?\n", " ", contents)
    _, separator, dependency_text = contents.partition(":")
    if not separator:
        return None

    lexer = shlex.shlex(dependency_text, posix=True)
    lexer.whitespace_split = True
    lexer.commenters = ""
    try:
        dependency_names = list(lexer)
    except ValueError:
        return None
    if not dependency_names:
        return None

    build_root = Path(build_temp).resolve()
    dependencies = []
    for name in dependency_names:
        # Make escapes a literal '$' as '$$'. shlex handles backslash-escaped
        # whitespace and punctuation, which are the other common depfile cases.
        dependency = Path(name.replace("$$", "$"))
        if not dependency.is_absolute():
            dependency = build_root / dependency
        dependencies.append(dependency.resolve())
    return dependencies


def invalidate_stale_sycl_objects(build_temp):
    """Remove SYCL objects whose untracked depfiles show newer dependencies.

    PyTorch's legacy Ninja SYCL rule does not declare ``depfile``/``deps``.
    The DeepKLOX icpx launcher still emits ``<object>.d`` for ccache depend
    mode, so consume those files here before Ninja decides which objects are
    up to date. This preserves source-level incremental builds while making
    header changes rebuild every affected explicit-instantiation translation
    unit.
    """
    build_root = Path(build_temp)
    if not build_root.is_dir():
        return

    invalidated = []
    for depfile in sorted(build_root.rglob("*.o.d")):
        object_file = depfile.with_suffix("")
        if not object_file.is_file():
            continue

        dependencies = parse_sycl_depfile(depfile, build_root)
        reason = None
        if dependencies is None:
            reason = "unreadable depfile"
        else:
            object_mtime = object_file.stat().st_mtime_ns
            for dependency in dependencies:
                try:
                    dependency_mtime = dependency.stat().st_mtime_ns
                except OSError:
                    # Generated .sycl copies are removed after every build.
                    # Only sources enabled for the current extension are
                    # recreated before this scan; absent copies therefore
                    # belong to inactive kernel groups and their cached
                    # objects must not be invalidated. A currently enabled
                    # source is present and still participates in the mtime
                    # check below. Missing real headers remain stale.
                    if dependency.suffix == ".sycl":
                        continue
                    reason = f"missing dependency {dependency}"
                    break
                if dependency_mtime > object_mtime:
                    reason = f"newer dependency {dependency}"
                    break

        if reason is None:
            continue
        object_file.unlink()
        depfile.unlink(missing_ok=True)
        invalidated.append((object_file, reason))

    if invalidated:
        print(
            f"Invalidated {len(invalidated)} stale SYCL object(s) before "
            "the Ninja build:"
        )
        for object_file, reason in invalidated:
            print(f"  {object_file}: {reason}")


class NinjaBuildExtension(BuildExtension):
    def __init__(self, *args, **kwargs) -> None:
        ensure_max_jobs()
        super().__init__(*args, **kwargs)

    def build_extension(self, ext):
        invalidate_stale_sycl_objects(self.build_temp)
        # torch builds every extension with the same module-level device-link
        # list and appends its "-device" flag to it in place on each build, so
        # snapshot it, add this extension's own flags, and restore it afterwards.
        # Not safe with a parallel `build_ext -j`, which setup.py does not use.
        saved = list(_SYCL_DLINK_FLAGS)
        _SYCL_DLINK_FLAGS.extend(EXTENSION_DLINK_FLAGS.get(ext.name, []))
        try:
            super().build_extension(ext)
        finally:
            _SYCL_DLINK_FLAGS[:] = saved

    def run(self):
        try:
            super().run()
        finally:
            cleanup_generated_build_sources()
            ccache = shutil.which("ccache")
            stats_log = os.environ.get("CCACHE_STATSLOG")
            if ccache and stats_log and Path(stats_log).is_file():
                print("ccache statistics for this build:", flush=True)
                subprocess.run([ccache, "--show-log-stats"], check=False)


def check_dispatcher_loader(package_dir, *, clean_build=False):
    # Python imports a native extension before the dispatcher loader _C.py.
    for pattern in ("_C.so", "_C.*.so"):
        for stale in package_dir.glob(pattern):
            if not clean_build:
                raise RuntimeError(
                    f"Remove {stale}; it shadows the dispatcher loader _C.py"
                )
            stale.unlink()


class CMakeBuildExtension(build_ext):
    _built = False

    def get_ext_filename(self, fullname):
        if fullname == BINARY_NAME:
            return os.path.join("deepklox", "libdeepklox_ops.so")
        if fullname == BINARY_NAME.rsplit(".", 1)[-1]:
            return "libdeepklox_ops.so"
        return super().get_ext_filename(fullname)

    def build_extension(self, ext):
        if CMakeBuildExtension._built:
            return
        max_jobs = ensure_max_jobs()
        heavy_compile_jobs = (
            0
            if max_jobs == 1
            else min(
                max_jobs,
                get_positive_int_env("DEEPKLOX_HEAVY_JOBS", DEFAULT_HEAVY_JOBS),
            )
        )
        requested_parallel_links = get_positive_int_env("DEEPKLOX_PARALLEL_LINKS", 2)
        enabled_family_count = len(DEEPKLOX_ENABLED_CMAKE_FAMILIES)
        if enabled_family_count == 0:
            raise RuntimeError("CMake DeepKLOX build has no enabled kernel families")
        parallel_links = min(requested_parallel_links, enabled_family_count, LINK_JOBS)
        per_link_jobs = max(1, LINK_JOBS // parallel_links)
        output_dir = Path(self.get_ext_fullpath(ext.name)).parent.absolute()
        output_dir.mkdir(parents=True, exist_ok=True)
        source_dir = (Path(this_dir) / "deepklox").resolve()
        check_dispatcher_loader(
            output_dir, clean_build=output_dir.resolve() != source_dir
        )
        for family in DEEPKLOX_CMAKE_FAMILIES:
            if family not in DEEPKLOX_ENABLED_CMAKE_FAMILIES:
                (output_dir / f"libdeepklox_{family}.so").unlink(missing_ok=True)
        cmake_build_dir = Path(self.build_temp).absolute() / "cmake"
        cmake_build_dir.mkdir(parents=True, exist_ok=True)

        torch_root = Path(torch.__file__).parent
        torch_lib_dir = torch_root / "lib"
        torch_include_dirs = torch.utils.cpp_extension.include_paths(device_type="xpu")
        library_dirs = torch.utils.cpp_extension.library_paths(device_type="xpu")
        compiler = shutil.which("icpx")
        if compiler is None:
            raise RuntimeError("CMake DeepKLOX build requires icpx in PATH")
        use_legacy_grf_mode = sycl_compiler_uses_legacy_grf_mode()

        cmake_args = [
            "-G",
            "Ninja",
            "-S",
            this_dir,
            "-B",
            os.fspath(cmake_build_dir),
            "-DCMAKE_BUILD_TYPE=",
            "-DCMAKE_CXX_FLAGS=",
            f"-DCMAKE_CXX_COMPILER={compiler}",
            f"-DDEEPKLOX_OUTPUT_DIR={output_dir}",
            "-DDEEPKLOX_SOURCE_MANIFEST="
            f"{Path(this_dir) / 'build' / 'generated' / 'deepklox_sources.cmake'}",
            f"-DDEEPKLOX_TORCH_LIB_DIR={torch_lib_dir}",
            f"-DDEEPKLOX_TORCH_INCLUDE_DIRS={';'.join(torch_include_dirs)}",
            f"-DDEEPKLOX_LIBRARY_DIRS={';'.join(library_dirs)}",
            f"-DDEEPKLOX_SYCL_HOME={SYCL_HOME}",
            f"-DDEEPKLOX_SYCL_TLA_DIR={submodule_abs_path(sycl_tla_submodule)}",
            f"-DDEEPKLOX_AOT_DEVICE={arch_str}",
            f"-DDEEPKLOX_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
            f"-DDEEPKLOX_COMPILE_JOBS={max_jobs}",
            f"-DDEEPKLOX_HEAVY_COMPILE_JOBS={heavy_compile_jobs}",
            f"-DDEEPKLOX_PARALLEL_LINKS={parallel_links}",
            f"-DDEEPKLOX_LINK_JOBS={per_link_jobs}",
            "-DDEEPKLOX_GRF_SIZE=512",
            "-DDEEPKLOX_USE_LEGACY_GRF_MODE="
            + ("ON" if use_legacy_grf_mode else "OFF"),
            "-DDEEPKLOX_PRINT_GRF_USAGE="
            + ("ON" if os.environ.get("XPU_PRINT_GRF_USAGE", "0") == "1" else "OFF"),
            f"-DDEEPKLOX_IGC_VECTOR_ALIAS_BB_THRESHOLD={IGC_VECTOR_ALIAS_BB_THRESHOLD}",
        ]
        build_jobs = max_jobs
        if DEEPKLOX_MHA_COMPILE_TIERS:
            # N light plus N / 2 heavy jobs (N = 1: one shared job); other families wait
            # for the MHA kernels, so the pools never overlap them.
            mha_jobs = get_mha_max_jobs(max_jobs)
            heavy_jobs = mha_jobs // 2
            cmake_args += [
                f"-DDEEPKLOX_MHA_LIGHT_JOBS={mha_jobs}",
                f"-DDEEPKLOX_MHA_HEAVY_JOBS={heavy_jobs}",
            ]
            build_jobs = max(
                max_jobs,
                mha_jobs + (heavy_jobs if "heavy" in DEEPKLOX_MHA_COMPILE_TIERS else 0),
            )
        print(
            "CMake split build: "
            f"{parallel_links} parallel device links x {per_link_jobs} internal jobs "
            f"(budget {parallel_links * per_link_jobs})."
        )
        subprocess.run(["cmake", *cmake_args], check=True)
        subprocess.run(
            [
                "cmake",
                "--build",
                os.fspath(cmake_build_dir),
                "--parallel",
                str(build_jobs),
                "--target",
                "deepklox_all",
            ],
            check=True,
        )

        expected = Path(self.get_ext_fullpath(ext.name)).absolute()
        if not expected.is_file():
            raise RuntimeError(f"CMake did not produce expected extension: {expected}")
        missing_family_libraries = [
            output_dir / f"libdeepklox_{family}.so"
            for family in DEEPKLOX_ENABLED_CMAKE_FAMILIES
            if not (output_dir / f"libdeepklox_{family}.so").is_file()
        ]
        if missing_family_libraries:
            raise RuntimeError(
                "CMake did not produce expected family libraries: "
                + ", ".join(map(os.fspath, missing_family_libraries))
            )
        CMakeBuildExtension._built = True

    def get_outputs(self):
        outputs = list(super().get_outputs())
        if self.extensions:
            output_dir = Path(
                self.get_ext_fullpath(self.extensions[0].name)
            ).parent.absolute()
            outputs.extend(
                os.fspath(output_dir / f"libdeepklox_{family}.so")
                for family in DEEPKLOX_ENABLED_CMAKE_FAMILIES
            )
        return outputs

    def copy_extensions_to_source(self):
        super().copy_extensions_to_source()
        if self.inplace and self.extensions:
            build_py = self.get_finalized_command("build_py")
            src_dir = Path(self.build_lib).absolute() / "deepklox"
            dst_dir = Path(build_py.get_package_dir("deepklox")).absolute()
            for family in DEEPKLOX_ENABLED_CMAKE_FAMILIES:
                src = src_dir / f"libdeepklox_{family}.so"
                dst = dst_dir / f"libdeepklox_{family}.so"
                if src.is_file() and src.resolve() != dst.resolve():
                    self.copy_file(os.fspath(src), os.fspath(dst), level=self.verbose)

    def run(self):
        if self.inplace and self.extensions:
            build_py = self.get_finalized_command("build_py")
            check_dispatcher_loader(Path(build_py.get_package_dir("deepklox")))
        super().run()
        # Unlike the legacy .sycl-copy path, CMake consumes generated .cpp
        # files directly. Preserve them and their mtimes so Ninja can perform a
        # real incremental build instead of relying on ccache to recover after
        # setup.py deletes every generated translation unit.
        ccache = shutil.which("ccache")
        stats_log = os.environ.get("CCACHE_STATSLOG")
        if ccache and stats_log and Path(stats_log).is_file():
            print("ccache statistics for this build:", flush=True)
            subprocess.run([ccache, "--show-log-stats"], check=False)


_cmdclass = {
    "build_ext": (
        CMakeBuildExtension if BUILD_BACKEND == "cmake" else NinjaBuildExtension
    )
}
if BUILD_BACKEND == "cmake" and _bdist_wheel is not None:

    class CrossPythonBdistWheel(_bdist_wheel):
        def get_tag(self):
            _, _, plat = super().get_tag()
            return ("cp310", "abi3", plat)

        def write_wheelfile(self, *args, **kwargs):
            # Runs after install has populated bdist_dir and before it is packed.
            check_dispatcher_loader(Path(self.bdist_dir) / "deepklox")
            super().write_wheelfile(*args, **kwargs)

    _cmdclass["bdist_wheel"] = CrossPythonBdistWheel


setup(
    name=PACKAGE_NAME,
    version=get_package_version(),
    packages=find_packages(
        exclude=(
            "build",
            "csrc",
            "include",
            "tests",
            "dist",
            "docs",
            "benchmarks",
            "deepklox.egg-info",
        )
    ),
    description="Optimized kernels for Intel XPU platform",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/intel/DeepKLOX",
    license_files=["LICENSE", "third-party-programs.txt"],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: BSD License",
        "Operating System :: Unix",
    ],
    ext_modules=ext_modules,
    cmdclass=_cmdclass,
    python_requires=">=3.10",
    install_requires=[
        "torch",
    ],
    setup_requires=[
        "cmake>=3.26",
        "packaging",
        "psutil",
        "ninja",
    ],
)
