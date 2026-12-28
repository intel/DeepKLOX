# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""XE3P (CRI) MHA build helpers used by setup.py."""

import os
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]

MHA_API_DIR = "build/generated/mha"
GENERATED_MHA_API_FILES = set()
DISPATCH_HEADER = "csrc/mha/xe_3/device/mha_fwd_dispatch.hpp"

# The lists below only change build time and compile memory, never the kernels: entries that match
# no generated part are ignored. Keys are generated file stems without the `_f<part>` suffix.

# Parts that compile their non-causal and causal kernels in two translation units (> 10 GB of
# compile memory as one).
CAUSAL_SPLIT_PARTS = {
    "decode_base_h64_rows16": (0, 1, 2),
    "decode_base_h64_rows24": (0, 1, 2),
    "decode_base_h64_rows32": (0, 1, 2),
    "decode_base_h64_rows40": (0, 1, 2),
    "decode_base_h64_rows48": (0, 1, 2),
    "decode_base_h64_rows64": (0, 1, 2),
    "decode_base_h128_rows8": (0, 1, 2),
    "decode_base_h128_rows16": (0, 1, 2),
    "decode_base_h128_rows32": (0, 1, 2, 3),
    "decode_mixed_precision_h128_rows8": (0, 1, 2, 3),
    "decode_mixed_precision_h128_rows40": (0, 1, 2, 3),
    "prefill_mixed_precision_h256": (0, 1, 2),
}
# Parts whose causal kernels also split by Q tile (three causal tiles, one non-causal).
TILE_SPLIT_PARTS = {
    "prefill_mixed_precision_h128": (0, 1, 2),
    "prefill_varlen_h128": (7, 8),
}
# (name suffix, split-group mask) of the TUs of a split part; groups as fmha_fwd_split_group in
# device/mha_fwd_entry.hpp: 0 non-causal, causal 1 (Q tile <= 64), 2 (<= 128), 3 (larger).
_CAUSAL_SPLIT = (("noncausal", 0b0001), ("causal", 0b1110))
_TILE_SPLIT = (
    ("noncausal", 0b0001),
    ("causal_q64", 0b0010),
    ("causal_q128", 0b0100),
    ("causal_qlarge", 0b1000),
)
_SPLIT_GROUPS = 4


def _group_entries(names_masks, entry):
    """Entry function per split group for the TUs `names_masks` of the part `entry`."""
    return tuple(
        next(f"{entry}_{name}" for name, mask in names_masks if mask >> group & 1)
        for group in range(_SPLIT_GROUPS)
    )

# Parts that need >= 6 GB of compile memory. MHA-only builds compile them in a smaller job pool.
HEAVY_PARTS = {
    "decode_base_h64_rows8": "0 1 2",
    "decode_base_h64_rows16": "0 1 2 3",
    "decode_base_h64_rows24": "0 1 2 3",
    "decode_base_h64_rows32": "0 1 2 3",
    "decode_base_h64_rows40": "0 1 2 3",
    "decode_base_h64_rows48": "0 1 2 3",
    "decode_base_h64_rows64": "0 1 2 3",
    "decode_base_h128_bf16_kv256_v128_rows16_8sg": "0",
    "decode_base_h128_bf16_kv256_v64_rows16_8sg": "0",
    "decode_base_h128_bf16_kv256_v64_rows8_4sg": "0",
    "decode_base_h128_fp8_kv256_v128_rows16_8sg": "1 2",
    "decode_base_h128_fp8_kv512_v32_rows8": "1 2",
    "decode_base_h128_fp8_kv512_v64_rows16": "1 2",
    "decode_base_h128_fp8_kv512_v64_rows8": "1 2",
    "decode_base_h128_fp8_q32": "2",
    "decode_base_h128_fp8_r64_q32_2x8": "1 2",
    "decode_base_h128_fp8_v64_rows32": "1 2",
    "decode_base_h128_rows8": "0 1 2",
    "decode_base_h128_rows8_kv128": "1 2",
    "decode_base_h128_rows16": "0 1 2",
    "decode_base_h128_rows16_kv128": "1 2",
    "decode_base_h128_rows24": "0 1 2",
    "decode_base_h128_rows32": "0 1 2 3",
    "decode_base_h128_rows32_8sg": "1 2",
    "decode_base_h128_rows40": "0 1 2",
    "decode_base_h128_rows40_10sg": "1 2",
    "decode_base_h128_rows48": "0 1 2",
    "decode_base_h128_rows64": "0 1 2",
    "decode_base_h256_rows40": "3",
    "decode_base_h256_rows48": "3",
    "decode_base_h512_rows8": "1 2",
    "decode_base_h512_rows32": "1 2",
    "decode_base_h512_rows64": "1 2",
    "decode_mixed_precision_h128_mixed_r64_q32_16sg_split": "2",
    "decode_mixed_precision_h128_rows8": "0 1 2 3",
    "decode_mixed_precision_h128_rows8kv256": "0 1 2 3",
    "decode_mixed_precision_h128_rows16": "0 1 2 3",
    "decode_mixed_precision_h128_rows16_preload_v": "0 1 2",
    "decode_mixed_precision_h128_rows16kv256": "0 1 2 3",
    "decode_mixed_precision_h128_rows16kv256_preload_v": "0 1 2",
    "decode_mixed_precision_h128_rows24": "0 1 2 3",
    "decode_mixed_precision_h128_rows32": "0 1 2 3",
    "decode_mixed_precision_h128_rows40": "0 1 2 3",
    "decode_mixed_precision_h128_rows48": "0 1 2 3",
    "decode_mixed_precision_h128_rows64": "0 1 2 3",
    "decode_mixed_precision_h256_rows8": "0 1 2 3",
    "decode_mixed_precision_h256_rows16": "0 1 2 3",
    "decode_mixed_precision_h256_rows24": "0 1 2 3",
    "decode_mixed_precision_h256_rows32": "0 1 2 3",
    "decode_mixed_precision_h256_rows40": "0 1 2",
    "decode_mixed_precision_h256_rows48": "0 1 2",
    "decode_mixed_precision_h256_rows64": "0 1 2 3",
    "decode_mixed_precision_h512_rows8_kvfp8": "3",
    "decode_mixed_precision_h512_rows32": "3",
    "decode_mixed_precision_h512_rows64": "3",
    "decode_mxfp_h128_rows8": "0 1",
    "decode_mxfp_h128_rows16": "0 1",
    "decode_mxfp_h128_rows32": "0 1",
    "decode_mxfp_h128_rows32_split": "0 1",
    "decode_mxfp_h128_rows40": "0 1",
    "decode_mxfp_h128_rows48": "0 1",
    "decode_mxfp_h128_rows64": "0 1",
    "decode_mxfp_h256_rows64": "0 1 2",
    "decode_mxfp_h512_rows32": "0 1",
    "prefill_base_h128": "0 1 1_fast 2 2_fast 3",
    "prefill_base_h256": "0 1 1_fast 2 2_fast",
    "prefill_mixed_precision_h64": "0 1 2",
    "prefill_mixed_precision_h96": "0 1 2",
    "prefill_mixed_precision_h128": "0 1 2 3",
    "prefill_mixed_precision_h192": "0 1 2",
    "prefill_mixed_precision_h256": "0 1 2",
    "prefill_mixed_precision_h512": "0 1 2",
    "prefill_varlen_h64": "7 8",
    "prefill_varlen_h128": "0 1 1_fast 2 2_fast 3 7 8",
    "prefill_varlen_h256": "1 1_fast 2 2_fast",
}
_PART_STEM = re.compile(r"(.+)_f(\d+(?:_fast)?)(?:_noncausal|_causal(?:_q\w+)?)?")


def compile_tier(source):
    """'heavy' for a generated part listed in HEAVY_PARTS (or a causal half of one), else 'light'."""
    match = _PART_STEM.fullmatch(Path(source).stem)
    heavy = match and match[2] in HEAVY_PARTS.get(match[1], "").split()
    return "heavy" if heavy else "light"


def compile_order(source):
    """Sort key that starts the longest compiles first (ninja runs them in manifest order)."""
    stem = Path(source).stem
    return ("_h128" not in stem, not stem.startswith("prefill"), source)



def _selector_formats(header, struct_name, head_dim):
    """Data-format names of <struct_name><head_dim>::Formats (dtype::*Dtypes), indexed by part."""
    dispatch = (ROOT / DISPATCH_HEADER).read_text()
    names = dict(
        re.findall(
            r'struct\s+(\w+)\s*:[^{]*\{\s*static\s+constexpr\s+char\s+const\s*\*\s*name\s*=\s*"([^"]+)"',
            dispatch,
        )
    )
    lists = {}
    for name, items, base, more in re.findall(
        r"using\s+(\w+)\s*=\s*(?:List<([^>]*)>|(\w+)::Append<([^>]*)>)\s*;", dispatch
    ):
        lists[name] = [item.strip() for item in (items or more).split(",")]
        if base:
            lists[name] = lists[base] + lists[name]
    match = re.search(
        rf"\bstruct\s+{struct_name}\s*<\s*{head_dim}\s*>\s*\{{\s*using\s+Formats\s*=\s*dtype::(\w+)\s*;",
        (ROOT / header).read_text(),
    )
    if not match or match[1] not in lists or not set(lists[match[1]]) <= set(names):
        raise ValueError(
            f"{header}: cannot find the data formats of {struct_name}<{head_dim}> in {DISPATCH_HEADER}"
        )
    return [names[item] for item in lists[match[1]]]


def _unbuilt_parts(header, struct_name, head_dim, enabled_dtypes):
    """{part: format name} of the parts whose data format DEEPKLOX_MHA_DTYPES leaves out."""
    if enabled_dtypes is None:
        return {}
    formats = _selector_formats(header, struct_name, head_dim)
    return {
        part: name for part, name in enumerate(formats) if name not in enabled_dtypes
    }


def _unbuilt_stubs(detail, select, unbuilt):
    """Entry TU functions replacing the part TUs of formats that are not built: they reject the
    call like fmha_dispatch_dtype() does. The static_assert checks the part's format name."""
    lines = []
    for part, name in unbuilt.items():
        lines += (
            f"static_assert(std::string_view({detail}::FormatList<{select}::Formats>::at<{part}>::name)"
            f' == "{name}");',
            f"static int unbuilt_f{part}(MHA_NAMESPACE::device::FmhaFwdArguments const& args) {{",
            f'  {detail}::fmha_reject(args, "Error: data format {name} is not built into this '
            'binary (DEEPKLOX_MHA_DTYPES).");',
            "  return -1;",
            "}",
            "",
        )
    return lines


def get_mha_api_prefill_sources(
    enabled_head_dims,
    varlen_variants=(False, True),
    enabled_dtypes=None,
):
    """Generate wrappers that instantiate the local Flash Attention V2 prefill API.

    `enabled_dtypes` (DEEPKLOX_MHA_DTYPES, None: all) leaves out the parts of the other formats.
    """
    supported_head_dims = {64, 72, 96, 128, 192, 256, 512}
    # hdim72 has only BF16 fixed-length and varlen prefill entry points; hdim512 has no varlen.
    head_dim_families = {72: {"base", "varlen"}, 512: {"base", "mxfp", "mixed_precision"}}
    head_dims = sorted(set(enabled_head_dims) & supported_head_dims)
    out_dir = ROOT / MHA_API_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_paths = set()
    sources = []
    entries = []

    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        expected_paths.add(path.resolve())
        GENERATED_MHA_API_FILES.add(str(path))
        return os.path.relpath(path, ROOT)

    # (family, varlen, selector struct, parts). Every data format of an entry point compiles in
    # its own TU (one part each); a single TU with all formats of a head dimension needs tens of
    # GB of device-compiler memory. `parts` is the largest Select::Formats list of the family
    # (dtype::*Dtypes in device/mha_fwd_dispatch.hpp); head dimensions with fewer formats get -1 stubs.
    families = (
        ("base", False, "XeFmhaFwdPrefillBase", 4),
        ("mxfp", False, "XeFmhaFwdPrefillMxfp", 3),
        ("mixed_precision", False, "XeFmhaFwdPrefillMixedPrecision", 5),
        ("varlen", True, "XeFmhaFwdPrefillVarlen", 9),
    )
    for head_dim in head_dims:
        for family, varlen, select, parts in families:
            if varlen not in varlen_variants:
                continue
            if family not in head_dim_families.get(head_dim, {family}):
                continue
            entry = f"deepklox_xe3_prefill_{family}_h{head_dim}"
            prelude = (
                "// Generated by setup.py. Do not edit.",
                '#include "mha_fwd_api.hpp"',
                f'#include "device/prefill/mha_fwd_prefill_{family}.hpp"',
                "",
                "using MHA_NAMESPACE::device::FmhaFwdArguments;",
                "namespace fmha_detail = MHA_NAMESPACE::device::detail;",
                "",
            )
            header = f"csrc/mha/xe_3/device/prefill/mha_fwd_prefill_{family}.hpp"
            unbuilt = _unbuilt_parts(header, select, head_dim, enabled_dtypes)
            part_entries = [
                f"unbuilt_f{part}" if part in unbuilt else f"{entry}_f{part}"
                for part in range(parts)
            ]
            key = f"prefill_{family}_h{head_dim}"
            splits = {part: _CAUSAL_SPLIT for part in CAUSAL_SPLIT_PARTS.get(key, ()) if part < parts}
            splits.update(
                {part: _TILE_SPLIT for part in TILE_SPLIT_PARTS.get(key, ()) if part < parts}
            )
            for part, part_entry in enumerate(part_entries):
                if part in unbuilt:
                    splits.pop(part, None)
                    continue
                for name, mask in splits.get(part, ()):
                    text = "\n".join(
                        prelude
                        + (
                            f"int {part_entry}_{name}(FmhaFwdArguments const& args) {{",
                            f"  return fmha_detail::fmha_fwd_run_part<{str(varlen).lower()}, "
                            f"fmha_detail::{select}<{head_dim}>, {part}, false, false, {mask}>(args);",
                            "}",
                            "",
                        )
                    )
                    sources.append(
                        write(out_dir / f"prefill_{family}_h{head_dim}_f{part}_{name}.cpp", text)
                    )
                if part in splits:
                    continue
                text = "\n".join(
                    prelude
                    + (
                        f"int {part_entry}(FmhaFwdArguments const& args) {{",
                        f"  return fmha_detail::fmha_fwd_run_part<{str(varlen).lower()}, "
                        f"fmha_detail::{select}<{head_dim}>, {part}>(args);",
                        "}",
                        "",
                    )
                )
                sources.append(
                    write(out_dir / f"prefill_{family}_h{head_dim}_f{part}.cpp", text)
                )
            # Full-fp8 QKV formats (Fp8E5M2, Fp8E4M3 = parts 1, 2 of Base/VarlenDtypes)
            # additionally get a fast_exp instantiation; every other format has none.
            fp8_parts = (1, 2) if family in ("base", "varlen") and parts > 2 else ()
            fast_entries = {
                part: f"{entry}_f{part}_fast" for part in fp8_parts if part not in unbuilt
            }
            for part, fast_entry in sorted(fast_entries.items()):
                text = "\n".join(
                    prelude
                    + (
                        f"int {fast_entry}(FmhaFwdArguments const& args) {{",
                        f"  return fmha_detail::fmha_fwd_run_part<{str(varlen).lower()}, "
                        f"fmha_detail::{select}<{head_dim}>, {part}, false, true>(args);",
                        "}",
                        "",
                    )
                )
                sources.append(
                    write(out_dir / f"prefill_{family}_h{head_dim}_f{part}_fast.cpp", text)
                )
            fast_decls = tuple(
                f"int {fast_entry}(FmhaFwdArguments const& args);"
                for fast_entry in fast_entries.values()
            )
            if fast_entries:
                dispatch = (
                    "  static constexpr fmha_detail::FmhaFwdPartEntry fast_parts[] = {",
                    *(f"      {fast_entries.get(part, 'nullptr')}," for part in range(parts)),
                    "  };",
                    f"  return fmha_detail::fmha_fwd_dispatch_parts<fmha_detail::{select}<{head_dim}>>("
                    "args, parts, fast_parts);",
                )
            else:
                dispatch = (
                    f"  return fmha_detail::fmha_fwd_dispatch_parts<fmha_detail::{select}<{head_dim}>>("
                    "args, parts);",
                )
            routers = tuple(
                line
                for part, names_masks in sorted(splits.items())
                for line in (
                    *(
                        f"int {part_entries[part]}_{name}(FmhaFwdArguments const& args);"
                        for name, _ in names_masks
                    ),
                    f"int {part_entries[part]}(FmhaFwdArguments const& args) {{",
                    "  static constexpr fmha_detail::FmhaFwdPartEntry groups[] = {"
                    + ", ".join(_group_entries(names_masks, part_entries[part]))
                    + "};",
                    f"  return fmha_detail::fmha_fwd_run_split_parts<fmha_detail::{select}<{head_dim}>, "
                    f"{part}>(args, groups);",
                    "}",
                )
            )
            text = "\n".join(
                prelude
                + (("#include <string_view>", "") if unbuilt else ())
                + tuple(
                    f"int {part_entry}(FmhaFwdArguments const& args);"
                    for part, part_entry in enumerate(part_entries)
                    if part not in unbuilt
                )
                + tuple(
                    _unbuilt_stubs(
                        "fmha_detail", f"fmha_detail::{select}<{head_dim}>", unbuilt
                    )
                )
                + fast_decls
                + routers
                + (
                    "",
                    f"int {entry}(FmhaFwdArguments const& args) {{",
                    "  static constexpr fmha_detail::FmhaFwdPartEntry parts[] = {",
                    *(f"      {part_entry}," for part_entry in part_entries),
                    "  };",
                )
                + dispatch
                + ("}", "")
            )
            sources.append(write(out_dir / f"prefill_{family}_h{head_dim}.cpp", text))
            entries.append((head_dim, family, entry))

    registry = [
        "// Generated by setup.py. Do not edit.",
        '#include "mha_fwd_api.hpp"',
        "",
        "using Xe3PrefillApiEntry = int (*)(",
        "    MHA_NAMESPACE::device::FmhaFwdArguments const&);",
        "",
    ]
    registry += [
        f"int {entry}(MHA_NAMESPACE::device::FmhaFwdArguments const& args);"
        for _, _, entry in entries
    ]
    registry += [
        "",
        "Xe3PrefillApiEntry find_xe3_prefill_api_entry(int head_dim,",
        "                                                char const* family) {",
    ]
    for head_dim, family, entry in entries:
        registry += [
            f'  if (head_dim == {head_dim} && std::string_view(family) == "{family}")',
            f"    return {entry};",
        ]
    registry += ["  return nullptr;", "}", ""]
    registry.insert(2, "#include <string_view>")
    sources.append(write(out_dir / "prefill_api_registry.cpp", "\n".join(registry)))

    for pattern in ("prefill_*.cpp", "deepklox_xe3_prefill_*.cpp"):
        for path in out_dir.glob(pattern):
            if path.resolve() not in expected_paths:
                path.unlink()
    for registry_name in (
        "prefill_api_registry.cpp",
        "xe3_prefill_api_registry.cpp",
    ):
        registry_path = out_dir / registry_name
        if registry_path.exists() and registry_path.resolve() not in expected_paths:
            registry_path.unlink()
    for directory in sorted(
        (path for path in out_dir.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        try:
            directory.rmdir()
        except OSError:
            pass
    return sources


# --- Decode branch splitting ---------------------------------------------------
#
# Every kernel-launching `return` in select() of a decode family/head-dim
# specialization instantiates its own set of kernels, so compiling all of them in
# one translation unit serializes most of the decode build. The sources stay
# untouched; instead each branch gets a generated TU that is a copy of the family
# header in which every other launching `return` of that select() is replaced by
# `return cutlass::Status::kErrorNotSupported;`. A generated entry TU evaluates the
# unchanged selection logic with a probe visitor that only records which branch
# was taken, then calls that branch's TU. Branch labels come from a nearby
# `// fmha-split-label: <label>` marker, else from a `total_rows <= N` guard, else
# from the ShapeQK name used by the launch.

DECODE_SPLIT_LABEL = re.compile(r"fmha-split-label:\s*([A-Za-z0-9_]+)")
DECODE_ROWS_GUARD = re.compile(r"\btotal_rows\s*<=\s*(\d+)")
DECODE_SHAPE_QK = re.compile(r"\bShapeQK(\d+(?:KV\d+)?)\b")
DECODE_KERNEL_RETURN = re.compile(
    r"\bFMHA_RUN\w*\s*\(|\bvisit\s*\(|\bxe_fmha_fwd_decode_gqa_individual\b"
)
DECODE_SELECT_DEF = re.compile(
    r"static\s+decltype\s*\(\s*auto\s*\)\s*select\s*\([^)]*\)\s*\{"
)


def _mask_non_code(text):
    """Blank comments, string literals and preprocessor lines, keeping offsets."""
    out = list(text)
    size = len(text)

    def blank(begin, end):
        for index in range(begin, end):
            if out[index] != "\n":
                out[index] = " "

    index = 0
    line_start = True
    while index < size:
        char = text[index]
        if line_start and char in " \t":
            index += 1
            continue
        if line_start and char == "#":
            end = index
            while end < size and not (text[end] == "\n" and text[end - 1] != "\\"):
                end += 1
            blank(index, end)
            index = end
            continue
        line_start = char == "\n"
        if text.startswith("//", index):
            end = text.find("\n", index)
            end = size if end < 0 else end
            blank(index, end)
            index = end
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            end = size if end < 0 else end + 2
            blank(index, end)
            index = end
        elif char in "\"'":
            end = index + 1
            while end < size and text[end] != char:
                end += 2 if text[end] == "\\" else 1
            blank(index + 1, min(end, size))
            index = end + 1
        else:
            index += 1
    return "".join(out)


def _matching_brace(masked, open_index):
    depth = 0
    for index in range(open_index, len(masked)):
        if masked[index] == "{":
            depth += 1
        elif masked[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("unbalanced braces")


def _statement_end(masked, begin):
    depth = 0
    for index in range(begin, len(masked)):
        char = masked[index]
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        elif char == ";" and depth == 0:
            return index + 1
    raise ValueError("unterminated return statement")


def _decode_branches(text, struct_name, head_dim, source_name):
    """[(begin, end, label)] of the kernel-launching returns of select()."""
    masked = _mask_non_code(text)
    specs = list(
        re.finditer(rf"\bstruct\s+{struct_name}\s*<\s*{head_dim}\s*>\s*\{{", masked)
    )
    if len(specs) != 1:
        raise ValueError(
            f"{source_name}: expected one {struct_name}<{head_dim}> specialization, "
            f"found {len(specs)}"
        )
    struct_end = _matching_brace(masked, specs[0].end() - 1)
    selects = list(DECODE_SELECT_DEF.finditer(masked, specs[0].end(), struct_end))
    if len(selects) != 1:
        raise ValueError(
            f"{source_name}: expected one select() in {struct_name}<{head_dim}>, "
            f"found {len(selects)}"
        )
    body_begin = selects[0].end()
    body_end = _matching_brace(masked, body_begin - 1)

    branches = []
    used = set()
    for ret in re.finditer(r"\breturn\b", masked[body_begin:body_end]):
        begin = body_begin + ret.start()
        end = _statement_end(masked, begin)
        if not DECODE_KERNEL_RETURN.search(masked[begin:end]):
            continue
        if branches and begin < branches[-1][1]:
            line = text.count("\n", 0, begin) + 1
            raise ValueError(
                f"{source_name}:{line}: kernel launch nested in another launching return of "
                f"{struct_name}<{head_dim}>::select(); the decode split cannot separate them"
            )
        boundary = max(masked.rfind(char, 0, begin) for char in ";{}")
        marker = DECODE_SPLIT_LABEL.search(text[boundary + 1:begin])
        rows = DECODE_ROWS_GUARD.search(masked[boundary + 1:begin])
        shape = DECODE_SHAPE_QK.search(masked[begin:end])
        if marker:
            label = marker[1]
        elif rows:
            label = f"rows{rows[1]}"
        elif shape:
            label = f"rows{shape[1].lower()}"
        else:
            line = text.count("\n", 0, begin) + 1
            raise ValueError(
                f"{source_name}:{line}: cannot derive a split label for this "
                "kernel launch; add a `// fmha-split-label: <label>` marker"
            )
        if label in used:
            line = text.count("\n", 0, begin) + 1
            raise ValueError(
                f"{source_name}:{line}: duplicate split label {label} in "
                f"{struct_name}<{head_dim}>; add a `// fmha-split-label: <label>` marker"
            )
        used.add(label)
        branches.append((begin, end, label))
    if not branches:
        raise ValueError(
            f"{source_name}: no kernel launch found in {struct_name}<{head_dim}>::select()"
        )
    return branches


def _replace_spans(text, spans, replacements):
    pieces = []
    position = 0
    for (begin, end), replacement in zip(spans, replacements):
        pieces.append(text[position:begin])
        pieces.append(replacement)
        position = end
    pieces.append(text[position:])
    return "".join(pieces)


def _split_copy(text, struct_name, function, suffix, spans, replacements, source):
    """Copy of the family header with replaced launches and TU-unique names.

    The struct and the entry function are renamed so that the differently pruned
    select() bodies of separate TUs never share a mangled name.
    """
    text = _replace_spans(text, spans, replacements)
    text = re.sub(r"^[ \t]*#\s*pragma\s+once[^\n]*\n", "", text, flags=re.M)
    text = re.sub(rf"\b{struct_name}\b", f"{struct_name}_{suffix}", text)
    text = re.sub(rf"\b{function}\b", f"{function}_{suffix}", text)
    return (
        f"// Generated by setup.py from {source}. Do not edit.\n"
        f"// Split: {suffix}.\n"
        "#include <type_traits>\n" + text
    )


# Part indices of the hdim256 varlen decode formats that run on the bf16 MMA with fp8 K/V
# (dtype::DecodeVarlenD256Dtypes: the two entries appended to VarlenDtypes).
_VARLEN_QBF16_KVFP8_MMABF16_PARTS = (9, 10)
# Part indices of the fp16 Q, fp8 K/V formats on the fp16 MMA in dtype::VarlenDtypes.
_VARLEN_QFP16_KVFP8_MMAFP16_PARTS = (7, 8)


def _decode_label_parts(family, head_dim, label, parts):
    """Parts (data formats) of a decode split label that hold a kernel, None for all of them.

    A label whose select() branch sits under `if constexpr (dtype::is_bf16<D>)` (a `bf16` word in
    the label) or a mixed-format guard (varlen `mixed_*`: `is_qbf16_kvfp8_mmabf16<D>` for hdim256,
    `is_qfp16_kvfp8_mmafp16<D>` otherwise) compiles to an empty body for every other format, so its
    TU is skipped. The entry point's static_assert fails the build if a skipped part is reachable.
    """
    words = label.split("_")
    if family in ("base", "varlen") and "bf16" in words:
        return (0,)
    if family == "varlen" and words[0] == "mixed":
        mixed_parts = (
            _VARLEN_QBF16_KVFP8_MMABF16_PARTS if head_dim == 256
            else _VARLEN_QFP16_KVFP8_MMAFP16_PARTS
        )
        return tuple(part for part in mixed_parts if part < parts)
    return None


def get_mha_api_decode_sources(
    enabled_head_dims,
    varlen_variants=(False,),
    enabled_dtypes=None,
):
    """Generate the local Flash Attention V2 decode API, split per select() branch.

    `enabled_dtypes` leaves out the parts of the other data formats like the prefill parts.
    """
    supported_head_dims = {64, 96, 128, 192, 256, 512}
    # hdim512 has no varlen decode entry point.
    head_dim_families = {512: {"base", "mxfp", "mixed_precision"}}
    # Head dimensions whose Select::Formats is longer than their family's list: hdim256 varlen
    # decode adds bf16 Q with fp8 K/V on the bf16 MMA (dtype::DecodeVarlenD256Dtypes).
    head_dim_parts = {("varlen", 256): 11}
    head_dims = sorted(set(enabled_head_dims) & supported_head_dims)
    out_dir = ROOT / MHA_API_DIR / "decode"
    out_dir.mkdir(parents=True, exist_ok=True)
    expected_paths = set()
    sources = []
    entries = []

    def write(path, text):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        expected_paths.add(path.resolve())
        GENERATED_MHA_API_FILES.add(str(path))
        return os.path.relpath(path, ROOT)

    # (family, varlen, header, selector struct, entry function, parts). Each select() branch is
    # further split per data format like the prefill parts; `parts` is the largest Select::Formats
    # list of the family (dtype::*Dtypes in device/mha_fwd_dispatch.hpp) and shorter lists get -1 stubs.
    families = (
        (
            "base",
            False,
            "csrc/mha/xe_3/device/decode/mha_fwd_decode_base.hpp",
            "XeFmhaFwdDecodeBase",
            "xe_fmha_fwd_decode_base",
            4,
        ),
        (
            "mxfp",
            False,
            "csrc/mha/xe_3/device/decode/mha_fwd_decode_mxfp.hpp",
            "XeFmhaFwdDecodeMxfp",
            "xe_fmha_fwd_decode_mxfp",
            3,
        ),
        (
            "mixed_precision",
            False,
            "csrc/mha/xe_3/device/decode/mha_fwd_decode_mixed_precision.hpp",
            "XeFmhaFwdDecodeMixedPrecision",
            "xe_fmha_fwd_decode_mixed_precision",
            5,
        ),
        (
            "varlen",
            True,
            "csrc/mha/xe_3/device/decode/mha_fwd_decode_varlen.hpp",
            "XeFmhaFwdDecodeVarlen",
            "xe_fmha_fwd_decode_varlen",
            9,
        ),
    )
    for head_dim in head_dims:
        for family, varlen, header, struct_name, function, parts in families:
            if varlen not in varlen_variants:
                continue
            if family not in head_dim_families.get(head_dim, {family}):
                continue
            parts = head_dim_parts.get((family, head_dim), parts)
            text = (ROOT / header).read_text()
            branches = _decode_branches(text, struct_name, head_dim, header)
            spans = [(begin, end) for begin, end, _ in branches]
            entry = f"deepklox_xe3_decode_{family}_h{head_dim}"
            unbuilt = _unbuilt_parts(header, struct_name, head_dim, enabled_dtypes)
            built_parts = [
                [
                    part
                    for part in (range(parts) if label_parts is None else label_parts)
                    if part not in unbuilt
                ]
                for label_parts in (
                    _decode_label_parts(family, head_dim, label, parts)
                    for _, _, label in branches
                )
            ]
            split_parts = [
                set(CAUSAL_SPLIT_PARTS.get(f"decode_{family}_h{head_dim}_{label}", ())) & set(built)
                for (_, _, label), built in zip(branches, built_parts)
            ]
            # calls[branch][part][group] = entry of the part's TU that builds the split group.
            calls = [
                [
                    (f"unbuilt_f{part}",) * _SPLIT_GROUPS
                    if part in unbuilt
                    else _group_entries(_CAUSAL_SPLIT, f"{entry}_{label}_f{part}")
                    if part in split
                    else (f"{entry}_{label}_f{part}",) * _SPLIT_GROUPS
                    if part in built
                    else ("nullptr",) * _SPLIT_GROUPS
                    for part in range(parts)
                ]
                for (_, _, label), built, split in zip(branches, built_parts, split_parts)
            ]

            for index, (_, _, label) in enumerate(branches):
                replacements = [
                    text[begin:end]
                    if other == index
                    else "return cutlass::Status::kErrorNotSupported;"
                    for other, (begin, end) in enumerate(spans)
                ]
                for part in built_parts[index]:
                    names_masks = _CAUSAL_SPLIT if part in split_parts[index] else ((None, -1),)
                    for name, mask in names_masks:
                        suffix = f"h{head_dim}_{label}_f{part}"
                        call = f"{entry}_{label}_f{part}"
                        tail = ""
                        if name is not None:
                            suffix += f"_{name}"
                            call += f"_{name}"
                            tail = f", /*FastExp=*/false, /*SplitMask=*/{mask}"
                        body = _split_copy(
                            text, struct_name, function, suffix, spans, replacements, header,
                        )
                        # Paged calls always run the paged-KV kernels. Fixed-length calls without a
                        # page table (contiguous K/V) run the non-paged kernels when those are built.
                        run_part = (
                            "MHA_NAMESPACE::device::detail::fmha_fwd_run_part<"
                            f"{str(varlen).lower()}, "
                            f"MHA_NAMESPACE::device::detail::{struct_name}_{suffix}<{head_dim}>, "
                            f"{part}"
                        )
                        contiguous = () if varlen else (
                            "  if constexpr (kDeepKLOXMhaNonPagedEnabled) {",
                            "    if (args.page_table == nullptr) {",
                            f"      return {run_part}{', false' + tail if tail else ''}>(args);",
                            "    }",
                            "  }",
                        )
                        body += "\n".join(
                            (
                                "",
                                f"int {call}(",
                                "    MHA_NAMESPACE::device::FmhaFwdArguments const& args) {",
                                *contiguous,
                                f"  return {run_part}, /*PagedKVOnly=*/true{tail}>(args);",
                                "}",
                                "",
                            )
                        )
                        sources.append(
                            write(out_dir / f"decode_{family}_{suffix}.cpp", body)
                        )

            # A branch with split parts also hands its launch to the probe, which runs it with a
            # visitor that only records the split group (select() reaches kernels only via visit).
            replacements = [
                f"return visit(std::integral_constant<int, {index}>{{}}, [&](auto&& visit) {{\n"
                f"{text[begin:end]}\n}});"
                if split_parts[index]
                else f"return visit(std::integral_constant<int, {index}>{{}});"
                for index, (begin, end) in enumerate(spans)
            ]
            body = _split_copy(
                text, struct_name, function, f"h{head_dim}_entry",
                spans, replacements, header,
            )
            select = f"MHA_NAMESPACE::device::detail::{struct_name}_h{head_dim}_entry<{head_dim}>"
            body += "\n".join(
                (
                    "",
                    *(("#include <string_view>", "") if unbuilt else ()),
                    *(
                        f"int {call}(MHA_NAMESPACE::device::FmhaFwdArguments const& args);"
                        for call in dict.fromkeys(
                            call for row in calls for groups in row for call in groups
                        )
                        if call != "nullptr" and not call.startswith("unbuilt_")
                    ),
                    "",
                    *_unbuilt_stubs("MHA_NAMESPACE::device::detail", select, unbuilt),
                    f"int {entry}(MHA_NAMESPACE::device::FmhaFwdArguments const& args) {{",
                    f"  using Select = {select};",
                    "  using Formats = MHA_NAMESPACE::device::detail::FormatList<typename Select::Formats>;",
                    f"  static_assert(Formats::size <= {parts}, \"More data formats than generated "
                    "decode parts: raise the part count of this family in "
                    "csrc/mha/xe_3/tools/mha_build_helper.py\");",
                    "  static constexpr MHA_NAMESPACE::device::detail::FmhaFwdPartEntry "
                    f"parts[{len(calls)}][{parts}][{_SPLIT_GROUPS}] = {{",
                    *(
                        "    {" + ", ".join("{" + ", ".join(groups) + "}" for groups in row) + "},"
                        for row in calls
                    ),
                    "  };",
                    "  int branch = -1;",
                    "  int part = -1;",
                    "  int group = 0;",
                    "  auto record_group = [&](auto config, auto...) {",
                    "    group = MHA_NAMESPACE::device::detail::fmha_fwd_split_group<decltype(config)>::value;",
                    "    return cutlass::Status::kSuccess;",
                    "  };",
                    "  int const found = MHA_NAMESPACE::device::detail::fmha_dispatch_dtype(",
                    "      typename Select::Formats{}, args.dtype_q, args.dtype_kv, args.mma_dtype,",
                    "      [&](auto format) {",
                    "        Select::template select<decltype(format)>(args, [&](auto taken, auto&&... launch) {",
                    "          static_assert(parts[decltype(taken)::value]"
                    "[Formats::template index_of<decltype(format)>()][0] != nullptr,",
                    "                        \"A split label is reachable for a data format whose part the build "
                    "helper skipped: see _decode_label_parts in "
                    "csrc/mha/xe_3/tools/mha_build_helper.py\");",
                    "          static_assert(sizeof...(launch) == 0 || !MHA_NAMESPACE::device::detail::"
                    "has_select_sku1<Select, decltype(format), decltype(record_group)>::value,",
                    "                        \"Causal-split parts run select_sku1, which this probe does not: "
                    "remove the entry from CAUSAL_SPLIT_PARTS in "
                    "csrc/mha/xe_3/tools/mha_build_helper.py\");",
                    "          branch = decltype(taken)::value;",
                    "          (launch(record_group), ...);",
                    "          return cutlass::Status::kSuccess;",
                    "        });",
                    "        part = Formats::template index_of<decltype(format)>();",
                    "        return 0;",
                    "      });",
                    "  if (found != 0)",
                    "    return found;",
                    f"  if (branch < 0 || branch >= {len(calls)} || part < 0)",
                    "    return -1;",
                    "  return MHA_NAMESPACE::device::detail::fmha_fwd_run_split_group(",
                    "      args, parts[branch][part], group);",
                    "}",
                    "",
                )
            )
            sources.append(write(out_dir / f"decode_{family}_h{head_dim}.cpp", body))
            entries.append((head_dim, family, entry))

    registry = [
        "// Generated by setup.py. Do not edit.",
        '#include "mha_fwd_api.hpp"',
        "#include <string_view>",
        "",
        "using Xe3DecodeApiEntry = int (*)(",
        "    MHA_NAMESPACE::device::FmhaFwdArguments const&);",
        "",
    ]
    registry += [
        f"int {entry}(MHA_NAMESPACE::device::FmhaFwdArguments const& args);"
        for _, _, entry in entries
    ]
    registry += [
        "",
        "Xe3DecodeApiEntry find_xe3_decode_api_entry(int head_dim,",
        "                                               char const* family) {",
    ]
    for head_dim, family, entry in entries:
        registry += [
            f'  if (head_dim == {head_dim} && std::string_view(family) == "{family}")',
            f"    return {entry};",
        ]
    registry += ["  return nullptr;", "}", ""]
    sources.append(write(out_dir / "decode_api_registry.cpp", "\n".join(registry)))

    for path in out_dir.glob("*.cpp"):
        if path.resolve() not in expected_paths:
            path.unlink()
    return sources


def get_mha_api_pd_mixed_sources(enabled_head_dims, enabled_dtypes=None):
    """Generate the single-kernel mixed prefill/decode entry points, one TU per data format. A
    format DEEPKLOX_MHA_DTYPES leaves out gets an entry that declines, so the op takes its
    two-launch path."""
    out_dir = ROOT / MHA_API_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    formats = ((128, "fp8_e4m3", "cutlass::float_e4m3_t"), (128, "bf16", "cutlass::bfloat16_t"),
               (256, "bf16", "cutlass::bfloat16_t"))
    sources = []
    expected_paths = set()
    for head_dim, name, element in formats:
        if head_dim not in enabled_head_dims:
            continue
        path = out_dir / f"pd_mixed_{name}_h{head_dim}.cpp"
        body = (
            ("  return MHA_NAMESPACE::device::detail::fmha_fwd_pd_mixed_mono_run<"
             f"{head_dim}, {element}>(args);",)
            if enabled_dtypes is None or name in enabled_dtypes
            else ("  (void)args;", "  return -1;")
        )
        text = "\n".join((
            "// Generated by setup.py. Do not edit.",
            '#include "mha_fwd_api.hpp"',
            '#include "device/pd_mixed/mha_fwd_pd_mixed.hpp"',
            "",
            f"int deepklox_xe3_pd_mixed_{name}_h{head_dim}(",
            "    MHA_NAMESPACE::device::FmhaFwdPdMixedArguments const& args) {",
            *body,
            "}",
            "",
        ))
        if not path.exists() or path.read_text() != text:
            path.write_text(text)
        expected_paths.add(path.resolve())
        GENERATED_MHA_API_FILES.add(str(path))
        sources.append(os.path.relpath(path, ROOT))
    for path in out_dir.glob("pd_mixed_*.cpp"):
        if path.resolve() not in expected_paths:
            path.unlink()
    return sources


def get_sources(
    prefill_enabled,
    decode_enabled,
    head_dims,
    page_sizes,
    varlen_variants,
    paged_variants,
    enabled_dtypes=None,
):
    """(interface_sources, instantiation_sources) of the XE3 MHA kernels."""
    interface_sources = []
    instantiation_sources = []
    has_paged = True in paged_variants and bool(page_sizes)
    api_head_dims = head_dims if has_paged or False in paged_variants else ()
    if prefill_enabled:
        interface_sources.append("csrc/mha/xe_3/mha_prefill_interface.cpp")
        instantiation_sources += get_mha_api_prefill_sources(
            api_head_dims, varlen_variants, enabled_dtypes
        )
    if decode_enabled:
        interface_sources.append("csrc/mha/xe_3/mha_decode_interface.cpp")
        # Varlen decode reads paged KV only.
        instantiation_sources += get_mha_api_decode_sources(
            api_head_dims,
            varlen_variants if has_paged else set(varlen_variants) - {True},
            enabled_dtypes,
        )
    if prefill_enabled and decode_enabled:
        interface_sources.append("csrc/mha/xe_3/mha_pd_mixed_interface.cpp")
        if True in paged_variants and True in varlen_variants:
            instantiation_sources += get_mha_api_pd_mixed_sources(set(head_dims), enabled_dtypes)
    return interface_sources, instantiation_sources


def cleanup_generated_files():
    if GENERATED_MHA_API_FILES:
        shutil.rmtree(ROOT / MHA_API_DIR, ignore_errors=True)
