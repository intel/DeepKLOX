# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the XE3 MHA build-source generator."""

import shutil
import sys
from pathlib import Path

import pytest

TOOLS_DIR = Path(__file__).resolve().parents[1] / "csrc/mha/xe_3/tools"
sys.path.insert(0, str(TOOLS_DIR))
import mha_build_helper  # noqa: E402


@pytest.fixture
def isolated_generator(monkeypatch, tmp_path):
    generated_files = set(mha_build_helper.GENERATED_MHA_API_FILES)
    mha_build_helper.GENERATED_MHA_API_FILES.clear()
    shutil.copytree(TOOLS_DIR.parent / "device", tmp_path / "csrc/mha/xe_3/device")
    monkeypatch.setattr(mha_build_helper, "ROOT", tmp_path)
    yield tmp_path
    mha_build_helper.GENERATED_MHA_API_FILES.clear()
    mha_build_helper.GENERATED_MHA_API_FILES.update(generated_files)


def _generated(root, sources):
    return {Path(source).name: (root / source).read_text() for source in sources}


def test_prefill_selection_leaves_out_the_parts_of_other_formats(isolated_generator):
    root = isolated_generator
    assert mha_build_helper._selector_formats(
        "csrc/mha/xe_3/device/prefill/mha_fwd_prefill_base.hpp",
        "XeFmhaFwdPrefillBase",
        128,
    ) == ["bf16", "fp8_e5m2", "fp8_e4m3", "fp4_e2m1"]
    everything = _generated(
        root, mha_build_helper.get_mha_api_prefill_sources({128}, {False}, None)
    )
    selected = _generated(
        root,
        mha_build_helper.get_mha_api_prefill_sources(
            {128}, {False}, {"bf16", "fp8_e4m3"}
        ),
    )
    base = lambda files: {name for name in files if "_base_" in name}  # noqa: E731
    assert base(everything) - base(selected) == {
        "prefill_base_h128_f1.cpp",
        "prefill_base_h128_f1_fast.cpp",
        "prefill_base_h128_f3.cpp",
    }
    assert all(
        selected[name] == everything[name]
        for name in selected
        if "_f" in name and name != "prefill_api_registry.cpp"
    )
    entry = selected["prefill_base_h128.cpp"]
    assert "unbuilt_f1" in entry and "unbuilt_f3" in entry
    assert "unbuilt_f0" not in entry and "unbuilt_f2" not in entry
    assert "data format fp8_e5m2 is not built into this binary" in entry
    assert "unbuilt" not in everything["prefill_base_h128.cpp"]
    split = "prefill_mixed_precision_h128_f0_"
    assert any(name.startswith(split) for name in everything)
    assert not any(name.startswith(split) for name in selected)
    assert "unbuilt_f0_" not in selected["prefill_mixed_precision_h128.cpp"]


def test_decode_selection_leaves_out_the_parts_of_other_formats(isolated_generator):
    root = isolated_generator
    everything = _generated(
        root, mha_build_helper.get_mha_api_decode_sources({128}, {False}, None)
    )
    selected = _generated(
        root, mha_build_helper.get_mha_api_decode_sources({128}, {False}, {"bf16"})
    )
    parts = lambda files, suffix: {  # noqa: E731
        name
        for name in files
        if name.startswith("decode_base_") and name.endswith(suffix)
    }
    assert parts(everything, "_f1.cpp") and parts(everything, "_f3.cpp")
    assert (
        not parts(selected, "_f1.cpp")
        | parts(selected, "_f2.cpp")
        | parts(selected, "_f3.cpp")
    )
    assert parts(selected, "_f0.cpp") == parts(everything, "_f0.cpp")
    for suffix in ("_causal.cpp", "_noncausal.cpp"):
        assert parts(everything, "_f1" + suffix)
        assert not parts(selected, "_f1" + suffix)
        assert parts(selected, "_f0" + suffix) == parts(everything, "_f0" + suffix)
    assert "unbuilt_f1" in selected["decode_base_h128.cpp"]
    assert "unbuilt" not in everything["decode_base_h128.cpp"]


def test_selection_keeps_the_hdim256_varlen_label_parts_it_selects(isolated_generator):
    def parts(dtypes):
        sources = mha_build_helper.get_mha_api_decode_sources({256}, {True}, dtypes)
        return {
            Path(source).stem
            for source in sources
            if Path(source).name.startswith("decode_varlen_h256_mixed_")
        }

    selected = {"qbf16_kvfp8_e4m3_mmabf16", "qbf16_kvfp8_e5m2_mmabf16"}
    assert parts(selected) == parts(None)
    assert parts({"bf16"}) == set()
    assert {name.rsplit("_", 1)[1] for name in parts(None)} == {"f9", "f10"}


def test_selection_fails_when_the_data_formats_cannot_be_read(isolated_generator):
    with pytest.raises(ValueError, match="cannot find the data formats"):
        mha_build_helper._selector_formats(
            "csrc/mha/xe_3/device/prefill/mha_fwd_prefill_base.hpp",
            "NoSuchSelector",
            128,
        )


def test_all_formats_do_not_read_the_dispatch_header(isolated_generator):
    (isolated_generator / mha_build_helper.DISPATCH_HEADER).unlink()
    mha_build_helper.get_mha_api_prefill_sources({128}, {False}, None)
    with pytest.raises(FileNotFoundError):
        mha_build_helper.get_mha_api_prefill_sources({128}, {False}, {"bf16"})
