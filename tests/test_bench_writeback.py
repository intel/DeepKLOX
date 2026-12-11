# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU-only tests for the write-back column helpers in ``benchmarks.utils``.

The device, the probe buffer and the profiler are replaced by fakes, so the tests
check the contracts (when the column is measured, how many calls, which probe read
is charged) without timing anything.
"""

import argparse
import contextlib
from types import SimpleNamespace

import pytest
import torch

from benchmarks import utils

XPU = torch.autograd.DeviceType.XPU
CPU = torch.autograd.DeviceType.CPU


def _args(*argv):
    p = argparse.ArgumentParser()
    utils.add_bench_args(p)
    return p.parse_args(list(argv))


@pytest.fixture
def fake_device(monkeypatch):
    """No device work: synchronize is a no-op, the device context a null one, the
    probe buffer a small CPU tensor and writeback_us a constant. Counts probe-buffer
    requests and write-back measurements."""
    seen = {"probe": 0, "writeback_us": 0}

    def probe(device=None):
        seen["probe"] += 1
        return torch.zeros(2 * 16384)

    def writeback_us(device=None):
        seen["writeback_us"] += 1
        return 1.5

    monkeypatch.setattr(utils, "_profiler_available", lambda: True)
    monkeypatch.setattr(utils, "_device_index", lambda device: 0)
    monkeypatch.setattr(torch.xpu, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(torch.xpu, "device", lambda *a, **k: contextlib.nullcontext())
    monkeypatch.setattr(utils, "_probe_buffer", probe)
    monkeypatch.setattr(utils, "writeback_us", writeback_us)
    return seen


@pytest.mark.parametrize(
    "argv",
    [
        (),
        ("--timer", "graph"),
        ("--l2-flush", "clean", "--hot-l2"),
        ("--l2-flush", "clean", "--timer", "graph"),
    ],
    ids=["dirty", "dirty-graph", "clean-hot", "clean-graph"],
)
def test_no_column_outside_clean_sweep(fake_device, argv):
    args = _args(*argv)
    calls = []
    assert not utils.writeback_measured(args)
    assert utils.writeback_bytes(args) == 0
    assert utils.writeback_calls(lambda: calls.append(1), args, iters=5) == []
    assert calls == [] and fake_device == {"probe": 0, "writeback_us": 0}


def test_no_column_without_xpu_profiler(fake_device, monkeypatch):
    monkeypatch.setattr(utils, "_profiler_available", lambda: False)
    args = _args("--l2-flush", "clean")
    assert not utils.writeback_measured(args)
    assert utils.writeback_bytes(args) == 0
    assert utils.writeback_calls(lambda: None, args, iters=5) == []
    assert fake_device == {"probe": 0, "writeback_us": 0}


@pytest.mark.parametrize("timer", ["event", "profiler"])
def test_clean_measures_each_call(fake_device, timer):
    args = _args("--l2-flush", "clean", "--timer", timer)
    calls = []
    assert utils.writeback_measured(args)
    assert utils.writeback_bytes(args) == utils.WRITEBACK_PROBE_BYTES
    assert utils.writeback_calls(lambda: calls.append(1), args, iters=5) == [1.5] * 5
    assert len(calls) == 5 and fake_device["writeback_us"] == 5
    assert fake_device["probe"] == 5  # the default pre-step reads the probe buffer


@pytest.mark.parametrize(
    "iters, want", [(3, 3), (0, utils.WRITEBACK_CALLS), (50, utils.WRITEBACK_CALLS)]
)
def test_call_count_is_capped(fake_device, iters, want):
    args = _args("--l2-flush", "clean")
    assert len(utils.writeback_calls(lambda: None, args, iters=iters)) == want


def test_each_measurement_follows_its_pre_step_and_call(fake_device, monkeypatch):
    log = []
    monkeypatch.setattr(utils, "writeback_us", lambda device=None: log.append("measure") or 0.0)
    utils.writeback_calls(
        lambda: log.append("call"), _args("--l2-flush", "clean"), iters=2,
        pre=lambda: log.append("pre"),
    )
    assert log == ["pre", "call", "measure"] * 2


def _kernel(start, us, device_type=XPU):
    return SimpleNamespace(
        device_type=device_type, time_range=SimpleNamespace(start=start, elapsed_us=lambda: us)
    )


class _FakeProfile:
    """Stands in for ``torch.profiler.profile``: records nothing and returns the
    given events."""

    def __init__(self, events):
        self._events = events

    def __call__(self, *args, **kwargs):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def events(self):
        return self._events


@pytest.fixture
def fake_probe(monkeypatch):
    monkeypatch.setattr(torch.xpu, "synchronize", lambda *a, **k: None)
    monkeypatch.setattr(utils, "_probe_buffer", lambda device=None: torch.zeros(2 * 16384))

    def use(events):
        monkeypatch.setattr(torch.profiler, "profile", _FakeProfile(events))

    return use


def test_writeback_is_first_read_minus_second(fake_probe):
    # Two kernels per read, listed out of order: the reads are told apart by start
    # time, and host events do not count.
    fake_probe([
        _kernel(310, 150.0), _kernel(0, 100.0), _kernel(50, 999.0, CPU),
        _kernel(300, 150.0), _kernel(10, 240.0),
    ])
    assert utils.writeback_us() == pytest.approx(340.0 - 300.0)


def test_writeback_can_be_negative(fake_probe):
    fake_probe([_kernel(0, 290.0), _kernel(400, 300.0)])
    assert utils.writeback_us() == pytest.approx(-10.0)


@pytest.mark.parametrize("n", [0, 1, 3])
def test_writeback_needs_an_even_kernel_count(fake_probe, n):
    fake_probe([_kernel(i, 1.0) for i in range(n)])
    with pytest.raises(RuntimeError, match="XPU kernels"):
        utils.writeback_us()


def test_median_and_cell():
    assert utils.writeback_median([]) is None
    assert utils.writeback_median([3.0, -1.0, 2.0]) == 2.0
    assert utils.writeback_median([4.0, 1.0, 2.0, 3.0]) == 2.5
    assert utils.writeback_cell(None) == "-"
    assert utils.writeback_cell(None, "7.2f") == "      -"
    assert utils.writeback_cell(1.234, "7.2f") == "   1.23"


@pytest.mark.parametrize(
    "argv, rotates, want",
    [
        ((), False, "dirty"),
        (("--l2-flush", "clean"), False, "clean"),
        (("--hot-l2",), False, "hot"),
        (("--timer", "graph"), False, "hot"),
        (("--timer", "graph"), True, "rotation"),
        (("--timer", "graph", "--hot-l2"), True, "hot"),
    ],
)
def test_l2_state(argv, rotates, want):
    assert utils.l2_state(_args(*argv), rotates_inputs=rotates) == want
