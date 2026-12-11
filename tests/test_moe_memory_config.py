# Copyright (C) 2026 Intel Corporation, All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""The MoE grouped GEMM's small / large memory config is detected per device.

moe_gemm picks tiles, the mid-expert window and the BigK rule for the card's
memory config. It must come from the device of the queue the call runs on,
not from device 0 or from whichever device asked first. Every visible device
is checked against its own memory size class (the midpoint of the two
classes' nominal sizes, as the detection's fallback), so on a multi-card box
with mixed classes a shared or misindexed answer fails for one of them.
"""

import pytest
import torch
from deepklox import _C
from deepklox.moe_probe import MemoryConfig

from .mha_test_utils import is_xe3

pytestmark = pytest.mark.skipif(
    not is_xe3() or not hasattr(_C, "_moe_memory_config"),
    reason="the MoE grouped GEMM is Xe3-only and must be compiled in.",
)

_SMALL_TO_LARGE_MIDPOINT_BYTES = (128 + 160) // 2 * (1 << 30)


def _expected_memory_config(device_index):
    total = torch.xpu.get_device_properties(device_index).total_memory
    small = total < _SMALL_TO_LARGE_MIDPOINT_BYTES
    return int(MemoryConfig.SMALL if small else MemoryConfig.LARGE)


def test_memory_config_matches_each_device():
    devices = range(torch.xpu.device_count())
    detected = {i: _C._moe_memory_config(i) for i in devices}
    expected = {i: _expected_memory_config(i) for i in devices}
    assert detected == expected
