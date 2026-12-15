/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

// Qwen sparse attention (QSA) -- target-architecture policy.
//
// QSA runs on Xe3P only.
//
// GRF-per-thread is set per kernel rather than inherited from the module-wide
// -cl-intel-*-GRF-per-thread link option; the indexer picks one of the two
// sizes below from its accumulator footprint, and the attention kernels set
// their own (qsa_attn::kGrfSize).

#include <c10/xpu/XPUFunctions.h>
#include <torch/all.h>

#include "../utils.h"

namespace FLASH_NAMESPACE {

inline void qsa_check_device_arch(const char *op) {
  static thread_local int validated_device = -1;
  const int device = static_cast<int>(c10::xpu::current_device());
  if (device == validated_device)
    return;

  TORCH_CHECK(is_xe3p_arch(device), op,
              ": this binary contains Xe3P QSA kernels, but the current "
              "device is not Xe3P");
  validated_device = device;
}

} // namespace FLASH_NAMESPACE
