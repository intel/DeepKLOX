/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <c10/util/Exception.h>

#include <cstdlib>
#include <string>

#include "namespace_config.h"

namespace FLASH_NAMESPACE {

// DEEPKLOX_KDA_PREFILL_BACKEND selects the KDA prefill backend:
//   unset              Xe3P FlashKDA (as "flashkda") when the call is
//                      eligible, else the "default" dispatch
//   "default"          dispatcher defaults (hierarchical C16 on Xe3P)
//   "flashkda"         Xe3P FlashKDA (single-pass streaming kernel for short
//                      D=128 batches with total_tokens <= batches * 16 and no
//                      checkpoints; fused FlashKDA kernel otherwise)
//   "flashkda_fused"   Xe3P FlashKDA, single fused kernel
//   "flashkda_decomp"  Xe3P FlashKDA, two-stage (K1' then K2') kernels
// An explicit FlashKDA selection never falls back: an ineligible call raises.
enum class KdaPrefillBackend { kAuto, kDefault, kFlashKda, kFlashKdaFused,
                               kFlashKdaDecomp };

inline KdaPrefillBackend kda_prefill_backend() {
  const char* env = std::getenv("DEEPKLOX_KDA_PREFILL_BACKEND");
  const std::string name = env == nullptr ? "" : env;
  if (name.empty()) {
    return KdaPrefillBackend::kAuto;
  }
  if (name == "default") {
    return KdaPrefillBackend::kDefault;
  }
  if (name == "flashkda") {
    return KdaPrefillBackend::kFlashKda;
  }
  if (name == "flashkda_fused") {
    return KdaPrefillBackend::kFlashKdaFused;
  }
  if (name == "flashkda_decomp") {
    return KdaPrefillBackend::kFlashKdaDecomp;
  }
  TORCH_CHECK(false, "DEEPKLOX_KDA_PREFILL_BACKEND=", name,
              " is not one of default, flashkda, flashkda_fused, "
              "flashkda_decomp");
}

// True for an explicit (strict) FlashKDA selection.
inline bool is_flashkda_backend(KdaPrefillBackend backend) {
  return backend != KdaPrefillBackend::kAuto &&
         backend != KdaPrefillBackend::kDefault;
}

}  // namespace FLASH_NAMESPACE
