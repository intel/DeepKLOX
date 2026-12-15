/*******************************************************************************
********************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Namespace/porting header for the block-sparse FMHA fork.
 *
 * The sparse prefill needs its own copies of the FMHA mainloop and kernel
 * because block-sparse K iteration touches the K-loop inner body. Forking keeps
 * the dense FMHA sources untouched: this header renames the namespace those
 * copies compile into, so a sparse instantiation and a dense instantiation can
 * coexist in one translation unit.
 *
 * Fork baseline: MHA prefill/decode rewrite (#427, main @ 7ff201a2).
 * When the dense sources change, re-check:
 *   - csrc/mha/xe_3/collective/mha_fwd_mainloop.hpp
 *   - csrc/mha/xe_3/kernel/mha_fwd_kernel.hpp
 *******************************************************************************
*******************/
#pragma once

#include "../../register_policy.h"

// Nonzero when compiling for Xe3P (CRI); the sparse fork follows the dense
// sources' CRI-only tile shapes and code paths.
#define INTEL_TARGET_XE35 XPU_ENABLED_XE3P

// Namespace of the block-sparse FMHA copies. Distinct from MHA_NAMESPACE
// (deepklox::mha) so both can be linked into one extension.
#define SPARGE_MHA_NAMESPACE deepklox::sparge::mha
