/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <optional>

#include <sycl/sycl.hpp>
#include <torch/all.h>

#include "../../namespace_config.h"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill.hpp"

namespace FLASH_NAMESPACE::gdn_xe3 {

/* Whether with_conv's conv-then-prefill route of plan `a` runs the conv
 * inside the single launch (run_conv_in_single_launch): unforced, on the short
 * sequences its cells take (gdn_prefill_single_launch_conv_xe3.cpp); forced
 * (launch_mode="single"), only under DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH=1. That
 * env, read per call for tests, forces it on (1) or off (0) in either mode. */
bool conv_in_single_launch_pays_off(
    const deepklox::gdn::single_launch::PrefillArguments &a, bool forced);

/* Whether DEEPKLOX_GDN_CONV_IN_SINGLE_LAUNCH turns the fused kernel on. */
bool conv_in_single_launch_forced_on();

/* The conv-then-prefill route of plan `a` in one launch: causal_conv1d_fn
 * over x (rolling conv_states) feeding the single-launch prefill, the gates
 * read from mixed_ba. Returns false, launching nothing, where it does not
 * cover the problem: V/K ratio 2, width 4, bf16 x / mixed_ba / conv_states,
 * x on a 64 B line with a 16 B row pitch. */
bool run_conv_in_single_launch(
    sycl::queue &queue, const deepklox::gdn::single_launch::PrefillArguments &a,
    const at::Tensor &x, const at::Tensor &weight,
    const std::optional<at::Tensor> &weight_tap_major,
    const std::optional<at::Tensor> &bias, const at::Tensor &mixed_ba,
    at::Tensor &conv_states, const std::optional<at::Tensor> &cache_indices,
    const std::optional<at::Tensor> &has_initial_state, bool use_silu);

} // namespace FLASH_NAMESPACE::gdn_xe3
