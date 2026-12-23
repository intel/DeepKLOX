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
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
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
 * Fast native gate-math and 16-lane sub-group reduction helpers shared across
 * the Xe3P v2 GDN kernels (prefill, decode SLM-RMW, and StepDpas).
 **************************************************************************************************/
#pragma once

#include "gdn/kernels/gdn_decode/xe35_gdn_gate_math.hpp"

namespace deepklox::gdn::detail::gate_math {

CUTE_DEVICE float fast_expf(float x) {
  return sycl::native::exp2(x * 1.44269504088896340736f);
}

CUTE_DEVICE float fast_logf(float x) {
  return sycl::native::log2(x) * 0.69314718055994530942f;
}

CUTE_DEVICE float fast_softplus(float x, float beta, float thr) {
  const float bx = x * beta;
  return (bx > thr) ? x : (sycl::log1p(sycl::exp(bx)) / beta);
}

CUTE_DEVICE float fast_sigmoid(float x) {
  const float z = fast_expf(-sycl::fabs(x));
  const float r = sycl::native::recip(1.0f + z);
  return (x >= 0.0f) ? r : (z * r);
}

template <class SubGroup>
CUTE_DEVICE float sg16_reduce_sum(SubGroup const &sg, float x) {
  x += sycl::permute_group_by_xor(sg, x, 8u);
  x += sycl::permute_group_by_xor(sg, x, 4u);
  x += sycl::permute_group_by_xor(sg, x, 2u);
  x += sycl::permute_group_by_xor(sg, x, 1u);
  return x;
}

} // namespace deepklox::gdn::detail::gate_math
