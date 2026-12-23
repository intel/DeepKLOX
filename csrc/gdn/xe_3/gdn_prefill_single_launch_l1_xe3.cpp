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

/* The single launch's G = 3 kL1 instances, in a translation unit of their own
 * (see l1_instances_fit in xe35_single_launch_prefill_kernels.hpp). */

#include <sycl/sycl.hpp>

#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill.hpp"
#include "gdn/kernels/gdn_attention/xe35_single_launch_prefill_kernels.hpp"

namespace deepklox::gdn::single_launch::detail {

void l1_instances_fit(sycl::queue &queue, const sycl::device &dev,
                      bool (&fits)[2]) {
  fits[0] = instance_fits<3, float, false, true>(queue, dev);
  fits[1] = instance_fits<3, T, false, true>(queue, dev);
}

void submit_l1_instance(sycl::queue &queue, PrefillArguments const &a,
                        int wgs) {
  if (a.bf16_state)
    submit_prefill<3, kRingSlots, T, false, true>(queue, a, wgs);
  else
    submit_prefill<3, kRingSlots, float, false, true>(queue, a, wgs);
}

} // namespace deepklox::gdn::single_launch::detail
