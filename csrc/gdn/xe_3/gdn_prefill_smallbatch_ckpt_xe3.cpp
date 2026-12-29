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

/* The SmallBatch Stage-2 checkpoint instances, in a translation unit of their
 * own so IGC compiles them separately from the plain v2 prefill kernels. */

#include <sycl/sycl.hpp>

#include "gdn/xe_3/v2/gdn_prefill_smallbatch.hpp"

namespace deepklox::gdn::prefill_sb {

namespace {

template <typename StateT, typename CkptT>
void launch_p2_ckpt(sycl::queue &queue, SmallBatchCkptParams const &p) {
  using K2 = GdnPrefillSmallBatchP2Kernel<StateT, 2, /*Ckpt=*/true, CkptT>;
  sycl::range<3> local(1, 1, K2::kWGSize);
  sycl::range<3> global(static_cast<size_t>(p.batch_size),
                        static_cast<size_t>(p.num_v_heads),
                        static_cast<size_t>(2));
  deepklox::nd_launch(queue, global * local, local, K2{p});
}

} // namespace

void launch_prefill_smallbatch_p2_ckpt(sycl::queue &queue,
                                       SmallBatchCkptParams const &p,
                                       bool bf16_state, bool bf16_ckpt) {
  if (bf16_state) {
    if (bf16_ckpt) {
      launch_p2_ckpt<Bf16, Bf16>(queue, p);
    } else {
      launch_p2_ckpt<Bf16, float>(queue, p);
    }
  } else if (bf16_ckpt) {
    launch_p2_ckpt<float, Bf16>(queue, p);
  } else {
    launch_p2_ckpt<float, float>(queue, p);
  }
}

} // namespace deepklox::gdn::prefill_sb
