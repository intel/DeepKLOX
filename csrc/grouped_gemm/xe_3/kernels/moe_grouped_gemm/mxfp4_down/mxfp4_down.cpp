// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
#include "mxfp4_down.h"

#include <c10/xpu/XPUStream.h>

#include <algorithm>

#include "kernel/xe_moe_greedy_plan.hpp"
#include "runner/greedy_dispatch.hpp"
#include "runner/greedy_mxfp4_traits.hpp"

namespace deepklox::moe::mxfp4_down {

template <GreedyDtype Dtype>
static void launch(const MoeDevice& device, const at::Tensor& A, const at::Tensor& B, const void* sa,
                   const void* sb, at::Tensor& output, const at::Tensor& counts,
                   int64_t N, int64_t K, int64_t num_experts, int64_t num_tokens_hint,
                   int b_k) {
  sycl::queue& queue = at::xpu::getCurrentXPUStream(A.device().index()).queue();
  const int64_t total_rows = A.size(0);
  // An expert holds at most total_rows rows, so the hint fits an int.
  const int num_tokens = int(std::min(num_tokens_hint, total_rows));
  // No counter when the decode kernel takes the launch.
  const bool dynamic =
      !mxfp4_decode_takes(Dtype, int(N), int(K), int(num_experts), total_rows,
                          num_tokens, false, false) &&
      greedy_wants_dynamic<Dtype>(device, int(N), int(K), int(num_experts), total_rows,
                                  num_tokens);
  // Tile handout counter: zeroed, one per launch.
  at::Tensor counter_buf;
  if (dynamic) counter_buf = at::zeros({1}, A.options().dtype(at::kInt));
  int32_t* counter = dynamic ? counter_buf.data_ptr<int32_t>() : nullptr;
  GreedyArguments args{};
  args.a = A.data_ptr();
  args.sa = sa;
  args.b = B.data_ptr();
  args.sb = sb;
  args.bias = nullptr;
  args.d = output.data_ptr();
  args.counts = counts.data_ptr<int>();
  args.n = int(N);
  args.k = int(K);
  args.groups = int(num_experts);
  args.total_rows = total_rows;
  args.tile_counter = counter;
  args.dynamic_scheduler = dynamic;
  args.stream_d = false;
  args.b_k = b_k;
  // DeepKLOX A-scale surface: per-expert blocks padded to 64 bytes.
  args.scale_k = int((K + 31) / 32);
  args.scale_align = 64;
  args.device = device;
  launch_greedy<Dtype>(queue, args, num_tokens);
}

bool run(const MoeDevice& device, const at::Tensor& A, const at::Tensor& B, const at::Tensor& a_scale,
         const at::Tensor& b_scale, at::Tensor& output, const at::Tensor& counts,
         int64_t N, int64_t K, int64_t num_experts, int64_t num_tokens, int sb_pitch) {
  if (sb_pitch != N || K > N) return false;
  // The port's launchers keep a per-expert plan in local memory (decode_shared_bytes, the
  // largest, plus two claim slots); past the device's local memory DeepKLOX's kernels run.
  if (int64_t(greedy::decode_shared_bytes(int(num_experts)) + 2 * sizeof(int32_t)) >
      device.local_mem_bytes)
    return false;
  // DeepKLOX's kernels take the prefill launches (kTinyMaxRows+ rows an expert)
  // the port would run on its 512-wide kernels with mid tiles (K >= MinK).
  if (K >= GreedyTraits<GreedyDtype::MXFP4W2>::MinK && !greedy::is_decode_shape(A.size(0)) &&
      A.size(0) >= num_experts * greedy::kTinyMaxRows)
    return false;
  // b_k is the logical K (two e2m1 a byte).
  launch<GreedyDtype::MXFP4W2>(device, A, B, a_scale.data_ptr(), b_scale.data_ptr(), output, counts,
                               N, K, num_experts, num_tokens, 2 * int(B.size(2)));
  return true;
}

}  // namespace deepklox::moe::mxfp4_down
