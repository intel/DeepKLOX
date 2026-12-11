/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Prefill tail seeding for the kpool sparse indexer.
//
// SYCL port of `_kpool_tail_seed_kernel` / `kpool_seed_tail_cache`. Copies each
// prefill token that falls in its request's trailing (incomplete) pool into
// that request's paged tail block, so a later decode step can complete the
// pool.
//
// The "is this token in the last kpool tokens of its request" test is the
// Triton one, and its integer semantics are load-bearing: the token `kpool`
// ahead is read with a negative sentinel for out-of-range, and only
// non-negative slots are divided, because Triton's `//` truncates toward zero
// while torch's floors. A negative `ahead` therefore must NOT be divided -- it
// is treated as "different block", marking this token as a tail token.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"
#include "kpool_common.h"
#include "kpool_interface.h"

#if defined(__clang__)
#pragma clang diagnostic ignored "-Wpass-failed"
#endif

namespace {

using deepklox::kpool::aligned_vec;
using deepklox::kpool::bf16;
using deepklox::kpool::check_same_xpu;
using deepklox::kpool::check_xe3p;
using deepklox::kpool::check_index_dtype;
using deepklox::kpool::check_tail_cache;
using deepklox::kpool::ELEMS_PER_LANE;
using deepklox::kpool::HEAD_DIM;
using deepklox::kpool::rows_vector_ready;
using deepklox::kpool::SG_SIZE;

template <int GrfSize> class KpoolSeedTailKernel;

static constexpr int SG_PER_WG = 16;
static constexpr int WG_SIZE = SG_PER_WG * SG_SIZE;

} // namespace

template <int GrfSize>
void launch_kpool_seed_tail(
    sycl::queue &queue, const bf16 *__restrict key, int64_t key_row_stride,
    const bf16 *__restrict score, int64_t score_row_stride,
    const int32_t *__restrict tslot, bf16 *__restrict tail, int64_t n_tokens,
    int kpool, int64_t tail_block_elems, int64_t tail_score_off) {
  namespace syclex = sycl::ext::oneapi::experimental;

  const int64_t num_wgs = (n_tokens + SG_PER_WG - 1) / SG_PER_WG;
  sycl::range<1> global(static_cast<size_t>(num_wgs) * WG_SIZE);
  sycl::range<1> local(WG_SIZE);

    using vec_bf16_t = aligned_vec<bf16, ELEMS_PER_LANE>;

      struct Kernel {
        const bf16 *__restrict key;
        int64_t key_row_stride;
        const bf16 *__restrict score;
        int64_t score_row_stride;
        const int32_t *__restrict tslot;
        bf16 *__restrict tail;
        int64_t n_tokens;
        int kpool;
        int64_t tail_block_elems;
        int64_t tail_score_off;

        auto get(syclex::properties_tag) const {
          return syclex::properties{syclex::sub_group_size<SG_SIZE>,
                                    DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<1> it) const {
          const int tid = static_cast<int>(it.get_local_id(0));
          const int lane = tid % SG_SIZE;
          const int64_t i =
              static_cast<int64_t>(it.get_group(0)) * SG_PER_WG + tid / SG_SIZE;
          if (i >= n_tokens)
            return;

          const int64_t t = static_cast<int64_t>(tslot[i]);
          if (t < 0)
            return;
          const int64_t blk = t / kpool; // t >= 0, so truncation == floor

          // Out of range reads as the negative sentinel, which can never match
          // a real block id -- so the last kpool tokens of the batch are all
          // tail tokens.
          const int64_t ahead = (i + kpool < n_tokens)
                                    ? static_cast<int64_t>(tslot[i + kpool])
                                    : -1;
          if (ahead >= 0 && ahead / kpool == blk)
            return;

          const int d0 = lane * ELEMS_PER_LANE;
          const int64_t base =
              blk * tail_block_elems + (t % kpool) * HEAD_DIM + d0;

          *reinterpret_cast<vec_bf16_t *>(tail + base) =
              *reinterpret_cast<const vec_bf16_t *>(key + i * key_row_stride +
                                                    d0);
          *reinterpret_cast<vec_bf16_t *>(tail + base + tail_score_off) =
              *reinterpret_cast<const vec_bf16_t *>(score +
                                                    i * score_row_stride + d0);
        }
      };
      deepklox::nd_launch<KpoolSeedTailKernel<GrfSize>>(
          queue, sycl::nd_range<1>(global, local),
          Kernel{key, key_row_stride, score, score_row_stride, tslot, tail,
                 n_tokens, kpool, tail_block_elems, tail_score_off});
}

void kpool_seed_tail_cache(const at::Tensor &tail_kv_cache,
                           const at::Tensor &key, const at::Tensor &gate_score,
                           const at::Tensor &tslot, int64_t kpool) {
  constexpr const char *op = "kpool_seed_tail_cache";
  check_same_xpu(op, key, {&tail_kv_cache, &gate_score, &tslot});
  check_xe3p(op, key);
  check_index_dtype(op, tslot, "tslot");
  TORCH_CHECK(kpool > 0, op, ": kpool must be positive");
  check_tail_cache(op, tail_kv_cache, kpool);
  TORCH_CHECK(key.scalar_type() == at::kBFloat16, op, ": key must be bfloat16");
  TORCH_CHECK(gate_score.scalar_type() == at::kBFloat16, op,
              ": gate_score must be bfloat16");
  TORCH_CHECK(key.dim() == 2 && key.size(1) == HEAD_DIM, op,
              ": key must be [n_tokens, 128]");
  TORCH_CHECK(key.sizes() == gate_score.sizes(), op,
              ": gate_score shape mismatch");
  TORCH_CHECK(tslot.dim() == 1, op, ": tslot must be [n_tokens]");

  // Make the tensors' device current, so the current stream used below is
  // theirs. The PyTorch dispatcher inserts such a guard automatically for
  // registered ops, but these are plain pybind11 entry points and get none.
  const c10::DeviceGuard device_guard(key.device());

  const int64_t n_tokens = tslot.size(0);
  if (n_tokens == 0)
    return;
  TORCH_CHECK(key.size(0) >= n_tokens, op,
              ": key has fewer rows than tslot has entries");

  // Rows may be strided: the indexer hands in row slices of wider projections,
  // and copying them would cost two full-batch copies per prefill.
  auto tslot_c = tslot.to(at::kInt).contiguous();
  auto key_c = rows_vector_ready(key) ? key : key.contiguous();
  auto score_c =
      rows_vector_ready(gate_score) ? gate_score : gate_score.contiguous();

  auto &queue = c10::xpu::getCurrentXPUStream().queue();

#define RUN_KPOOL_SEED(GRF_SIZE)                                               \
  launch_kpool_seed_tail<GRF_SIZE>(                                            \
      queue, reinterpret_cast<const bf16 *>(key_c.data_ptr()),                 \
      key_c.stride(0), reinterpret_cast<const bf16 *>(score_c.data_ptr()),     \
      score_c.stride(0), tslot_c.data_ptr<int32_t>(),                          \
      reinterpret_cast<bf16 *>(tail_kv_cache.data_ptr()), n_tokens,            \
      static_cast<int>(kpool), tail_kv_cache.stride(0),                        \
      tail_kv_cache.stride(1))

  if (is_xe3p_arch()) {
    RUN_KPOOL_SEED(256);
  } else {
    TORCH_CHECK(false, "kpool_seed_tail_cache: unsupported GPU architecture");
  }

#undef RUN_KPOOL_SEED
}

template void launch_kpool_seed_tail<256>(sycl::queue &, const bf16 *,
                                                 int64_t, const bf16 *, int64_t,
                                                 const int32_t *, bf16 *,
                                                 int64_t, int, int64_t,
                                                 int64_t);
