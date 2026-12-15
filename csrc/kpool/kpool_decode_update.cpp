/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Batched decode-step kpool update for the GLM-5.3-Flash sparse indexer.
//
// SYCL port of `_kpool_decode_update_batched_kernel` /
// `kpool_decode_update_and_maybe_write_cache_batched`. This runs on every
// decode step of every sparse layer and is the hottest of the kpool ops.
//
// Mapping: one 16-lane sub-group per request, looping over that request's
// `next_n` tokens **in position order**. The order is a correctness
// requirement, not a scheduling preference: a token that completes a pool
// reads tail-ring slots that earlier tokens of the same request stashed during
// this very launch. Because a lane only ever touches its own 8 head-dimension
// lanes of the ring, the read-after-write is a per-work-item dependency
// through one pointer and is ordered by program order -- no barrier, and no
// cross-lane communication, is needed for it. (The Hadamard rotation still
// uses sub-group shuffles, but that happens after the ring reads.)
//
// Do NOT flatten this into a token-parallel launch.
//
// Two gating subtleties are carried over verbatim from the Triton source,
// where both were bug fixes:
//
//   * `stash_valid` is token-granular (`pos >= 0 && tail_slot >= 0`) while
//     `pos_valid` is pool-granular (it keys off `slot_mapping`, which is only
//     meaningful on a pool's last token). The ring stash must use
//     `stash_valid`; gating it on `pos_valid` drops every intra-pool token, so
//     a decode-built pool would compress stale prefill-seeded ring entries.
//   * The tail block is derived from THIS token's `tail_slot`, clamped at 0. A
//     padded entry carries a negative sentinel, and reading the block from
//     token 0 instead would poison every token's base address.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include <limits>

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
using deepklox::kpool::check_ape;
using deepklox::kpool::check_kv_cache;
using deepklox::kpool::check_same_xpu;
using deepklox::kpool::check_xe3p;
using deepklox::kpool::check_index_dtype;
using deepklox::kpool::check_tail_cache;
using deepklox::kpool::ELEMS_PER_LANE;
using deepklox::kpool::HEAD_DIM;
using deepklox::kpool::rows_vector_ready;
using deepklox::kpool::SG_SIZE;

template <int GrfSize> class KpoolDecodeUpdateKernel;

static constexpr int SG_PER_WG = 8;
static constexpr int WG_SIZE = SG_PER_WG * SG_SIZE;

} // namespace

template <int GrfSize>
void launch_kpool_decode_update(
    sycl::queue &queue, uint8_t *__restrict cache, bf16 *__restrict tail,
    const int32_t *__restrict tail_slot_mapping, const bf16 *__restrict key,
    int64_t key_stride_b, int64_t key_stride_t,
    const bf16 *__restrict slot_score, int64_t ss_stride_b, int64_t ss_stride_t,
    const float *__restrict ape, const int32_t *__restrict slot_mapping,
    const int32_t *__restrict positions, int64_t num_requests, int next_n,
    int pool_size, int page_size, int64_t bytes_per_page,
    int64_t tail_block_elems, int64_t tail_score_off, bool round_scale) {
  namespace syclex = sycl::ext::oneapi::experimental;

  const int64_t num_wgs = (num_requests + SG_PER_WG - 1) / SG_PER_WG;
  sycl::range<1> global(static_cast<size_t>(num_wgs) * WG_SIZE);
  sycl::range<1> local(WG_SIZE);

  const int64_t scale_byte_off = static_cast<int64_t>(page_size) * HEAD_DIM;

    using vec_bf16_t = aligned_vec<bf16, ELEMS_PER_LANE>;
    using vec_u8_t = aligned_vec<uint8_t, ELEMS_PER_LANE>;

      struct Kernel {
        uint8_t *__restrict cache;
        bf16 *__restrict tail;
        const int32_t *__restrict tail_slot_mapping;
        const bf16 *__restrict key;
        int64_t key_stride_b;
        int64_t key_stride_t;
        const bf16 *__restrict slot_score;
        int64_t ss_stride_b;
        int64_t ss_stride_t;
        const float *__restrict ape;
        const int32_t *__restrict slot_mapping;
        const int32_t *__restrict positions;
        int64_t num_requests;
        int next_n;
        int pool_size;
        int page_size;
        int64_t bytes_per_page;
        int64_t tail_block_elems;
        int64_t tail_score_off;
        int64_t scale_byte_off;
        bool round_scale;

        auto get(syclex::properties_tag) const {
          return syclex::properties{syclex::sub_group_size<SG_SIZE>,
                                    DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<1> it) const {
          auto sg = it.get_sub_group();
          const int tid = static_cast<int>(it.get_local_id(0));
          const int lane = tid % SG_SIZE;
          const int64_t req =
              static_cast<int64_t>(it.get_group(0)) * SG_PER_WG + tid / SG_SIZE;
          if (req >= num_requests)
            return;

          const int d0 = lane * ELEMS_PER_LANE;

          // Sequential over this request's tokens -- see the file header.
          for (int t = 0; t < next_n; ++t) {
            const int64_t idx = req * next_n + t;
            const int32_t cache_loc = slot_mapping[idx];
            const int32_t pos = positions[idx];
            const int32_t safe_pos = pos > 0 ? pos : 0;
            const bool pos_valid = (cache_loc >= 0) && (pos >= 0);

            const int slot = static_cast<int>(safe_pos % pool_size);
            const int32_t tail_slot = tail_slot_mapping[idx];
            const int64_t block =
                static_cast<int64_t>(tail_slot > 0 ? tail_slot : 0) / pool_size;
            const int64_t block_base = block * tail_block_elems;
            const bool stash_valid = (pos >= 0) && (tail_slot >= 0);

            const auto kv = *reinterpret_cast<const vec_bf16_t *>(
                key + req * key_stride_b + t * key_stride_t + d0);
            const auto sv = *reinterpret_cast<const vec_bf16_t *>(
                slot_score + req * ss_stride_b + t * ss_stride_t + d0);

            if (pos_valid && slot == pool_size - 1) {
              // A completing pool is aligned to a pool_size boundary, so its
              // ring slot for offset `ps` is simply `ps`.
              float max_score[ELEMS_PER_LANE];
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i)
                max_score[i] = -std::numeric_limits<float>::infinity();

              for (int ps = 0; ps < pool_size; ++ps) {
                const bool is_current = (ps == slot);
                const auto sb = *reinterpret_cast<const vec_bf16_t *>(
                    tail + block_base + tail_score_off + static_cast<int64_t>(ps) * HEAD_DIM + d0);
                const int64_t ao = static_cast<int64_t>(ps) * HEAD_DIM + d0;
#pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                  const float s =
                      static_cast<float>(is_current ? sv.val[i] : sb.val[i]) +
                      ape[ao + i];
                  max_score[i] = sycl::fmax(max_score[i], s);
                }
              }

              float acc[ELEMS_PER_LANE];
              float denom[ELEMS_PER_LANE];
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                acc[i] = 0.0f;
                denom[i] = 0.0f;
              }

              for (int ps = 0; ps < pool_size; ++ps) {
                const bool is_current = (ps == slot);
                const auto sb = *reinterpret_cast<const vec_bf16_t *>(
                    tail + block_base + tail_score_off + static_cast<int64_t>(ps) * HEAD_DIM + d0);
                const auto kb = *reinterpret_cast<const vec_bf16_t *>(
                    tail + block_base + static_cast<int64_t>(ps) * HEAD_DIM + d0);
                const int64_t ao = static_cast<int64_t>(ps) * HEAD_DIM + d0;
#pragma unroll
                for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                  const float s =
                      static_cast<float>(is_current ? sv.val[i] : sb.val[i]) +
                      ape[ao + i];
                  const float p = sycl::exp(s - max_score[i]);
                  denom[i] += p;
                  acc[i] +=
                      static_cast<float>(is_current ? kv.val[i] : kb.val[i]) *
                      p;
                }
              }

              float v[ELEMS_PER_LANE];
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i)
                v[i] = acc[i] / denom[i];

              uint8_t qb[ELEMS_PER_LANE];
              const float scale = deepklox::kpool::rotate_and_quantize(
                  v, qb, sg, lane, round_scale, /*pre_round=*/true);

              const int64_t loc = static_cast<int64_t>(cache_loc);
              uint8_t *page_base = cache + (loc / page_size) * bytes_per_page;
              const int64_t off = loc % page_size;

              vec_u8_t out;
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i)
                out.val[i] = qb[i];
              *reinterpret_cast<vec_u8_t *>(page_base + off * HEAD_DIM + d0) =
                  out;
              if (lane == 0) {
                *reinterpret_cast<float *>(page_base + scale_byte_off +
                                           off * 4) = scale;
              }
            }

            // Stash AFTER any completion read, so the completion sees prior
            // tokens' stashes plus this token's own key/score (via
            // `is_current`), and this token is left for future pools. Order
            // matches the Triton kernel.
            if (stash_valid) {
              const int64_t base = block_base + static_cast<int64_t>(slot) * HEAD_DIM + d0;
              *reinterpret_cast<vec_bf16_t *>(tail + base) = kv;
              *reinterpret_cast<vec_bf16_t *>(tail + base + tail_score_off) =
                  sv;
            }
          }
        }
      };
      deepklox::nd_launch<KpoolDecodeUpdateKernel<GrfSize>>(
          queue, sycl::nd_range<1>(global, local),
          Kernel{cache, tail, tail_slot_mapping, key, key_stride_b,
                 key_stride_t, slot_score, ss_stride_b, ss_stride_t, ape,
                 slot_mapping, positions, num_requests, next_n, pool_size,
                 page_size, bytes_per_page, tail_block_elems, tail_score_off,
                 scale_byte_off, round_scale});
}

void kpool_decode_update_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &tail_kv_cache,
    const at::Tensor &tail_slot_mapping, const at::Tensor &key,
    const at::Tensor &slot_score, const at::Tensor &ape,
    const at::Tensor &slot_mapping, const at::Tensor &positions,
    int64_t pool_size, bool round_scale) {
  constexpr const char *op = "kpool_decode_update_and_write_cache";
  check_same_xpu(op, key,
                 {&kv_cache, &tail_kv_cache, &tail_slot_mapping, &slot_score,
                  &ape, &slot_mapping, &positions});
  check_xe3p(op, key);
  check_index_dtype(op, tail_slot_mapping, "tail_slot_mapping");
  check_index_dtype(op, slot_mapping, "slot_mapping");
  check_index_dtype(op, positions, "positions");
  check_ape(op, ape, pool_size);
  check_kv_cache(op, kv_cache);
  check_tail_cache(op, tail_kv_cache, pool_size);
  TORCH_CHECK(key.dim() == 3 && key.size(2) == HEAD_DIM, op,
              ": key must be [B, N, 128]");
  TORCH_CHECK(key.scalar_type() == at::kBFloat16, op, ": key must be bfloat16");
  TORCH_CHECK(slot_score.scalar_type() == at::kBFloat16, op,
              ": slot_score must be bfloat16");
  TORCH_CHECK(slot_score.sizes() == key.sizes(), op,
              ": slot_score shape mismatch");

  const int64_t num_requests = key.size(0);
  const int64_t next_n = key.size(1);
  auto check_bn = [&](const at::Tensor &t, const char *name) {
    TORCH_CHECK(t.dim() == 2 && t.size(0) == num_requests &&
                    t.size(1) == next_n,
                op, ": ", name, " must be [B, N]");
  };
  check_bn(tail_slot_mapping, "tail_slot_mapping");
  check_bn(slot_mapping, "slot_mapping");
  check_bn(positions, "positions");

  // Make the tensors' device current, so the current stream used below is
  // theirs. The PyTorch dispatcher inserts such a guard automatically for
  // registered ops, but these are plain pybind11 entry points and get none.
  const c10::DeviceGuard device_guard(key.device());
  if (num_requests == 0 || next_n == 0)
    return;

  // The kernel indexes the int tensors as `req * next_n + t`, so they must be
  // row-major contiguous. Callers pass either a view of a contiguous slice or
  // a freshly scattered tensor, making these no-ops.
  auto tsm_c = tail_slot_mapping.to(at::kInt).contiguous();
  auto sm_c = slot_mapping.to(at::kInt).contiguous();
  auto pos_c = positions.to(at::kInt).contiguous();
  auto ape_c = ape.contiguous();

  // The head dimension is read with 16-byte vector loads. Every real caller
  // already satisfies this (a [B, N, 128] view of a contiguous slice, or a
  // freshly scattered tensor); the copy is a guard, not a hot path.
  auto key_c = rows_vector_ready(key) ? key : key.contiguous();
  auto ss_c =
      rows_vector_ready(slot_score) ? slot_score : slot_score.contiguous();

  const int page_size = static_cast<int>(kv_cache.size(1));
  auto &queue = c10::xpu::getCurrentXPUStream().queue();

#define RUN_KPOOL_DECODE(GRF_SIZE)                                             \
  launch_kpool_decode_update<GRF_SIZE>(                                        \
      queue, reinterpret_cast<uint8_t *>(kv_cache.data_ptr()),                 \
      reinterpret_cast<bf16 *>(tail_kv_cache.data_ptr()),                      \
      tsm_c.data_ptr<int32_t>(),                                               \
      reinterpret_cast<const bf16 *>(key_c.data_ptr()), key_c.stride(0),       \
      key_c.stride(1), reinterpret_cast<const bf16 *>(ss_c.data_ptr()),        \
      ss_c.stride(0), ss_c.stride(1), ape_c.data_ptr<float>(),                 \
      sm_c.data_ptr<int32_t>(), pos_c.data_ptr<int32_t>(), num_requests,       \
      static_cast<int>(next_n), static_cast<int>(pool_size), page_size,        \
      kv_cache.stride(0), tail_kv_cache.stride(0), tail_kv_cache.stride(1),    \
      round_scale)

  if (is_xe3p_arch()) {
    RUN_KPOOL_DECODE(256);
  } else {
    TORCH_CHECK(false, "kpool_decode_update: unsupported GPU architecture");
  }

#undef RUN_KPOOL_DECODE
}

template void launch_kpool_decode_update<256>(
    sycl::queue &, uint8_t *, bf16 *, const int32_t *, const bf16 *, int64_t,
    int64_t, const bf16 *, int64_t, int64_t, const float *, const int32_t *,
    const int32_t *, int64_t, int, int, int, int64_t, int64_t, int64_t, bool);
