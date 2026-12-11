/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Fused kpool compression + indexer cache write.
//
// SYCL port of `_kpool_softmax_rotate_write_cache_kernel` /
// `kpool_compress_and_write_cache`. One 16-lane sub-group per pool.
//
// Per pool, and independently per head dimension, the `pool_size` slots are
// combined by a softmax over `slot_score + ape` and used to weight `slot_k`.
// The result is rotated by Hadamard-128 and quantized to float8_e4m3fn with a
// per-vector power-of-two scale, then written into the paged indexer cache at
// the pool's flat slot `loc`.
//
// Note the softmax is per-dimension across pool SLOTS -- not across the head
// dimension -- so it needs no cross-lane communication; only the absmax does.
//
// Two addressing modes share the kernel body:
//
//   * pooled: row r is pool r, and slot s reads the pre-gathered
//     `[n_pools, pool_size, 128]` input at `r * pool_size + s`.
//   * window (`kpool_compress_prefill_and_write_cache`): row r is TOKEN r of a
//     flat `[n, 128]` input, a pool-completion candidate whose slot s reads
//     token `r - (pool_size - 1) + s`. The row writes iff `loc[r] >= 0` and the
//     window starts inside the batch. This replaces the caller's host-side
//     window gather and mask build -- nine small launches -- with nothing.

#include <ATen/ATen.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include <sycl/sycl.hpp>

#include <cstdint>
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
using deepklox::kpool::ELEMS_PER_LANE;
using deepklox::kpool::HEAD_DIM;
using deepklox::kpool::rows_vector_ready;
using deepklox::kpool::SG_SIZE;

template <int GrfSize> class KpoolCompressWriteKernel;

static constexpr int SG_PER_WG = 8;
static constexpr int WG_SIZE = SG_PER_WG * SG_SIZE;

} // namespace

template <int GrfSize>
void launch_kpool_compress_write(
    sycl::queue &queue, uint8_t *__restrict cache,
    const bf16 *__restrict slot_k, const bf16 *__restrict slot_score,
    const float *__restrict ape, const int64_t *__restrict loc,
    const int32_t *__restrict loc32, const bool *__restrict write_mask,
    uint8_t *__restrict compressed_k, float *__restrict compressed_scale,
    int64_t n_pools, int pool_size, int page_size, int64_t bytes_per_page,
    int64_t k_row_stride, int64_t score_row_stride, bool window_mode,
    bool round_scale, bool has_write_mask, bool return_compressed,
    bool write_cache) {
  namespace syclex = sycl::ext::oneapi::experimental;

  const int64_t num_wgs = (n_pools + SG_PER_WG - 1) / SG_PER_WG;
  sycl::range<1> global(static_cast<size_t>(num_wgs) * WG_SIZE);
  sycl::range<1> local(WG_SIZE);

  // Byte offset of the fp32 scale array within a page.
  const int64_t scale_byte_off = static_cast<int64_t>(page_size) * HEAD_DIM;

    using vec_bf16_t = aligned_vec<bf16, ELEMS_PER_LANE>;
    using vec_u8_t = aligned_vec<uint8_t, ELEMS_PER_LANE>;

      struct Kernel {
        uint8_t *__restrict cache;
        const bf16 *__restrict slot_k;
        const bf16 *__restrict slot_score;
        const float *__restrict ape;
        const int64_t *__restrict loc;
        const int32_t *__restrict loc32;
        const bool *__restrict write_mask;
        uint8_t *__restrict compressed_k;
        float *__restrict compressed_scale;
        int64_t n_pools;
        int pool_size;
        int page_size;
        int64_t bytes_per_page;
        int64_t k_row_stride;
        int64_t score_row_stride;
        int64_t scale_byte_off;
        bool window_mode;
        bool round_scale;
        bool has_write_mask;
        bool return_compressed;
        bool write_cache;

        auto get(syclex::properties_tag) const {
          return syclex::properties{syclex::sub_group_size<SG_SIZE>,
                                    DEEPKLOX_GRF_PROP(GrfSize)};
        }

        void operator()(sycl::nd_item<1> it) const {
          auto sg = it.get_sub_group();
          const int tid = static_cast<int>(it.get_local_id(0));
          const int lane = tid % SG_SIZE;
          const int64_t row =
              static_cast<int64_t>(it.get_group(0)) * SG_PER_WG + tid / SG_SIZE;
          if (row >= n_pools)
            return;

          // `loc32` is set only in window mode, where slot_mapping may be
          // int32.
          const int64_t slot_flat = loc32 ? loc32[row] : loc[row];
          const bool do_write = window_mode
                                    ? (row >= pool_size - 1 && slot_flat >= 0)
                                    : (has_write_mask ? write_mask[row] : true);
          const int64_t tok0 =
              window_mode ? row - (pool_size - 1) : row * pool_size;
          const int d0 = lane * ELEMS_PER_LANE;

          // Pass 1: per-dimension max over the pool, for softmax stability.
          float max_score[ELEMS_PER_LANE];
#pragma unroll
          for (int i = 0; i < ELEMS_PER_LANE; ++i)
            max_score[i] = -std::numeric_limits<float>::infinity();

          // A masked-off pool contributes nothing: the Triton kernel folds
          // `do_write` into its load mask, so every score reads as 0 and the
          // pooled vector collapses to 0. Skipping the loops reaches the same
          // value through the `do_write ? ... : 0.0f` select below.
          if (do_write) {
            for (int slot = 0; slot < pool_size; ++slot) {
              const int64_t tok = tok0 + slot;
              const int64_t ao = static_cast<int64_t>(slot) * HEAD_DIM + d0;
              const auto sv = *reinterpret_cast<const vec_bf16_t *>(
                  slot_score + tok * score_row_stride + d0);
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                const float s = static_cast<float>(sv.val[i]) + ape[ao + i];
                max_score[i] = sycl::fmax(max_score[i], s);
              }
            }
          }

          // Pass 2: softmax-weighted sum of K.
          float acc[ELEMS_PER_LANE];
          float denom[ELEMS_PER_LANE];
#pragma unroll
          for (int i = 0; i < ELEMS_PER_LANE; ++i) {
            acc[i] = 0.0f;
            denom[i] = 0.0f;
          }

          if (do_write) {
            for (int slot = 0; slot < pool_size; ++slot) {
              const int64_t tok = tok0 + slot;
              const int64_t ao = static_cast<int64_t>(slot) * HEAD_DIM + d0;
              const auto sv = *reinterpret_cast<const vec_bf16_t *>(
                  slot_score + tok * score_row_stride + d0);
              const auto kv = *reinterpret_cast<const vec_bf16_t *>(
                  slot_k + tok * k_row_stride + d0);
#pragma unroll
              for (int i = 0; i < ELEMS_PER_LANE; ++i) {
                const float s = static_cast<float>(sv.val[i]) + ape[ao + i];
                const float p = sycl::exp(s - max_score[i]);
                denom[i] += p;
                acc[i] += static_cast<float>(kv.val[i]) * p;
              }
            }
          }

          float v[ELEMS_PER_LANE];
#pragma unroll
          for (int i = 0; i < ELEMS_PER_LANE; ++i)
            v[i] = do_write ? (acc[i] / denom[i]) : 0.0f;

          uint8_t qb[ELEMS_PER_LANE];
          const float scale = deepklox::kpool::rotate_and_quantize(
              v, qb, sg, lane, round_scale, /*pre_round=*/true);

          if (write_cache && do_write) {
            const int64_t page = slot_flat / page_size;
            const int64_t off = slot_flat % page_size;
            uint8_t *page_base = cache + page * bytes_per_page;

            vec_u8_t out;
#pragma unroll
            for (int i = 0; i < ELEMS_PER_LANE; ++i)
              out.val[i] = qb[i];
            *reinterpret_cast<vec_u8_t *>(page_base + off * HEAD_DIM + d0) =
                out;

            if (lane == 0) {
              *reinterpret_cast<float *>(page_base + scale_byte_off + off * 4) =
                  scale;
            }
          }

          if (return_compressed) {
            vec_u8_t out;
#pragma unroll
            for (int i = 0; i < ELEMS_PER_LANE; ++i)
              out.val[i] = qb[i];
            *reinterpret_cast<vec_u8_t *>(compressed_k + row * HEAD_DIM + d0) =
                out;
            if (lane == 0)
              compressed_scale[row] = scale;
          }
        }
      };
      deepklox::nd_launch<KpoolCompressWriteKernel<GrfSize>>(
          queue, sycl::nd_range<1>(global, local),
          Kernel{cache, slot_k, slot_score, ape, loc, loc32, write_mask,
                 compressed_k, compressed_scale, n_pools, pool_size, page_size,
                 bytes_per_page, k_row_stride, score_row_stride,
                 scale_byte_off, window_mode, round_scale, has_write_mask,
                 return_compressed, write_cache});
}

namespace {

struct CompressArgs {
  uint8_t *cache;
  const bf16 *k;
  const bf16 *score;
  const float *ape;
  const int64_t *loc;
  const int32_t *loc32;
  const bool *write_mask;
  uint8_t *compressed_k;
  float *compressed_scale;
  int64_t n_rows;
  int pool_size;
  int page_size;
  int64_t bytes_per_page;
  int64_t k_row_stride;
  int64_t score_row_stride;
  bool window_mode;
  bool round_scale;
  bool has_write_mask;
  bool return_compressed;
  bool write_cache;
};

void run_kpool_compress(const CompressArgs &a) {
  auto &queue = c10::xpu::getCurrentXPUStream().queue();

#define RUN_KPOOL_COMPRESS(GRF_SIZE)                                           \
  launch_kpool_compress_write<GRF_SIZE>(                                       \
      queue, a.cache, a.k, a.score, a.ape, a.loc, a.loc32, a.write_mask,       \
      a.compressed_k, a.compressed_scale, a.n_rows, a.pool_size, a.page_size,  \
      a.bytes_per_page, a.k_row_stride, a.score_row_stride, a.window_mode,     \
      a.round_scale, a.has_write_mask, a.return_compressed, a.write_cache)

  if (is_xe3p_arch()) {
    RUN_KPOOL_COMPRESS(256);
  } else {
    TORCH_CHECK(false, "kpool_compress: unsupported GPU architecture");
  }

#undef RUN_KPOOL_COMPRESS
}

} // namespace

std::tuple<at::Tensor, at::Tensor> kpool_compress_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &slot_k,
    const at::Tensor &slot_score, const at::Tensor &ape, const at::Tensor &loc,
    int64_t pool_size, const c10::optional<at::Tensor> &write_mask,
    bool round_scale, bool return_compressed, bool write_cache) {
  constexpr const char *op = "kpool_compress_and_write_cache";
  TORCH_CHECK(write_cache || return_compressed, op, ": nothing to do");
  check_same_xpu(op, slot_k, {&kv_cache, &slot_score, &ape, &loc});
  if (write_mask.has_value())
    check_same_xpu(op, slot_k, {&write_mask.value()});
  check_xe3p(op, slot_k);
  check_ape(op, ape, pool_size);
  check_kv_cache(op, kv_cache, /*require_nonempty=*/write_cache);
  TORCH_CHECK(slot_k.dim() == 3, "slot_k must be [n_pools, pool_size, 128]");
  TORCH_CHECK(slot_k.sizes() == slot_score.sizes(),
              "slot_score shape mismatch");
  TORCH_CHECK(slot_k.size(1) == pool_size && slot_k.size(2) == HEAD_DIM,
              "slot_k must be [n_pools, pool_size, 128]");
  TORCH_CHECK(slot_k.scalar_type() == at::kBFloat16, "slot_k must be bfloat16");
  TORCH_CHECK(slot_score.scalar_type() == at::kBFloat16,
              "slot_score must be bfloat16");
  TORCH_CHECK(loc.scalar_type() == at::kLong, "loc must be int64");
  TORCH_CHECK(loc.dim() == 1 && loc.size(0) == slot_k.size(0),
              "loc must be [n_pools]");

  // Make the tensors' device current, so the current stream used below is
  // theirs. The PyTorch dispatcher inserts such a guard automatically for
  // registered ops, but these are plain pybind11 entry points and get none.
  const c10::DeviceGuard device_guard(slot_k.device());

  const int64_t n_pools = slot_k.size(0);
  const auto fp8_opts = slot_k.options().dtype(at::kFloat8_e4m3fn);
  const auto f32_opts = slot_k.options().dtype(at::kFloat);

  // Undefined (None in Python) unless return_compressed.
  at::Tensor compressed_k, compressed_scale;
  if (return_compressed) {
    compressed_k = at::empty({n_pools, HEAD_DIM}, fp8_opts);
    compressed_scale = at::empty({n_pools}, f32_opts);
  }
  if (n_pools == 0)
    return {compressed_k, compressed_scale};

  auto slot_k_c = slot_k.contiguous();
  auto slot_score_c = slot_score.contiguous();
  auto ape_c = ape.contiguous();
  auto loc_c = loc.contiguous();

  const bool has_write_mask = write_mask.has_value();
  at::Tensor mask_c;
  if (has_write_mask) {
    TORCH_CHECK(
        !return_compressed,
        "kpool_compress_and_write_cache: write_mask and return_compressed are "
        "mutually exclusive");
    TORCH_CHECK(write_mask->dim() == 1 && write_mask->size(0) == n_pools,
                "write_mask must be [n_pools]");
    TORCH_CHECK(write_mask->scalar_type() == at::kBool,
                "write_mask must be bool");
    mask_c = write_mask->contiguous();
  }

  uint8_t *ck_ptr = nullptr;
  float *cs_ptr = nullptr;
  if (return_compressed) {
    ck_ptr = reinterpret_cast<uint8_t *>(compressed_k.data_ptr());
    cs_ptr = compressed_scale.data_ptr<float>();
  }

  run_kpool_compress(
      CompressArgs{reinterpret_cast<uint8_t *>(kv_cache.data_ptr()),
                   reinterpret_cast<const bf16 *>(slot_k_c.data_ptr()),
                   reinterpret_cast<const bf16 *>(slot_score_c.data_ptr()),
                   ape_c.data_ptr<float>(),
                   loc_c.data_ptr<int64_t>(),
                   /*loc32=*/nullptr,
                   has_write_mask ? mask_c.data_ptr<bool>() : nullptr,
                   ck_ptr,
                   cs_ptr,
                   n_pools,
                   static_cast<int>(pool_size),
                   static_cast<int>(kv_cache.size(1)),
                   kv_cache.stride(0),
                   /*k_row_stride=*/HEAD_DIM,
                   /*score_row_stride=*/HEAD_DIM,
                   /*window_mode=*/false,
                   round_scale,
                   has_write_mask,
                   return_compressed,
                   write_cache});

  return {compressed_k, compressed_scale};
}

void kpool_compress_prefill_and_write_cache(
    const at::Tensor &kv_cache, const at::Tensor &key,
    const at::Tensor &gate_score, const at::Tensor &ape,
    const at::Tensor &slot_mapping, int64_t pool_size, bool round_scale) {
  constexpr const char *op = "kpool_compress_prefill_and_write_cache";
  check_same_xpu(op, key, {&kv_cache, &gate_score, &ape, &slot_mapping});
  check_xe3p(op, key);
  check_ape(op, ape, pool_size);
  check_kv_cache(op, kv_cache);
  TORCH_CHECK(key.dim() == 2 && key.size(1) == HEAD_DIM,
              "key must be [n, 128]");
  TORCH_CHECK(key.sizes() == gate_score.sizes(), "gate_score shape mismatch");
  TORCH_CHECK(key.scalar_type() == at::kBFloat16, "key must be bfloat16");
  TORCH_CHECK(gate_score.scalar_type() == at::kBFloat16,
              "gate_score must be bfloat16");
  TORCH_CHECK(slot_mapping.dim() == 1 && slot_mapping.size(0) == key.size(0),
              "slot_mapping must be [n]");
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong ||
                  slot_mapping.scalar_type() == at::kInt,
              "slot_mapping must be int32 or int64");

  const c10::DeviceGuard device_guard(key.device());

  const int64_t n = key.size(0);
  if (n < pool_size)
    return;

  // Rows may be strided (the indexer hands in slices of wider projections);
  // each row is read as one vector, so only the head dimension must be dense.
  const at::Tensor key_c = rows_vector_ready(key) ? key : key.contiguous();
  const at::Tensor score_c =
      rows_vector_ready(gate_score) ? gate_score : gate_score.contiguous();
  const at::Tensor ape_c = ape.contiguous();
  const at::Tensor loc_c = slot_mapping.contiguous();
  const bool loc_is_i32 = loc_c.scalar_type() == at::kInt;

  run_kpool_compress(
      CompressArgs{reinterpret_cast<uint8_t *>(kv_cache.data_ptr()),
                   reinterpret_cast<const bf16 *>(key_c.data_ptr()),
                   reinterpret_cast<const bf16 *>(score_c.data_ptr()),
                   ape_c.data_ptr<float>(),
                   loc_is_i32 ? nullptr : loc_c.data_ptr<int64_t>(),
                   loc_is_i32 ? loc_c.data_ptr<int32_t>() : nullptr,
                   /*write_mask=*/nullptr,
                   /*compressed_k=*/nullptr,
                   /*compressed_scale=*/nullptr,
                   n,
                   static_cast<int>(pool_size),
                   static_cast<int>(kv_cache.size(1)),
                   kv_cache.stride(0),
                   key_c.stride(0),
                   score_c.stride(0),
                   /*window_mode=*/true,
                   round_scale,
                   /*has_write_mask=*/false,
                   /*return_compressed=*/false,
                   /*write_cache=*/true});
}

template void launch_kpool_compress_write<256>(
    sycl::queue &, uint8_t *, const bf16 *, const bf16 *, const float *,
    const int64_t *, const int32_t *, const bool *, uint8_t *, float *, int64_t,
    int, int, int64_t, int64_t, int64_t, bool, bool, bool, bool, bool);
