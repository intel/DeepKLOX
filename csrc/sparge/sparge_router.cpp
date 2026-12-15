/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Sparge router, device part: per (batch, head, block) mean pooling plus the
 * block self-similarity of SpargeAttn (mean pairwise cosine of the block's
 * tokens). The selection itself (score, top-k / CDF, forced blocks, metadata)
 * runs as tensor ops in deepklox/sparge_interface.py.
 *
 * mean_{i,j} cos(x_i, x_j) == |sum_i x_i / |x_i||^2 / n^2, so one pass over
 * the block suffices and no n x n Gram matrix is formed.
 **************************************************************************************************/
#include <torch/extension.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>

#include "cutlass/cutlass.h"
#include "namespace_config.h"
#include "register_policy.h"
#include "sycl_launch.h"

namespace FLASH_NAMESPACE {

template <typename T, int D, bool WithSim, int GrfSize>
class SpargePoolSimKernel;

namespace {

constexpr int kSubgroup = 16;
constexpr int kSgPerWg = 8;  // subgroups sharing one block's tokens
// 128-GRF mode: 8 threads per EU (every size up to 192 does), and one GRF is
// 64 B = 16 floats on CRI, so 128 GRFs hold the 64 per-lane floats this kernel
// accumulates (mu/sum/unit_sum/v, D = 256) with room for addressing.
constexpr int kPoolGrfSize = 128;
template <int D>
constexpr int kPerLane = D / kSubgroup;

// One work-group per (b, h, block); its subgroups take interleaved token rows,
// each lane owning D / 16 head-dim elements, then fold their partials in SLM.
template <typename T, int D, bool WithSim, int GrfSize>
void launch_pool_sim(sycl::queue& queue, T const* x, int64_t stride_b,
                     int64_t stride_h, int64_t stride_s, int batch, int heads,
                     int sequence, int block, float const* mean, float* pooled,
                     float* sim) {
  constexpr int kSlmRows = WithSim ? 2 * kSgPerWg : kSgPerWg;
  int const blocks = (sequence + block - 1) / block;
  size_t const groups = size_t(batch) * heads * blocks;
  struct SpargePoolSim {
    T const* __restrict x;
    float const* __restrict mean;
    float* __restrict pooled;
    float* __restrict sim;
    int64_t stride_b, stride_h, stride_s;
    int blocks, heads, sequence, block;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::sub_group_size<kSubgroup>,
          DEEPKLOX_GRF_PROP(GrfSize),
          sycl::ext::oneapi::experimental::work_group_scratch_size(
              kSlmRows * D * sizeof(float))};
    }

    void operator()(sycl::nd_item<1> item) const {
      float* slm = deepklox::scratch_ptr<float>();
      auto sg = item.get_sub_group();
      // Referenced outside `if constexpr` so host and device capture alike.
      float const* const mean_in = mean;
      float* const sim_out = sim;
      size_t const g = item.get_group(0);
      int const sg_id = int(sg.get_group_linear_id());
      int const lane = int(sg.get_local_linear_id());
      int const blk = int(g % blocks);
      size_t const bh = g / blocks;
      int const hd = int(bh % heads);
      int const b = int(bh / heads);
      int const d0 = lane * kPerLane<D>;

      float mu[kPerLane<D>] = {};
      if constexpr (WithSim) {
        if (mean_in != nullptr) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kPerLane<D>; ++i) mu[i] = mean_in[bh * D + d0 + i];
        }
      }
      float sum[kPerLane<D>] = {};
      float unit_sum[kPerLane<D>] = {};
      T const* base = x + int64_t(b) * stride_b + int64_t(hd) * stride_h + d0;
      int const begin = blk * block;
      int const end = sycl::min(begin + block, sequence);
      for (int t = begin + sg_id; t < end; t += kSgPerWg) {
        T const* row = base + int64_t(t) * stride_s;
        float v[kPerLane<D>];
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < kPerLane<D>; ++i) {
          v[i] = static_cast<float>(row[i]);
          sum[i] += v[i];
        }
        if constexpr (WithSim) {
          float sq = 0.0f;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kPerLane<D>; ++i) {
            v[i] -= mu[i];
            sq += v[i] * v[i];
          }
          sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
          // Zero rows contribute nothing, as in a guarded normalize.
          float const inv = sq > 0.0f ? sycl::rsqrt(sq) : 0.0f;
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < kPerLane<D>; ++i) unit_sum[i] += v[i] * inv;
        }
      }
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kPerLane<D>; ++i) {
        slm[sg_id * D + d0 + i] = sum[i];
        if constexpr (WithSim) {
          slm[(kSgPerWg + sg_id) * D + d0 + i] = unit_sum[i];
        }
      }
      sycl::group_barrier(item.get_group());
      if (sg_id != 0) return;
      float const n = float(end - begin);
      float sq = 0.0f;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < kPerLane<D>; ++i) {
        float s = 0.0f, u = 0.0f;
        for (int w = 0; w < kSgPerWg; ++w) {
          s += slm[w * D + d0 + i];
          if constexpr (WithSim) u += slm[(kSgPerWg + w) * D + d0 + i];
        }
        pooled[g * D + d0 + i] = s / n;
        sq += u * u;
      }
      if constexpr (WithSim) {
        sq = sycl::reduce_over_group(sg, sq, sycl::plus<float>());
        if (lane == 0) sim_out[g] = sq / (n * n);
      }
    }
  };
  deepklox::nd_launch<SpargePoolSimKernel<T, D, WithSim, GrfSize>>(
      queue, sycl::nd_range<1>(groups * kSgPerWg * kSubgroup, kSgPerWg * kSubgroup),
      SpargePoolSim{x, mean, pooled, sim, stride_b, stride_h, stride_s, blocks,
                    heads, sequence, block});
}

template <typename T, bool WithSim>
void dispatch_dim(int64_t head_dim, sycl::queue& queue, T const* x,
                  int64_t sb, int64_t sh, int64_t ss, int batch, int heads,
                  int sequence, int block, float const* mean, float* pooled,
                  float* sim) {
  switch (head_dim) {
    case 64:
      launch_pool_sim<T, 64, WithSim, kPoolGrfSize>(queue, x, sb, sh, ss, batch, heads,
                                      sequence, block, mean, pooled, sim);
      break;
    case 128:
      launch_pool_sim<T, 128, WithSim, kPoolGrfSize>(queue, x, sb, sh, ss, batch, heads,
                                       sequence, block, mean, pooled, sim);
      break;
    case 256:
      launch_pool_sim<T, 256, WithSim, kPoolGrfSize>(queue, x, sb, sh, ss, batch, heads,
                                       sequence, block, mean, pooled, sim);
      break;
    default:
      TORCH_CHECK(false, "sparge_pool_sim supports head_dim 64, 128 or 256 "
                  "(got ", head_dim, ")");
  }
}

template <typename T>
void dispatch_sim(bool with_sim, int64_t head_dim, sycl::queue& queue,
                  T const* x, int64_t sb, int64_t sh, int64_t ss, int batch,
                  int heads, int sequence, int block, float const* mean,
                  float* pooled, float* sim) {
  if (with_sim) {
    dispatch_dim<T, true>(head_dim, queue, x, sb, sh, ss, batch, heads,
                          sequence, block, mean, pooled, sim);
  } else {
    dispatch_dim<T, false>(head_dim, queue, x, sb, sh, ss, batch, heads,
                           sequence, block, mean, pooled, sim);
  }
}

}  // namespace

// x: [B, H, S, D] (nhd=false) or [B, S, H, D] (nhd=true), bf16/fp16 with a
// contiguous head_dim. Returns {pooled float32 [B, H, N, D] (block means of
// x), sim float32 [B, H, N] (empty unless with_sim)}, N = ceil(S / block).
// mean: empty, or float32 [B, H, D] subtracted from every token before the
// similarity only (SpargeAttn's smooth_k).
std::vector<at::Tensor> sparge_pool_sim(const at::Tensor& x, bool nhd,
                                        int64_t block_size,
                                        const at::Tensor& mean,
                                        bool with_sim) {
  TORCH_CHECK(x.is_xpu() && x.dim() == 4 && x.stride(3) == 1,
              "sparge_pool_sim: x must be a rank-4 XPU tensor with a "
              "contiguous head_dim");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
              "sparge_pool_sim: x must be bf16 or fp16");
  TORCH_CHECK(block_size > 0, "sparge_pool_sim: block_size must be positive");
  int64_t const batch = x.size(0);
  int64_t const heads = nhd ? x.size(2) : x.size(1);
  int64_t const sequence = nhd ? x.size(1) : x.size(2);
  int64_t const head_dim = x.size(3);
  int64_t const stride_h = nhd ? x.stride(2) : x.stride(1);
  int64_t const stride_s = nhd ? x.stride(1) : x.stride(2);
  TORCH_CHECK(sequence > 0 && heads > 0 && batch > 0,
              "sparge_pool_sim: empty input");
  float const* mean_ptr = nullptr;
  if (mean.defined() && mean.numel() > 0) {
    TORCH_CHECK(mean.is_xpu() && mean.device() == x.device() &&
                    mean.scalar_type() == at::kFloat && mean.is_contiguous() &&
                    mean.numel() == batch * heads * head_dim,
                "sparge_pool_sim: mean must be contiguous float32 [B, H, D] "
                "on x's device");
    mean_ptr = mean.data_ptr<float>();
  }
  int64_t const blocks = (sequence + block_size - 1) / block_size;
  auto const options = x.options().dtype(at::kFloat);
  at::Tensor pooled = at::empty({batch, heads, blocks, head_dim}, options);
  at::Tensor sim = with_sim ? at::empty({batch, heads, blocks}, options)
                            : at::empty({0}, options);
  float* sim_ptr = with_sim ? sim.data_ptr<float>() : nullptr;

  c10::DeviceGuard device_guard(x.device());
  sycl::queue& queue = c10::xpu::getCurrentXPUStream(x.get_device()).queue();
  if (x.scalar_type() == at::kBFloat16) {
    dispatch_sim(with_sim, head_dim, queue,
                 reinterpret_cast<sycl::ext::oneapi::bfloat16 const*>(
                     x.data_ptr()),
                 x.stride(0), stride_h, stride_s, int(batch), int(heads),
                 int(sequence), int(block_size), mean_ptr,
                 pooled.data_ptr<float>(), sim_ptr);
  } else {
    dispatch_sim(with_sim, head_dim, queue,
                 reinterpret_cast<sycl::half const*>(x.data_ptr()),
                 x.stride(0), stride_h, stride_s, int(batch), int(heads),
                 int(sequence), int(block_size), mean_ptr,
                 pooled.data_ptr<float>(), sim_ptr);
  }
  return {pooled, sim};
}

}  // namespace FLASH_NAMESPACE
