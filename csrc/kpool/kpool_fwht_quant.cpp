/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Fused Hadamard-128 rotation + per-row FP8 (ue8m0) quantization for the
// GLM-5.3-Flash indexer Q.
//
// SYCL port of `_fwht_quant_kernel` / `fwht128_quant_fp8`. Runs on every
// indexer call of every sparse layer, on rows = num_tokens * index_n_heads.
//
// Mapping: one 16-lane sub-group owns one 128-wide row (8 elements per lane),
// so the seven FWHT stages become three register-local butterflies followed by
// four sub-group shuffles, and the row absmax is a single sub-group reduction.
// No SLM and no barriers are needed.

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
using deepklox::kpool::ELEMS_PER_LANE;
using deepklox::kpool::HEAD_DIM;
using deepklox::kpool::SG_SIZE;

template <int GrfSize> class KpoolFwhtQuantKernel;

// Sub-groups per work-group. 16 sub-groups x 16 lanes = 256 work-items, the
// same work-group size the neighbouring ihc/mhc kernels use.
static constexpr int SG_PER_WG = 16;
static constexpr int WG_SIZE = SG_PER_WG * SG_SIZE;

} // namespace

template <int GrfSize>
void launch_kpool_fwht_quant(sycl::queue &q, const bf16 *__restrict q_in,
                                    uint8_t *__restrict q_fp8,
                                    float *__restrict q_scale, int64_t n_rows) {
  namespace syclex = sycl::ext::oneapi::experimental;

  const int64_t num_wgs = (n_rows + SG_PER_WG - 1) / SG_PER_WG;
  sycl::range<1> global(static_cast<size_t>(num_wgs) * WG_SIZE);
  sycl::range<1> local(WG_SIZE);

    using vec_bf16_t = aligned_vec<bf16, ELEMS_PER_LANE>;
    using vec_u8_t = aligned_vec<uint8_t, ELEMS_PER_LANE>;

      struct Kernel {
        const bf16 *__restrict q_in;
        uint8_t *__restrict q_fp8;
        float *__restrict q_scale;
        int64_t n_rows;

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
          if (row >= n_rows)
            return;

          const int64_t base = row * HEAD_DIM + static_cast<int64_t>(lane) * ELEMS_PER_LANE;

          // The row is contiguous and 8-element aligned, so this is a single
          // 16-byte vector load per lane.
          const auto in = *reinterpret_cast<const vec_bf16_t *>(q_in + base);
          float v[ELEMS_PER_LANE];
#pragma unroll
          for (int i = 0; i < ELEMS_PER_LANE; ++i)
            v[i] = static_cast<float>(in.val[i]);

          // `pre_round` is false: the input is already bf16, and the Triton
          // reference only rounds *after* the rotation. Rounding here too
          // would be a second, spurious quantization step.
          uint8_t qb[ELEMS_PER_LANE];
          const float scale = deepklox::kpool::rotate_and_quantize(
              v, qb, sg, lane, /*round_scale=*/true, /*pre_round=*/false);

          vec_u8_t out;
#pragma unroll
          for (int i = 0; i < ELEMS_PER_LANE; ++i)
            out.val[i] = qb[i];
          *reinterpret_cast<vec_u8_t *>(q_fp8 + base) = out;

          if (lane == 0)
            q_scale[row] = scale;
        }
      };
      deepklox::nd_launch<KpoolFwhtQuantKernel<GrfSize>>(
          q, sycl::nd_range<1>(global, local),
          Kernel{q_in, q_fp8, q_scale, n_rows});
}

std::tuple<at::Tensor, at::Tensor> kpool_fwht_quant_fp8(const at::Tensor &q) {
  TORCH_CHECK(q.is_xpu(), "kpool_fwht_quant_fp8: q must be on XPU");
  deepklox::kpool::check_xe3p("kpool_fwht_quant_fp8", q);
  TORCH_CHECK(q.dim() == 2 && q.size(1) == HEAD_DIM,
              "kpool_fwht_quant_fp8: q must be [rows, 128], got ", q.sizes());
  TORCH_CHECK(q.scalar_type() == at::kBFloat16,
              "kpool_fwht_quant_fp8: q must be bfloat16");
  TORCH_CHECK(q.is_contiguous() && deepklox::kpool::is_aligned(
                                       q, deepklox::kpool::BF16_VEC_BYTES),
              "kpool_fwht_quant_fp8: q must be contiguous and 16-byte aligned");

  // Make the tensors' device current, so the current stream used below is
  // theirs. The PyTorch dispatcher inserts such a guard automatically for
  // registered ops, but these are plain pybind11 entry points and get none.
  const c10::DeviceGuard device_guard(q.device());

  const int64_t n_rows = q.size(0);
  auto q_fp8 =
      at::empty({n_rows, HEAD_DIM}, q.options().dtype(at::kFloat8_e4m3fn));
  auto q_scale = at::empty({n_rows, 1}, q.options().dtype(at::kFloat));
  if (n_rows == 0)
    return {q_fp8, q_scale};

  auto &queue = c10::xpu::getCurrentXPUStream().queue();

#define RUN_KPOOL_FWHT(GRF_SIZE)                                               \
  launch_kpool_fwht_quant<GRF_SIZE>(                                           \
      queue, reinterpret_cast<const bf16 *>(q.data_ptr()),                     \
      reinterpret_cast<uint8_t *>(q_fp8.data_ptr()),                           \
      q_scale.data_ptr<float>(), n_rows)

  if (is_xe3p_arch()) {
    // Small GRF on purpose. This kernel holds only 8 floats per lane, so the
    // large-GRF mode buys nothing and halves the resident thread count -- and
    // at prefill width (8192 tokens x 16 heads = 131072 rows) the kernel is
    // bandwidth-bound, where occupancy is what matters.
    RUN_KPOOL_FWHT(128);
  } else {
    TORCH_CHECK(false, "kpool_fwht_quant_fp8: unsupported GPU architecture");
  }

#undef RUN_KPOOL_FWHT

  return {q_fp8, q_scale};
}

template void launch_kpool_fwht_quant<128>(sycl::queue &q,
                                                  const bf16 *__restrict q_in,
                                                  uint8_t *__restrict q_fp8,
                                                  float *__restrict q_scale,
                                                  int64_t n_rows);
