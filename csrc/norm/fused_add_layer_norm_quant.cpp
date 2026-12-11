// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Wan gated residual + affine LayerNorm + group-32 MXFP8 quantization.
// Returns (E4M3 [M,K], E8M0 [M,K/32], updated residual [M,K]).
// x, y, gate, weight and bias share FP32/BF16/FP16 dtype; quantize BF16 norm.
// x is updated in place and returned as the third tensor.

#include <sycl/sycl.hpp>
#include "../register_policy.h"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "namespace_config.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>


namespace {

using bf16_t = sycl::ext::oneapi::bfloat16;
constexpr int kVec = 8;
constexpr int kHeadDim = 128;  // x is [M, num_heads * 128]; heads are dynamic.

template <typename T, int N>
struct alignas(N * sizeof(T)) vec_n_t {
  T val[N];
};

namespace mx {

inline float group_absmax(sycl::sub_group sg, float v, int lanes) {
  for (int off = 1; off < lanes; off <<= 1) {
    v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, off));
  }
  return v;
}

inline float pow2_ceil_scale(float x, float& inv_scale) {
  const uint32_t xb = sycl::bit_cast<uint32_t>(x);
  const uint32_t e = (xb >> 23) + ((xb & 0x007FFFFFu) != 0u);
  float y_s;
  if (xb >= 0x00800000u && e <= 253u) {
    y_s = sycl::bit_cast<float>(e << 23);
    inv_scale = sycl::bit_cast<float>((254u - e) << 23);
  } else {
    const bool tiny = xb < 0x00800000u;
    const uint32_t sb = sycl::bit_cast<uint32_t>(tiny ? x * 0x1p64f : x);
    const uint32_t se =
        sycl::min((sb >> 23) + ((sb & 0x007FFFFFu) != 0u), 255u);
    y_s = sycl::bit_cast<float>(se << 23) * (tiny ? 0x1p-64f : 1.0f);
    if (sycl::isnan(x)) y_s = x;
    inv_scale = 1.0f / y_s;
  }
  return y_s;
}

inline float mxfp8_scale(float absmax, float& inv_scale) {
  const float y = sycl::fmax(absmax / 448.0f, 1.0f / (448.0f * 512.0f));
  return pow2_ceil_scale(y, inv_scale);
}

inline uint8_t fcvt_half_e4m3(sycl::half h) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint8_t dst;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B num_elts=32 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,0)<1> IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(h));
  return dst;
#else
  return 0;
#endif
}

using fp8x8_t = vec_n_t<uint8_t, kVec>;

inline fp8x8_t mxfp8_pack8(const float (&val)[kVec], float inv_scale) {
  fp8x8_t o;
#pragma unroll
  for (int k = 0; k < kVec; ++k) {
    const float x =
        sycl::fmax(-448.0f, sycl::fmin(val[k] * inv_scale, 448.0f));
    // Exactly match the native MXFP8 path: FP32 -> FP16 -> E4M3.
    o.val[k] = fcvt_half_e4m3(static_cast<sycl::half>(x));
  }
  return o;
}

}  // namespace mx

template <int Width, int Threads> class FusedAddLayerNormQuantBf16Kernel;
template <int Width, int Threads> class FusedAddLayerNormQuantFp16Kernel;
template <int Width, int Threads> class FusedAddLayerNormQuantFp32Kernel;

// Width=0 is the runtime-width fallback. Common shapes retain constant loop
// bounds and address arithmetic, including the original 5120 configuration.
template <int Width, int kThreads>
void launch_bf16(sycl::queue& queue, torch::Tensor& x,
            const torch::Tensor& y, const torch::Tensor& gate,
            const torch::Tensor& weight, const torch::Tensor& bias,
            torch::Tensor& q, torch::Tensor& scale,
            float eps, int64_t gate_row_stride) {
  using scalar_t = bf16_t;
  const int kWidth = Width == 0 ? static_cast<int>(x.size(1)) : Width;
  const int64_t rows = x.size(0);
  const auto* xp = reinterpret_cast<const scalar_t*>(x.data_ptr());
  const auto* yp = reinterpret_cast<const scalar_t*>(y.data_ptr());
  const auto* gp = reinterpret_cast<const scalar_t*>(gate.data_ptr());
  const auto* wp = reinterpret_cast<const scalar_t*>(weight.data_ptr());
  const auto* bp = reinterpret_cast<const scalar_t*>(bias.data_ptr());
  auto* rp = reinterpret_cast<scalar_t*>(x.data_ptr());
  auto* qp = reinterpret_cast<uint8_t*>(q.data_ptr());
  auto* sp = reinterpret_cast<uint8_t*>(scale.data_ptr());
  constexpr int read_len = 16;
  constexpr int elements_per_read = read_len;
  constexpr int pairs_per_read = read_len / 2;
  constexpr int lanes_per_quant_group = 32 / (2 * read_len);
  static_assert(32 % (2 * read_len) == 0);
  static_assert(Width % elements_per_read == 0);
  const int kChunks = (kWidth + kThreads * elements_per_read - 1) /
                          (kThreads * elements_per_read);
  const int qChunks = (kWidth + kThreads * 2 * read_len - 1) /
                          (kThreads * 2 * read_len);
  // Keep the public 16-byte alignment contract for 32-byte input accesses.
  struct alignas(16) input_vec {
    scalar_t val[read_len];
  };
  using slm_pair = vec_n_t<scalar_t, 2>;
  constexpr int kQuantStoreBytes = 4;
  static_assert((2 * read_len) % kQuantStoreBytes == 0);
  using q_vec = vec_n_t<uint8_t, kQuantStoreBytes>;
  const auto properties = sycl::ext::oneapi::experimental::properties{
      DEEPKLOX_GRF_PROP(256)};

  queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<slm_pair, 1> x_slm(
        sycl::range<1>(pairs_per_read * kThreads), h);
    sycl::local_accessor<slm_pair, 1> result_slm(
        sycl::range<1>(kChunks * pairs_per_read * kThreads), h);
    sycl::local_accessor<uint32_t, 1> scale_slm(
        sycl::range<1>(kWidth / 32), h);
    h.parallel_for<FusedAddLayerNormQuantBf16Kernel<Width, kThreads>>(
        sycl::nd_range<1>(rows * kThreads, kThreads), properties,
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
          const int64_t row = item.get_group(0);
          const int tid = item.get_local_id(0);
          const auto sg = item.get_sub_group();
          // float values[kChunks][kVec];
          float sum = 0.0f;
          float squared = 0.0f;

#pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            const int col = (c * kThreads + tid) * elements_per_read;
            input_vec yv;
            input_vec gv;
            if (col < kWidth) {
              const int64_t index = (row * kWidth + col) / elements_per_read;
              const auto xv = reinterpret_cast<const input_vec*>(xp)[index];
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                x_slm[i * kThreads + tid] =
                    slm_pair{{xv.val[2 * i], xv.val[2 * i + 1]}};
              }
              yv = reinterpret_cast<const input_vec*>(yp)[index];
              gv = reinterpret_cast<const input_vec*>(gp)[
                  (row * gate_row_stride + col) / elements_per_read];
              input_vec rv;
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                const scalar_t product_low(
                    float(yv.val[2 * i]) * float(gv.val[2 * i]));
                const scalar_t product_high(
                    float(yv.val[2 * i + 1]) * float(gv.val[2 * i + 1]));
                const auto xv = x_slm[i * kThreads + tid];
                rv.val[2 * i] =
                    scalar_t(float(xv.val[0]) + float(product_low));
                rv.val[2 * i + 1] =
                    scalar_t(float(xv.val[1]) + float(product_high));
                const float lo = float(rv.val[2 * i]);
                const float hi = float(rv.val[2 * i + 1]);
                sum += lo + hi;
                squared += lo * lo + hi * hi;
              }
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                result_slm[(c * pairs_per_read + i) * kThreads + tid] =
                    slm_pair{{rv.val[2 * i], rv.val[2 * i + 1]}};
              }
            }
          }

          item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            const int col = (c * kThreads + tid) * elements_per_read;
            if (col < kWidth) {
              input_vec rv;
              const int64_t index = (row * kWidth + col) / elements_per_read;
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                const auto result =
                    result_slm[(c * pairs_per_read + i) * kThreads + tid];
                rv.val[2 * i] = result.val[0];
                rv.val[2 * i + 1] = result.val[1];
              }
              reinterpret_cast<input_vec*>(rp)[index] = rv;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);

          const float mean_square = sycl::reduce_over_group(
                                        item.get_group(), squared,
                                        sycl::plus<float>()) /
                                    kWidth;
            float mean = sycl::reduce_over_group(
                                 item.get_group(), sum, sycl::plus<float>()) /
                             kWidth;
          float variance = sycl::fmax(mean_square - mean * mean, 0.0f);
          // Avoid catastrophic cancellation for nearly constant residuals.
          // The condition is workgroup-uniform; normal inputs keep the fast
          // E[x^2]-E[x]^2 path and the original 5120 access/launch configuration.
          if (variance < mean_square * 1e-4f) {
            item.barrier(sycl::access::fence_space::local_space);
            const float shift = float(result_slm[0].val[0]);
            float shifted_sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
              if ((c * kThreads + tid) * elements_per_read < kWidth) {
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const auto result =
                      result_slm[(c * pairs_per_read + i) * kThreads + tid];
                  shifted_sum += (float(result.val[0]) - shift) +
                                 (float(result.val[1]) - shift);
                }
              }
            }
            mean = shift + sycl::reduce_over_group(
                item.get_group(), shifted_sum, sycl::plus<float>()) / kWidth;
            float centered_squared = 0.0f;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
              if ((c * kThreads + tid) * elements_per_read < kWidth) {
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const auto result =
                      result_slm[(c * pairs_per_read + i) * kThreads + tid];
                  const float lo = float(result.val[0]) - mean;
                  const float hi = float(result.val[1]) - mean;
                  centered_squared += lo * lo + hi * hi;
                }
              }
            }
            variance = sycl::reduce_over_group(
                item.get_group(), centered_squared, sycl::plus<float>()) / kWidth;
          }
          const float rstd = sycl::rsqrt(variance + eps);

#pragma unroll
          for (int c = 0; c < qChunks; ++c) {
            const int col = (c * kThreads + tid) * 2 * read_len;
            float amax = 1e-10f;
            float normalized[2 * read_len] = {};
            if (col < kWidth) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int vec_index = col / read_len + j;
                const int source_chunk = vec_index / kThreads;
                const int source_tid = vec_index % kThreads;
                const auto w =
                    reinterpret_cast<const input_vec*>(wp)[vec_index];
                const auto b =
                    reinterpret_cast<const input_vec*>(bp)[vec_index];
                input_vec rv;
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const int slm_index =
                      (source_chunk * pairs_per_read + i) * kThreads +
                      source_tid;
                  const auto result = result_slm[slm_index];
                  rv.val[2 * i] = result.val[0];
                  rv.val[2 * i + 1] = result.val[1];
                }
#pragma unroll
                for (int i = 0; i < read_len; ++i) {
                  const float n = (float(rv.val[i]) - mean) * rstd;
                  const scalar_t affine(n * float(w.val[i]) + float(b.val[i]));
                  normalized[j * read_len + i] = float(affine);
                  amax = sycl::fmax(
                      amax, sycl::fabs(normalized[j * read_len + i]));
                }
              }
            }
            amax = mx::group_absmax(sg, amax, lanes_per_quant_group);
            float inv_scale;
            const float s = mx::mxfp8_scale(amax, inv_scale);
#pragma unroll
            for (int offset = 0; offset < 2 * read_len;
                 offset += kQuantStoreBytes) {
              q_vec packed;
#pragma unroll
              for (int i = 0; i < kQuantStoreBytes; ++i) {
                const float scaled = sycl::fmax(
                    -448.0f, sycl::fmin(normalized[offset + i] * inv_scale, 448.0f));
                packed.val[i] = mx::fcvt_half_e4m3(static_cast<sycl::half>(scaled));
              }
              if (col < kWidth) {
                const int64_t index =
                    (row * kWidth + col + offset) / kQuantStoreBytes;
                reinterpret_cast<q_vec*>(qp)[index] = packed;
              }
            }
            if (col < kWidth && tid % lanes_per_quant_group == 0) {
              scale_slm[col / 32] = sycl::bit_cast<uint32_t>(s) >> 23;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          for (int s = tid; s < kWidth / (32 * 4); s += kThreads) {
            const int base = s * 4;
            const uint32_t packed = scale_slm[base] |
                                    (scale_slm[base + 1] << 8) |
                                    (scale_slm[base + 2] << 16) |
                                    (scale_slm[base + 3] << 24);
            reinterpret_cast<uint32_t*>(sp)[row * (kWidth / (32 * 4)) + s] =
                packed;
          }
        });
  });
}

template <int Width, int kThreads>
void launch_fp16(sycl::queue& queue, torch::Tensor& x,
            const torch::Tensor& y, const torch::Tensor& gate,
            const torch::Tensor& weight, const torch::Tensor& bias,
            torch::Tensor& q, torch::Tensor& scale,
            float eps, int64_t gate_row_stride) {
  using scalar_t = sycl::half;
  const int kWidth = Width == 0 ? static_cast<int>(x.size(1)) : Width;
  const int64_t rows = x.size(0);
  const auto* xp = reinterpret_cast<const scalar_t*>(x.data_ptr());
  const auto* yp = reinterpret_cast<const scalar_t*>(y.data_ptr());
  const auto* gp = reinterpret_cast<const scalar_t*>(gate.data_ptr());
  const auto* wp = reinterpret_cast<const scalar_t*>(weight.data_ptr());
  const auto* bp = reinterpret_cast<const scalar_t*>(bias.data_ptr());
  auto* rp = reinterpret_cast<scalar_t*>(x.data_ptr());
  auto* qp = reinterpret_cast<uint8_t*>(q.data_ptr());
  auto* sp = reinterpret_cast<uint8_t*>(scale.data_ptr());
  constexpr int read_len = 8;
  constexpr int elements_per_read = read_len;
  constexpr int pairs_per_read = read_len / 2;
  static_assert(Width % elements_per_read == 0);
  const int kChunks = (kWidth + kThreads * elements_per_read - 1) /
                          (kThreads * elements_per_read);
  const int qChunks = (kWidth + kThreads * 2 * read_len - 1) /
                          (kThreads * 2 * read_len);
  using input_vec = vec_n_t<scalar_t, read_len>;
  using slm_pair = vec_n_t<scalar_t, 2>;
  using q_vec = vec_n_t<uint8_t, 2 * read_len>;
  const auto properties = sycl::ext::oneapi::experimental::properties{
      DEEPKLOX_GRF_PROP(128)};

  queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<slm_pair, 1> x_slm(
        sycl::range<1>(pairs_per_read * kThreads), h);
    sycl::local_accessor<slm_pair, 1> result_slm(
        sycl::range<1>(kChunks * pairs_per_read * kThreads), h);
    sycl::local_accessor<uint32_t, 1> scale_slm(
        sycl::range<1>(kWidth / 32), h);
    h.parallel_for<FusedAddLayerNormQuantFp16Kernel<Width, kThreads>>(
        sycl::nd_range<1>(rows * kThreads, kThreads), properties,
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
          const int64_t row = item.get_group(0);
          const int tid = item.get_local_id(0);
          const auto sg = item.get_sub_group();
          // float values[kChunks][kVec];
          float sum = 0.0f;
          float squared = 0.0f;

#pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            const int col = (c * kThreads + tid) * elements_per_read;
            input_vec yv;
            input_vec gv;
            if (col < kWidth) {
              const int64_t index = (row * kWidth + col) / elements_per_read;
              const auto xv = reinterpret_cast<const input_vec*>(xp)[index];
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                x_slm[i * kThreads + tid] =
                    slm_pair{{xv.val[2 * i], xv.val[2 * i + 1]}};
              }
            }
            if (col < kWidth) {
              const int64_t index = (row * kWidth + col) / elements_per_read;
              yv = reinterpret_cast<const input_vec*>(yp)[index];
              gv = reinterpret_cast<const input_vec*>(gp)[
                  (row * gate_row_stride + col) / elements_per_read];
              input_vec rv;
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                // Preserve PyTorch's FP16 multiply rounding before the add.
                const volatile float product_low = float(scalar_t(
                    float(yv.val[2 * i]) * float(gv.val[2 * i])));
                const volatile float product_high = float(scalar_t(
                    float(yv.val[2 * i + 1]) * float(gv.val[2 * i + 1])));
                const auto xv = x_slm[i * kThreads + tid];
                rv.val[2 * i] =
                    scalar_t(float(xv.val[0]) + float(product_low));
                rv.val[2 * i + 1] =
                    scalar_t(float(xv.val[1]) + float(product_high));
                const float lo = float(rv.val[2 * i]);
                const float hi = float(rv.val[2 * i + 1]);
                sum += lo + hi;
                squared += lo * lo + hi * hi;
              }
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                result_slm[(c * pairs_per_read + i) * kThreads + tid] =
                    slm_pair{{rv.val[2 * i], rv.val[2 * i + 1]}};
              }
            }
          }

#pragma unroll
          for (int c = 0; c < kChunks; ++c) {
            const int col = (c * kThreads + tid) * elements_per_read;
            if (col < kWidth) {
              input_vec rv;
              const int64_t index = (row * kWidth + col) / elements_per_read;
#pragma unroll
              for (int i = 0; i < pairs_per_read; ++i) {
                const auto result =
                    result_slm[(c * pairs_per_read + i) * kThreads + tid];
                rv.val[2 * i] = result.val[0];
                rv.val[2 * i + 1] = result.val[1];
              }
              reinterpret_cast<input_vec*>(rp)[index] = rv;
            }
          }

          //const float mean = sum * (1.0f / kWidth);
          //const float rstd = sycl::rsqrt(mean*eps);
            float mean = sycl::reduce_over_group(
                                 item.get_group(), sum, sycl::plus<float>()) /
                             kWidth;
          const float mean_square = sycl::reduce_over_group(
                                        item.get_group(), squared,
                                        sycl::plus<float>()) /
                                    kWidth;
          float variance = sycl::fmax(mean_square - mean * mean, 0.0f);
          // Workgroup-uniform stable fallback for near-constant residuals.
          if (variance < mean_square * 1e-4f) {
            item.barrier(sycl::access::fence_space::local_space);
            const float shift = float(result_slm[0].val[0]);
            float shifted_sum = 0.0f;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
              if ((c * kThreads + tid) * elements_per_read < kWidth) {
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const auto result =
                      result_slm[(c * pairs_per_read + i) * kThreads + tid];
                  shifted_sum += (float(result.val[0]) - shift) +
                                 (float(result.val[1]) - shift);
                }
              }
            }
            mean = shift + sycl::reduce_over_group(
                item.get_group(), shifted_sum, sycl::plus<float>()) / kWidth;
            float centered_squared = 0.0f;
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
              if ((c * kThreads + tid) * elements_per_read < kWidth) {
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const auto result =
                      result_slm[(c * pairs_per_read + i) * kThreads + tid];
                  const float lo = float(result.val[0]) - mean;
                  const float hi = float(result.val[1]) - mean;
                  centered_squared += lo * lo + hi * hi;
                }
              }
            }
            variance = sycl::reduce_over_group(
                item.get_group(), centered_squared, sycl::plus<float>()) / kWidth;
          }
          const float rstd = sycl::rsqrt(variance + eps);

#pragma unroll
          for (int c = 0; c < qChunks; ++c) {
            const int col = (c * kThreads + tid) * 2 * read_len;
            float amax = 1e-10f;
            float normalized[2 * read_len] = {};
            if (col < kWidth) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                const int vec_index = col / read_len + j;
                const int source_chunk = vec_index / kThreads;
                const int source_tid = vec_index % kThreads;
                const auto w =
                    reinterpret_cast<const input_vec*>(wp)[vec_index];
                const auto b =
                    reinterpret_cast<const input_vec*>(bp)[vec_index];
                input_vec rv;
#pragma unroll
                for (int i = 0; i < pairs_per_read; ++i) {
                  const int slm_index =
                      (source_chunk * pairs_per_read + i) * kThreads +
                      source_tid;
                  const auto result = result_slm[slm_index];
                  rv.val[2 * i] = result.val[0];
                  rv.val[2 * i + 1] = result.val[1];
                }
#pragma unroll
                for (int i = 0; i < read_len; ++i) {
                  const float n = (float(rv.val[i]) - mean) * rstd;
                  const scalar_t affine(n * float(w.val[i]) + float(b.val[i]));
                  normalized[j * read_len + i] = float(bf16_t(affine));
                  amax = sycl::fmax(
                      amax, sycl::fabs(normalized[j * read_len + i]));
                }
              }
            }
            amax = mx::group_absmax(sg, amax, 2);
            float inv_scale;
            const float s = mx::mxfp8_scale(amax, inv_scale);
            q_vec packed;
#pragma unroll
            for (int i = 0; i < 2 * read_len; ++i) {
              const float scaled = sycl::fmax(
                  -448.0f, sycl::fmin(normalized[i] * inv_scale, 448.0f));
              packed.val[i] = mx::fcvt_half_e4m3(static_cast<sycl::half>(scaled));
            }
            if (col < kWidth) {
              const int64_t index = (row * kWidth + col) / (2 * read_len);
              reinterpret_cast<q_vec*>(qp)[index] = packed;
            }
            if (col < kWidth && tid % 2 == 0) {
              scale_slm[col / 32] = sycl::bit_cast<uint32_t>(s) >> 23;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          for (int s = tid; s < kWidth / (32 * 4); s += kThreads) {
            const int base = s * 4;
            const uint32_t packed = scale_slm[base] |
                                    (scale_slm[base + 1] << 8) |
                                    (scale_slm[base + 2] << 16) |
                                    (scale_slm[base + 3] << 24);
            reinterpret_cast<uint32_t*>(sp)[row * (kWidth / (32 * 4)) + s] =
                packed;
          }
        });
  });
}

// Separate FP32 launch: its load, residual, norm and quantization path can be
// tuned without changing the BF16/FP16 kernel above.
template <int Width, int kThreads>
void launch_fp32(sycl::queue& queue, torch::Tensor& x,
                 const torch::Tensor& y, const torch::Tensor& gate,
                 const torch::Tensor& weight, const torch::Tensor& bias,
                 torch::Tensor& q, torch::Tensor& scale,
                 float eps, int64_t gate_row_stride) {
  const int kWidth = Width == 0 ? static_cast<int>(x.size(1)) : Width;
  constexpr int read_len = 4;
  constexpr int q_len = 16;
  const int kFp32Chunks =
      (kWidth + kThreads * read_len - 1) / (kThreads * read_len);
  const int qChunks =
      (kWidth + kThreads * q_len - 1) / (kThreads * q_len);
  const int64_t rows = x.size(0);
  const auto* xp = x.data_ptr<float>();
  const auto* yp = y.data_ptr<float>();
  const auto* gp = gate.data_ptr<float>();
  const auto* wp = weight.data_ptr<float>();
  const auto* bp = bias.data_ptr<float>();
  auto* rp = x.data_ptr<float>();
  auto* qp = reinterpret_cast<uint8_t*>(q.data_ptr());
  auto* sp = reinterpret_cast<uint8_t*>(scale.data_ptr());
  using input_vec = vec_n_t<float, read_len>;
  using q_vec = vec_n_t<uint8_t, q_len>;
  const auto properties = sycl::ext::oneapi::experimental::properties{
      DEEPKLOX_GRF_PROP(128)};

  queue.submit([&](sycl::handler& h) {
    sycl::local_accessor<float, 1> x_slm(
        sycl::range<1>(read_len * kThreads), h);
    sycl::local_accessor<float, 1> result_slm(
        sycl::range<1>(kFp32Chunks * read_len * kThreads), h);
    sycl::local_accessor<uint32_t, 1> scale_slm(
        sycl::range<1>(kWidth / 32), h);
    h.parallel_for<FusedAddLayerNormQuantFp32Kernel<Width, kThreads>>(
        sycl::nd_range<1>(rows * kThreads, kThreads), properties,
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(32)]] {
          const int64_t row = item.get_group(0);
          const int tid = item.get_local_id(0);
          const auto sg = item.get_sub_group();
          float sum = 0.0f;

#pragma unroll
          for (int c = 0; c < kFp32Chunks; ++c) {
            const int col = (c * kThreads + tid) * read_len;
            input_vec yv;
            input_vec gv;
            if (col < kWidth) {
              const int64_t index = (row * kWidth + col) / read_len;
              const auto xv = reinterpret_cast<const input_vec*>(xp)[index];
#pragma unroll
              for (int i = 0; i < read_len; ++i) {
                x_slm[i * kThreads + tid] = xv.val[i];
              }
              yv = reinterpret_cast<const input_vec*>(yp)[index];
              gv = reinterpret_cast<const input_vec*>(gp)[
                  (row * gate_row_stride + col) / read_len];
            }
            //item.barrier(sycl::access::fence_space::local_space);
            if (col < kWidth) {
#pragma unroll
              for (int i = 0; i < read_len; ++i) {
                // Do not contract: PyTorch rounds the product before adding x.
                const volatile float product = yv.val[i] * gv.val[i];
                const float value = x_slm[i * kThreads + tid] + product;
                result_slm[(c * read_len + i) * kThreads + tid] = value;
                sum += value;
              }
            }
            item.barrier(sycl::access::fence_space::local_space);
          }

          const float mean = sycl::reduce_over_group(
                                 item.get_group(), sum, sycl::plus<float>()) /
                             kWidth;
          float squared = 0.0f;
#pragma unroll
          for (int c = 0; c < kFp32Chunks; ++c) {
            const int col = (c * kThreads + tid) * read_len;
            if (col < kWidth) {
              input_vec rv;
#pragma unroll
              for (int i = 0; i < read_len; ++i) {
                rv.val[i] = result_slm[(c * read_len + i) * kThreads + tid];
                const float diff = rv.val[i] - mean;
                squared += diff * diff;
              }
              const int64_t index = (row * kWidth + col) / read_len;
              reinterpret_cast<input_vec*>(rp)[index] = rv;
            }
          }
          const float variance = sycl::reduce_over_group(
                                     item.get_group(), squared,
                                     sycl::plus<float>()) /
                                 kWidth;
          const float rstd = sycl::rsqrt(variance + eps);

#pragma unroll
          for (int c = 0; c < qChunks; ++c) {
            const int col = (c * kThreads + tid) * q_len;
            float normalized[q_len] = {};
            float amax = 1e-10f;
            if (col < kWidth) {
#pragma unroll
              for (int j = 0; j < q_len / read_len; ++j) {
                const int vec_index = col / read_len + j;
                const int source_chunk = vec_index / kThreads;
                const int source_tid = vec_index % kThreads;
                const auto w =
                    reinterpret_cast<const input_vec*>(wp)[vec_index];
                const auto b =
                    reinterpret_cast<const input_vec*>(bp)[vec_index];
#pragma unroll
                for (int i = 0; i < read_len; ++i) {
                  const float value = result_slm[
                      (source_chunk * read_len + i) * kThreads + source_tid];
                  const float n = (value - mean) * rstd;
                  normalized[j * read_len + i] =
                      float(bf16_t(n * w.val[i] + b.val[i]));
                  amax = sycl::fmax(
                      amax, sycl::fabs(normalized[j * read_len + i]));
                }
              }
            }
            amax = mx::group_absmax(sg, amax, 2);
            float inv_scale;
            const float s = mx::mxfp8_scale(amax, inv_scale);
            q_vec packed;
#pragma unroll
            for (int i = 0; i < q_len; ++i) {
              const float scaled = sycl::fmax(
                  -448.0f, sycl::fmin(normalized[i] * inv_scale, 448.0f));
              packed.val[i] = mx::fcvt_half_e4m3(static_cast<sycl::half>(scaled));
            }
            if (col < kWidth) {
              reinterpret_cast<q_vec*>(qp)[(row * kWidth + col) / q_len] = packed;
              if (tid % 2 == 0) {
                scale_slm[col / 32] = sycl::bit_cast<uint32_t>(s) >> 23;
              }
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          for (int s = tid; s < kWidth / (32 * 4); s += kThreads) {
            const int base = s * 4;
            const uint32_t packed = scale_slm[base] |
                                    (scale_slm[base + 1] << 8) |
                                    (scale_slm[base + 2] << 16) |
                                    (scale_slm[base + 3] << 24);
            reinterpret_cast<uint32_t*>(sp)[row * (kWidth / (32 * 4)) + s] =
                packed;
          }
        });
  });
}

template <int Width>
void launch_width(sycl::queue& queue, torch::Tensor& x,
                  const torch::Tensor& y, const torch::Tensor& gate,
                  const torch::Tensor& weight, const torch::Tensor& bias,
                  torch::Tensor& q, torch::Tensor& scale,
                  float eps, int64_t gate_stride) {
  // One BF16 lane quantizes 32 elements. Keep whole subgroups and cap at 256.
  // For 5120, retain BF16=160 and FP16/FP32=256 exactly as before.
  constexpr int bf16_threads = Width == 0 || Width >= 8192
      ? 256 : ((Width + 1023) / 1024) * 32;
  constexpr int other_threads = Width == 0 || Width >= 4096
      ? 256 : ((Width + 511) / 512) * 32;
  if (x.scalar_type() == at::kFloat) {
    launch_fp32<Width, other_threads>(
        queue, x, y, gate, weight, bias, q, scale, eps, gate_stride);
  } else if (x.scalar_type() == at::kHalf) {
    launch_fp16<Width, other_threads>(
        queue, x, y, gate, weight, bias, q, scale, eps, gate_stride);
  } else {
    launch_bf16<Width, bf16_threads>(
        queue, x, y, gate, weight, bias, q, scale, eps, gate_stride);
  }
}

}  // namespace

namespace FLASH_NAMESPACE {

std::vector<torch::Tensor> fused_add_layer_norm_quant(
    torch::Tensor& x, const torch::Tensor& y,
    const torch::Tensor& gate, const torch::Tensor& weight,
    const torch::Tensor& bias, double eps) {
  TORCH_CHECK(x.is_xpu() && x.dim() == 2 && x.size(0) > 0,
              "x must be a nonempty [M,K] XPU tensor");
  const int64_t width = x.size(1);
  TORCH_CHECK(width > 0 && width % kHeadDim == 0 &&
                  width <= std::numeric_limits<int>::max() - 8192,
              "K must be a positive multiple of head_dim=128 within int range");
  const int64_t num_heads = width / kHeadDim;
  const auto dtype = x.scalar_type();
  TORCH_CHECK(
      dtype == at::kFloat || dtype == at::kBFloat16 || dtype == at::kHalf,
      "x, y and gate must be FP32, BF16 or FP16");
  TORCH_CHECK(y.scalar_type() == dtype && gate.scalar_type() == dtype,
              "x, y and gate must have the same dtype");
  TORCH_CHECK(x.is_contiguous(), "all inputs must be contiguous");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "all input pointers must be 16-byte aligned");
  for (const auto* t : {&y, &gate, &weight, &bias}) {
    TORCH_CHECK(t->device() == x.device() && t->scalar_type() == dtype,
                "x, y, gate, weight and bias must share dtype and XPU device");
    TORCH_CHECK(t->is_contiguous(), "all inputs must be contiguous");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0,
                "all input pointers must be 16-byte aligned");
  }
  TORCH_CHECK(y.sizes() == x.sizes(), "y must have the same shape as x");
  TORCH_CHECK(weight.dim() == 1 && weight.numel() == width &&
                  bias.dim() == 1 && bias.numel() == width,
              "LayerNorm weight and bias must have shape [K]");
  // Match gate_msa.squeeze(): [K], [1,1,K], or [M,1,K] in Wan.
  const auto squeezed = gate.squeeze();
  TORCH_CHECK((squeezed.dim() == 1 && squeezed.numel() == width) ||
                  (squeezed.dim() == 2 && squeezed.sizes() == x.sizes()),
              "gate.squeeze() must have shape [K] or [M,K]");
  TORCH_CHECK(std::isfinite(eps) && eps > 0.0, "eps must be finite and positive");
  const int64_t gate_stride = gate.numel() == width ? 0 : width;
  const c10::DeviceGuard guard(x.device());
  auto q = torch::empty_like(x, x.options().dtype(at::ScalarType::Float8_e4m3fn));
  auto scale = torch::empty({x.size(0), width / 32},
                            x.options().dtype(at::ScalarType::Float8_e8m0fnu));
  auto& queue = c10::xpu::getCurrentXPUStream(x.get_device()).queue();
  switch (num_heads) {
#define LAUNCH_HEADS(Heads)                                                \
    case Heads:                                                           \
      launch_width<Heads * kHeadDim>(                                      \
          queue, x, y, gate, weight, bias, q, scale,                        \
          static_cast<float>(eps), gate_stride);                           \
      break
    LAUNCH_HEADS(16);
    LAUNCH_HEADS(24);
    LAUNCH_HEADS(32);
    LAUNCH_HEADS(40);
    LAUNCH_HEADS(64);
#undef LAUNCH_HEADS
    default: {
      // Runtime fallback uses 256 threads. Account for all three local
      // accessors before submitting a shape that could exhaust device SLM.
      const int64_t read_len = dtype == at::kFloat ? 4 :
                               dtype == at::kHalf ? 8 : 16;
      const int64_t tile = 256 * read_len;
      const int64_t padded_width = ((width + tile - 1) / tile) * tile;
      const int64_t slm_bytes =
          (tile + padded_width) * x.element_size() + width / 8;
      TORCH_CHECK(slm_bytes <= queue.get_device().get_info<
                      sycl::info::device::local_mem_size>(),
                  "K exceeds local-memory capacity for this dtype/device");
      launch_width<0>(queue, x, y, gate, weight, bias, q, scale,
                      static_cast<float>(eps), gate_stride);
    }
  }
  return {q, scale, x};
}

}  // namespace FLASH_NAMESPACE

