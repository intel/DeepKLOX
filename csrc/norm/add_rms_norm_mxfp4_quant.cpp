// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Fused residual add + RMSNorm + MXFP4 (E2M1, group-32 E8M0 scale) quant.
//
// Per token row m:
//   residual[m] = bf16(x[m] + residual[m])            (in place, optional)
//   normed[m]   = bf16(s * rsqrt(mean(s^2) + eps) * weight), s = residual[m]
//   q[m], scale[m] = MXFP4(normed[m])                 (normed is optional)
// Numerics match vLLM's fused_add_rms_norm followed by
// per_token_group_quant_mxfp4 on the BF16/FP16 normed tensor.

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"

#include <c10/core/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "namespace_config.h"

#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

using bf16_t = sycl::ext::oneapi::bfloat16;

constexpr int kSgSize = 32;
constexpr int kGroupSize = 32;
constexpr int kMaxWorkGroup = 1024;
constexpr float kFp4Max = 6.0f;
constexpr float kQuantEps = 1e-10f;  // as vLLM's per_token_group_quant_mxfp4

template <int N>
struct alignas(N * 4) U32xN {
  uint32_t v[N];
};

template <typename T>
inline float lo16(uint32_t w) {
  return static_cast<float>(sycl::bit_cast<T>(static_cast<uint16_t>(w)));
}

template <typename T>
inline float hi16(uint32_t w) {
  return static_cast<float>(sycl::bit_cast<T>(static_cast<uint16_t>(w >> 16)));
}

template <typename T>
inline uint32_t pack2(float lo, float hi) {
  return static_cast<uint32_t>(sycl::bit_cast<uint16_t>(static_cast<T>(lo))) |
         (static_cast<uint32_t>(sycl::bit_cast<uint16_t>(static_cast<T>(hi)))
          << 16);
}

// Smallest power of two >= x (x a positive normal float below 2^127): its
// biased exponent, which is also the E8M0 code.
inline uint32_t pow2_ceil_exp(float x) {
  const uint32_t b = sycl::bit_cast<uint32_t>(x);
  return (b >> 23) + ((b & 0x007FFFFFu) != 0u);
}

// Eight values already scaled and clamped to [-6, 6] -> eight E2M1 nibbles
// (nibble k = value k), rounding through BF16 and then to nearest-even.
// Must be reached by every lane of the sub-group.
inline uint32_t e2m1_pack8(const uint32_t (&bf16x2)[4]) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint32_t dst;
  asm("{\n"
      ".decl OUT_UD v_type=G type=UD num_elts=32 alias=<%0,0>\n"
      ".decl A_UD   v_type=G type=UD num_elts=32 alias=<%1,0>\n"
      ".decl B_UD   v_type=G type=UD num_elts=32 alias=<%2,0>\n"
      ".decl C_UD   v_type=G type=UD num_elts=32 alias=<%3,0>\n"
      ".decl D_UD   v_type=G type=UD num_elts=32 alias=<%4,0>\n"
      ".decl T0_UD  v_type=G type=UD num_elts=32 align=wordx32\n"
      ".decl T1_UD  v_type=G type=UD num_elts=32 align=wordx32\n"
      "dnscl.bftoe2m1.mode0.rne (M1_NM, 16) T0_UD.0 A_UD.0 C_UD.0 %%null.0\n"
      "dnscl.bftoe2m1.mode0.rne (M5_NM, 16) T0_UD.64 A_UD.64 C_UD.64 "
      "%%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M1_NM, 16) T1_UD.0 B_UD.0 D_UD.0 %%null.0\n"
      "dnscl.bftoe2m1.mode2.rne (M5_NM, 16) T1_UD.64 B_UD.64 D_UD.64 "
      "%%null.0\n"
      "or (M1_NM, 32) OUT_UD(0,0)<1> T0_UD(0,0)<1;1,0> T1_UD(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(bf16x2[0]), "rw"(bf16x2[1]), "rw"(bf16x2[2]), "rw"(bf16x2[3]));
  return dst;
#else
  (void)bf16x2;
  return 0;
#endif
}

template <typename T, bool HasResidual, bool WriteNormed, int VPL>
class AddRmsNormMxfp4QuantKernel;

// VPL 16-byte vectors (8 * VPL contiguous elements) per lane; a group-32
// spans 4 / VPL lanes.
template <typename T, bool HasResidual, bool WriteNormed, int VPL>
void launch_typed(sycl::queue& queue, int64_t num_tokens, int hidden_size,
                  float eps, const T* x, T* residual, const T* weight,
                  uint8_t* q_out, uint8_t* scale_out, T* normed) {
  static_assert(VPL == 1 || VPL == 2 || VPL == 4);
  static constexpr int kElems = 8 * VPL;
  static constexpr int kLanesPerGroup = kGroupSize / kElems;
  using Vec = U32xN<4>;

  struct Kernel {
    const T* __restrict__ x;
    T* __restrict__ residual;
    const T* __restrict__ weight;
    uint8_t* __restrict__ q_out;
    uint8_t* __restrict__ scale_out;
    T* __restrict__ normed;
    int hidden_size;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return sycl::ext::oneapi::experimental::properties{
          sycl::ext::oneapi::experimental::sub_group_size<kSgSize>,
          DEEPKLOX_GRF_PROP(VPL == 4 ? 256 : 128)};
    }

    [[intel::kernel_args_restrict]] void operator()(
        sycl::nd_item<1> item) const {
      const int64_t token = item.get_group(0);
      const int lid = static_cast<int>(item.get_local_id(0));
      const int col = lid * kElems;
      const bool active = col < hidden_size;
      const int64_t row = token * hidden_size + col;

      float vals[kElems];
      float sum_sq = 0.0f;
#pragma unroll
      for (int e = 0; e < kElems; ++e) vals[e] = 0.0f;
      if (active) {
        const auto* xv = reinterpret_cast<const Vec*>(x + row);
        Vec xw[VPL];
#pragma unroll
        for (int c = 0; c < VPL; ++c) xw[c] = xv[c];
        if constexpr (HasResidual) {
          auto* rv = reinterpret_cast<Vec*>(residual + row);
          Vec rw[VPL];
#pragma unroll
          for (int c = 0; c < VPL; ++c) rw[c] = rv[c];
#pragma unroll
          for (int c = 0; c < VPL; ++c) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              const uint32_t s = pack2<T>(
                  lo16<T>(xw[c].v[w]) + lo16<T>(rw[c].v[w]),
                  hi16<T>(xw[c].v[w]) + hi16<T>(rw[c].v[w]));
              rw[c].v[w] = s;
              vals[c * 8 + w * 2] = lo16<T>(s);
              vals[c * 8 + w * 2 + 1] = hi16<T>(s);
            }
          }
#pragma unroll
          for (int c = 0; c < VPL; ++c) rv[c] = rw[c];
        } else {
#pragma unroll
          for (int c = 0; c < VPL; ++c) {
#pragma unroll
            for (int w = 0; w < 4; ++w) {
              vals[c * 8 + w * 2] = lo16<T>(xw[c].v[w]);
              vals[c * 8 + w * 2 + 1] = hi16<T>(xw[c].v[w]);
            }
          }
        }
#pragma unroll
        for (int e = 0; e < kElems; ++e) sum_sq += vals[e] * vals[e];
      }

      sum_sq = sycl::reduce_over_group(item.get_group(), sum_sq,
                                       sycl::plus<float>());
      const float inv_rms =
          sycl::rsqrt(sum_sq / static_cast<float>(hidden_size) + eps);

      float amax = kQuantEps;
      if (active) {
        const auto* wv = reinterpret_cast<const Vec*>(weight + col);
        Vec nw[VPL];
#pragma unroll
        for (int c = 0; c < VPL; ++c) {
          const Vec ww = wv[c];
#pragma unroll
          for (int w = 0; w < 4; ++w) {
            const uint32_t n = pack2<T>(
                vals[c * 8 + w * 2] * inv_rms * lo16<T>(ww.v[w]),
                vals[c * 8 + w * 2 + 1] * inv_rms * hi16<T>(ww.v[w]));
            nw[c].v[w] = n;
            vals[c * 8 + w * 2] = lo16<T>(n);
            vals[c * 8 + w * 2 + 1] = hi16<T>(n);
          }
        }
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
          amax = sycl::fmax(amax, sycl::fabs(vals[e]));
        }
        if constexpr (WriteNormed) {
          auto* ov = reinterpret_cast<Vec*>(normed + row);
#pragma unroll
          for (int c = 0; c < VPL; ++c) ov[c] = nw[c];
        }
      }

      // hidden_size % 32 == 0 keeps a group's lanes all active or all not.
      auto sg = item.get_sub_group();
#pragma unroll
      for (int off = 1; off < kLanesPerGroup; off <<= 1) {
        amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, off));
      }
      const uint32_t exp = pow2_ceil_exp(
          sycl::fmax(sycl::fabs(amax / kFp4Max), kQuantEps));
      const float inv_scale = sycl::bit_cast<float>((254u - exp) << 23);

      U32xN<VPL> packed;
#pragma unroll
      for (int c = 0; c < VPL; ++c) {
        uint32_t words[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
          const float s0 = sycl::fmax(
              -kFp4Max, sycl::fmin(vals[c * 8 + w * 2] * inv_scale, kFp4Max));
          const float s1 = sycl::fmax(
              -kFp4Max,
              sycl::fmin(vals[c * 8 + w * 2 + 1] * inv_scale, kFp4Max));
          if constexpr (std::is_same_v<T, bf16_t>) {
            // BF16 times a power of two stays exact in BF16: truncate.
            words[w] = (sycl::bit_cast<uint32_t>(s1) & 0xFFFF0000u) |
                       (sycl::bit_cast<uint32_t>(s0) >> 16);
          } else {
            words[w] = pack2<bf16_t>(s0, s1);
          }
        }
        packed.v[c] = e2m1_pack8(words);
      }

      if (active) {
        *reinterpret_cast<U32xN<VPL>*>(q_out + row / 2) = packed;
        if (lid % kLanesPerGroup == 0) {
          scale_out[row / kGroupSize] = static_cast<uint8_t>(exp);
        }
      }
    }
  };

  const int lanes = hidden_size / kElems;
  const int wg = (lanes + kSgSize - 1) / kSgSize * kSgSize;
  deepklox::nd_launch<
      AddRmsNormMxfp4QuantKernel<T, HasResidual, WriteNormed, VPL>>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(num_tokens) * wg),
                        sycl::range<1>(wg)),
      Kernel{x, residual, weight, q_out, scale_out, normed, hidden_size, eps});
}

template <typename T, int VPL>
void dispatch_flags(sycl::queue& queue, int64_t num_tokens, int hidden_size,
                    float eps, const T* xp, T* rp, const T* wp, uint8_t* qp,
                    uint8_t* sp, T* np) {
#define LAUNCH(R, N)                                                      \
  launch_typed<T, R, N, VPL>(queue, num_tokens, hidden_size, eps, xp, rp, \
                             wp, qp, sp, np)
  if (rp && np) {
    LAUNCH(true, true);
  } else if (rp) {
    LAUNCH(true, false);
  } else if (np) {
    LAUNCH(false, true);
  } else {
    LAUNCH(false, false);
  }
#undef LAUNCH
}

template <typename T>
void dispatch(sycl::queue& queue, int64_t num_tokens, int hidden_size,
              float eps, const at::Tensor& x, at::Tensor* residual,
              const at::Tensor& weight, at::Tensor& q, at::Tensor& scale,
              at::Tensor* normed) {
  const T* xp = reinterpret_cast<const T*>(x.data_ptr());
  T* rp = residual ? reinterpret_cast<T*>(residual->data_ptr()) : nullptr;
  const T* wp = reinterpret_cast<const T*>(weight.data_ptr());
  auto* qp = reinterpret_cast<uint8_t*>(q.data_ptr());
  auto* sp = reinterpret_cast<uint8_t*>(scale.data_ptr());
  T* np = normed ? reinterpret_cast<T*>(normed->data_ptr()) : nullptr;
  // Few tokens: spread each row over more lanes. Otherwise one lane per
  // group-32, which keeps more rows in flight per Xe core.
  if (num_tokens <= 16 && hidden_size / 8 <= kMaxWorkGroup) {
    dispatch_flags<T, 1>(queue, num_tokens, hidden_size, eps, xp, rp, wp, qp,
                         sp, np);
  } else {
    dispatch_flags<T, 4>(queue, num_tokens, hidden_size, eps, xp, rp, wp, qp,
                         sp, np);
  }
}

bool aligned16(const at::Tensor& t) {
  return reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0;
}

}  // namespace

namespace FLASH_NAMESPACE {

std::vector<at::Tensor> add_rms_norm_mxfp4_quant(
    const at::Tensor& x, const c10::optional<at::Tensor>& residual,
    const at::Tensor& weight, double eps, bool return_normed) {
  TORCH_CHECK(x.is_xpu(), "x must be an XPU tensor");
  TORCH_CHECK(x.dim() == 2, "x must be 2-D [M, K]");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 || x.scalar_type() == at::kHalf,
              "x must be bfloat16 or float16");
  const int64_t num_tokens = x.size(0);
  const int64_t hidden_size = x.size(1);
  TORCH_CHECK(hidden_size > 0 && hidden_size % kGroupSize == 0,
              "K must be a positive multiple of 32, got ", hidden_size);
  TORCH_CHECK(hidden_size <= kMaxWorkGroup * kGroupSize, "K must be <= ",
              kMaxWorkGroup * kGroupSize, ", got ", hidden_size);
  TORCH_CHECK(weight.device() == x.device() && weight.is_contiguous() &&
                  weight.scalar_type() == x.scalar_type() &&
                  weight.numel() == hidden_size,
              "weight must be a contiguous [K] tensor with x's dtype/device");
  TORCH_CHECK(aligned16(x) && aligned16(weight),
              "x and weight must be 16-byte aligned");
  at::Tensor res;
  if (residual.has_value()) {
    res = *residual;
    TORCH_CHECK(res.device() == x.device() && res.is_contiguous() &&
                    res.scalar_type() == x.scalar_type() &&
                    res.sizes() == x.sizes(),
                "residual must be a contiguous tensor matching x");
    TORCH_CHECK(aligned16(res), "residual must be 16-byte aligned");
  }

  const c10::DeviceGuard device_guard(x.device());
  TORCH_CHECK(is_xe3p_arch(), "add_rms_norm_mxfp4_quant: requires Xe3P (CRI)");

  auto q = at::empty({num_tokens, hidden_size / 2}, x.options().dtype(at::kByte));
  auto scale = at::empty({num_tokens, hidden_size / kGroupSize},
                         x.options().dtype(at::ScalarType::Float8_e8m0fnu));
  at::Tensor normed = return_normed ? at::empty_like(x) : at::Tensor();
  if (num_tokens == 0) {
    return {q, scale, normed};
  }

  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  at::Tensor* rp = residual.has_value() ? &res : nullptr;
  at::Tensor* np = return_normed ? &normed : nullptr;
  const int k = static_cast<int>(hidden_size);
  const float e = static_cast<float>(eps);
  if (x.scalar_type() == at::kBFloat16) {
    dispatch<bf16_t>(queue, num_tokens, k, e, x, rp, weight, q, scale, np);
  } else {
    dispatch<sycl::half>(queue, num_tokens, k, e, x, rp, weight, q, scale,
                         np);
  }
  return {q, scale, normed};
}

}  // namespace FLASH_NAMESPACE

