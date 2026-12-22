// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Wan projected Q/K RMSNorm + interleaved RoPE.
//
// This replaces the non-TP norm/reshape/RoPE portion of infer_self_attn. The
// Q/K/V projections remain in the model's GEMM implementation. Q and K are
// updated in place, matching the default FlashInfer RoPE dataflow.

#include <sycl/sycl.hpp>
#include "../register_policy.h"
#include "../sycl_launch.h"

#include <c10/xpu/XPUStream.h>
#include <ATen/CPUGeneratorImpl.h>
#include <torch/all.h>

#include "namespace_config.h"

#include <cstdint>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <string>
#include <type_traits>
#include <vector>


namespace deepklox::wan {

using bf16_t = sycl::ext::oneapi::bfloat16;

template <int SubGroupSize>
inline auto grf128_properties(size_t scratch_bytes) {
  return sycl::ext::oneapi::experimental::properties{
  sycl::ext::oneapi::experimental::sub_group_size<SubGroupSize>,
  DEEPKLOX_GRF_PROP(128),
  sycl::ext::oneapi::experimental::work_group_scratch_size(scratch_bytes)};
}

template <typename scalar_t, size_t vec_size>
struct alignas(vec_size * sizeof(scalar_t)) vec_n_t {
  scalar_t val[vec_size];
};

namespace mxfp4 {

constexpr float kFp4Max = 6.0f;

// Ceil to power-of-2 via IEEE754 bit hack; also returns biased exponent.
inline float fast_ceil_pow2(float x, uint32_t& out_scale_exp) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  if (bits & 0x7FFFFF) {
    bits = (bits + 0x800000) & 0xFF800000u;
  }
  out_scale_exp = bits >> 23;
  return sycl::bit_cast<float>(bits);
}

template <typename scalar_t>
inline float mxfp4_scale_clamp_asm(
    const scalar_t& src, float inv_scale) {
  const float scaled = static_cast<float>(src) * inv_scale;
  return sycl::fmax(-kFp4Max, sycl::fmin(scaled, kFp4Max));
}

// bfloat16 -> sat(bf16*scale, +/-6) -> float
#if defined(__SYCL_DEVICE_ONLY__)
template <>
inline float mxfp4_scale_clamp_asm<at::BFloat16>(
    at::BFloat16 const& src, float inv_scale) {
  sycl::ext::oneapi::bfloat16 a =
      sycl::bit_cast<sycl::ext::oneapi::bfloat16>(src);
  float dst;
  asm("{\n"
      ".decl IN_BF   v_type=G type=BF num_elts=16 alias=<%1,0>\n"
      ".decl OUT_F   v_type=G type=F  num_elts=16 alias=<%0,0>\n"
      ".decl SCALE_F v_type=G type=F  num_elts=16 alias=<%2,0>\n"
      ".decl TMP_F   v_type=G type=F  num_elts=16 align=32\n"
      "mov  (M1_NM, 16) TMP_F(0,0)<1>  IN_BF(0,0)<1;1,0>\n"
      "mul  (M1_NM, 16) TMP_F(0,0)<1>  TMP_F(0,0)<1;1,0>  SCALE_F(0,0)<0;1,0>\n"
      "min  (M1_NM, 16) TMP_F(0,0)<1>  TMP_F(0,0)<1;1,0>  0x40C00000:f\n"
      "max  (M1_NM, 16) OUT_F(0,0)<1>  TMP_F(0,0)<1;1,0>  0xC0C00000:f\n"
      "}\n"
      : "=rw"(dst)
      : "rw"(a), "rw"(inv_scale));
  return dst;
}
#endif

inline uint32_t dnscl_bf16x8_to_e2m1(
    uint32_t first, uint32_t second, uint32_t third, uint32_t fourth) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint32_t destination;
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
      : "=rw"(destination)
      : "rw"(first), "rw"(second), "rw"(third), "rw"(fourth));
  return destination;
#else
  return first ^ second ^ third ^ fourth;
#endif
}

inline float pow2_ceil_scale(float value, float& inverse_scale) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(value);
  const uint32_t exponent =
      (bits >> 23) + ((bits & 0x007fffffu) != 0u);
  float scale;
  if (bits >= 0x00800000u && exponent <= 253u) {
    scale = sycl::bit_cast<float>(exponent << 23);
    inverse_scale = sycl::bit_cast<float>((254u - exponent) << 23);
  } else {
    const bool tiny = bits < 0x00800000u;
    const uint32_t scaled_bits = sycl::bit_cast<uint32_t>(
        tiny ? value * 0x1p64f : value);
    const uint32_t scaled_exponent = sycl::min(
        (scaled_bits >> 23) + ((scaled_bits & 0x007fffffu) != 0u),
        255u);
    scale = sycl::bit_cast<float>(scaled_exponent << 23) *
            (tiny ? 0x1p-64f : 1.0f);
    if (sycl::isnan(value)) {
      scale = value;
    }
    inverse_scale = 1.0f / scale;
  }
  return scale;
}

inline float mxfp4_pow2_scale(
    float absmax, float epsilon, float& inverse_scale) {
  return pow2_ceil_scale(
      sycl::fmax(sycl::fabs(absmax / kFp4Max), epsilon), inverse_scale);
}

inline uint8_t native_scale(float absmax, float& inverse_scale) {
  const uint32_t bits = sycl::bit_cast<uint32_t>(absmax);
  const uint32_t scale = bits == 0 ? 127u : static_cast<uint32_t>(sycl::max(
      int(bits >> 23) - 2 + int((bits & 0x007fffffu) > 0x00400000u), 0));
  inverse_scale = sycl::bit_cast<float>((254u - scale) << 23);
  return static_cast<uint8_t>(scale);
}

template <typename scalar_t>
inline uint32_t mxfp4_pack8(
    const float (&values)[8], float inverse_scale) {
  uint32_t bf16_words[4];
#pragma unroll
  for (int index = 0; index < 4; ++index) {
    const float first = sycl::fmax(
        -kFp4Max,
        sycl::fmin(values[2 * index] * inverse_scale, kFp4Max));
    const float second = sycl::fmax(
        -kFp4Max,
        sycl::fmin(values[2 * index + 1] * inverse_scale, kFp4Max));
    const uint32_t first_bits = sycl::bit_cast<uint16_t>(bf16_t(first));
    const uint32_t second_bits = sycl::bit_cast<uint16_t>(bf16_t(second));
    bf16_words[index] = first_bits | (second_bits << 16);
  }
  return dnscl_bf16x8_to_e2m1(
      bf16_words[0], bf16_words[1], bf16_words[2], bf16_words[3]);
}

}  // namespace mxfp4

namespace mx {

constexpr int kVec = 8;

inline uint8_t fcvt_half_e4m3(sycl::half value) {
#if defined(__SYCL_DEVICE_ONLY__)
  uint8_t destination;
  asm("{\n"
      ".decl IN_HF v_type=G type=HF num_elts=32 alias=<%1,0>\n"
      ".decl OUT_B v_type=G type=B  num_elts=32 alias=<%0,0>\n"
      "fcvt (M1_NM, 32) OUT_B(0,0)<1>  IN_HF(0,0)<1;1,0>\n"
      "}\n"
      : "=rw"(destination)
      : "rw"(value));
  return destination;
#else
  return 0;
#endif
}

inline sycl::half fp32_to_fp16_round_to_odd(float value) {
  const sycl::half rounded = static_cast<sycl::half>(value);
  const float restored = static_cast<float>(rounded);
  const uint16_t bits = sycl::bit_cast<uint16_t>(rounded);
  const bool fix = restored != value && (bits & 1u) == 0;
  const uint16_t step =
      sycl::fabs(restored) > sycl::fabs(value) ? 0xffffu : 1u;
  return sycl::bit_cast<sycl::half>(
      static_cast<uint16_t>(bits + (fix ? step : 0u)));
}

inline float quant_group_absmax(
    sycl::sub_group sub_group, float value, int lanes) {
  for (int offset = 1; offset < lanes; offset <<= 1) {
    value = sycl::fmax(
        value, sycl::permute_group_by_xor(sub_group, value, offset));
  }
  return value;
}

template <typename fp8_t>
inline float mxfp8_scale(float absmax, float& inverse_scale) {
  constexpr float kFp8Max = 448.0f;
  const float value = sycl::fmax(
      absmax / kFp8Max, 1.0f / (kFp8Max * 512.0f));
  return mxfp4::pow2_ceil_scale(value, inverse_scale);
}

using fp8x8_t = vec_n_t<uint8_t, kVec>;

template <typename fp8_t>
inline fp8x8_t mxfp8_pack8(
    const float (&values)[kVec], float inverse_scale) {
  constexpr float kFp8Max = 448.0f;
  fp8x8_t packed;
#pragma unroll
  for (int index = 0; index < kVec; ++index) {
    const float scaled = sycl::fmax(
        -kFp8Max,
        sycl::fmin(values[index] * inverse_scale, kFp8Max));
    packed.val[index] =
      fcvt_half_e4m3(fp32_to_fp16_round_to_odd(scaled));
  }
  return packed;
}

}  // namespace mx

constexpr int kHeadDim = 128;  // qkv is [tokens, 3, dynamic_num_heads, 128].
constexpr int kPairsPerHead = kHeadDim / 2;

class WanNormRopeQuantMxfp8Kernel;
template <int Heads, int Threads> class WanNormRopeWidthKernel;
template <int Heads, int Threads, bool BF16Scores> class WanNormRopeQuantMxfp4WidthKernel;
template <int Heads, int Threads> class WanNormRopeQuantMxfp8WidthKernel;

enum class RingPrecision : uint8_t { kBf16, kFp8Mixed, kMxFp4, kMxFp8 };

inline uint8_t encode_e8m0(float scale) {
  return static_cast<uint8_t>(sycl::bit_cast<uint32_t>(scale) >> 23);
}

inline float round_to_bf16(float value) {
  return static_cast<float>(bf16_t(value));
}

// BF16 path: RMSNorm and interleaved RoPE for Q/K; copy V unchanged.
template <int Heads, int kWorkGroupSize>
void launch_wan_norm_rope(
    sycl::queue& queue,
    bf16_t* qkv,
    bf16_t* q_output,
    bf16_t* k_output,
    bf16_t* v_output,
    const bf16_t* q_weight,
    const bf16_t* k_weight,
    const float* cos_sin,
    const int64_t* positions,
    int64_t tokens,
    int64_t heads,
    float epsilon) {
  constexpr int kSubGroupSize = 32;
  constexpr int kRowsPerWorkGroup =
      Heads == 24 || Heads == 32 || Heads == 64 ||
          (Heads == 40 && kWorkGroupSize == 512)
        ? 2 : 1;
  constexpr int kThreadsPerRow = kWorkGroupSize / kRowsPerWorkGroup;
  constexpr int kSubGroupsPerRow = kThreadsPerRow / kSubGroupSize;
  constexpr int kPairsPerAccess = 2;
    constexpr int kSavedAccesses = Heads == 0 ? 1 :
      (Heads * kPairsPerHead / kPairsPerAccess + kThreadsPerRow - 1) /
      kThreadsPerRow;
  static_assert(kWorkGroupSize % kSubGroupSize == 0);
  static_assert(kWorkGroupSize >= kHeadDim);
  static_assert(kThreadsPerRow % kSubGroupSize == 0);
  static_assert(kThreadsPerRow >= kSubGroupSize);
  static_assert(kSubGroupsPerRow <= kSubGroupSize);
  static_assert(kPairsPerHead % kPairsPerAccess == 0);
  static_assert(kPairsPerAccess % 2 == 0);

      const int64_t width = heads * kHeadDim;
  if (tokens == 0) {
    return;
  }
  struct Kernel {
    bf16_t *qkv, *q_output, *k_output, *v_output;
    const bf16_t *q_weight, *k_weight;
    const float* cos_sin;
    const int64_t* positions;
    int64_t tokens, width;
    float epsilon;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return grf128_properties<kSubGroupSize>(
          kRowsPerWorkGroup * (kHeadDim + kSubGroupsPerRow) * sizeof(float));
    }
    void operator()(sycl::nd_item<1> item) const {
          float* rope_slm = deepklox::scratch_ptr<float>();
          float* row_sums = rope_slm + kRowsPerWorkGroup * kHeadDim;
          const int kAccessesPerThread = Heads == 0 ?
              (width / (2 * kPairsPerAccess) + kThreadsPerRow - 1) / kThreadsPerRow
            : kSavedAccesses;

            const int64_t work_group_index = item.get_group(0);
          // Interleave Q/K/V groups while retaining the tuned row count.
          const int tensor_kind = work_group_index % 3;
          const int thread = static_cast<int>(item.get_local_id(0));
          const int row_in_group = thread / kThreadsPerRow;
          const int row_thread = thread % kThreadsPerRow;
          const int64_t logical_token = (work_group_index / 3) * kRowsPerWorkGroup + row_in_group;
          const bool valid_token = logical_token < tokens;
          const int64_t token = valid_token ? logical_token : tokens - 1;
          const auto sub_group = item.get_sub_group();
          const int lane = static_cast<int>(sub_group.get_local_linear_id());
          const int pairs_per_row = static_cast<int>(width / 2);
          bf16_t* row = qkv + (token * 3 + tensor_kind) * width;
          using packed_vec_t = vec_n_t<uint32_t, kPairsPerAccess>;
          packed_vec_t* packed_row = reinterpret_cast<packed_vec_t*>(row);
          auto* output = reinterpret_cast<packed_vec_t*>(
              (tensor_kind == 0
                   ? q_output
                   : (tensor_kind == 1 ? k_output : v_output)) +
              token * width);

          const volatile uint16_t* weight =
              reinterpret_cast<const volatile uint16_t*>(
                  tensor_kind == 1 ? k_weight : q_weight);

          float sum_squares_0 = 0.0f;
          float sum_squares_1 = 0.0f;
          float sum_squares_2 = 0.0f;
          float sum_squares_3 = 0.0f;
          // Keep each lane's packed input live across the RMS reduction.
          packed_vec_t input_values[kSavedAccesses];
#pragma unroll
          for (int index = 0; index < kAccessesPerThread; ++index) {
            const int column = row_thread + index * kThreadsPerRow;
            if (valid_token && column < pairs_per_row / kPairsPerAccess) {
              const packed_vec_t packed = packed_row[column];
              if(2 == tensor_kind) {
                output[column] = packed;
              } else {
                if constexpr (Heads != 0) input_values[index] = packed;
#pragma unroll
                for (int word = 0; word < kPairsPerAccess; word += 2) {
                  const uint32_t packed_lo = packed.val[word];
                const uint32_t packed_hi = packed.val[word + 1];
                const float value_0 = sycl::bit_cast<float>(packed_lo << 16);
                const float value_1 = sycl::bit_cast<float>(
                    packed_lo & 0xffff0000u);
                const float value_2 = sycl::bit_cast<float>(packed_hi << 16);
                const float value_3 = sycl::bit_cast<float>(
                    packed_hi & 0xffff0000u);
                sum_squares_0 = sycl::fma(value_0, value_0, sum_squares_0);
                sum_squares_1 = sycl::fma(value_1, value_1, sum_squares_1);
                sum_squares_2 = sycl::fma(value_2, value_2, sum_squares_2);
                sum_squares_3 = sycl::fma(value_3, value_3, sum_squares_3);
                }
              }
            }
          }
          if(2==tensor_kind) {
            return;
          }
          if (valid_token) {
            const int64_t rope_token = positions == nullptr
                ? token
                : reinterpret_cast<const volatile int64_t*>(positions)[token];
#pragma unroll
            for (int column = row_thread; column < kHeadDim;
                 column += kThreadsPerRow) {
              rope_slm[row_in_group * kHeadDim + column] =
                reinterpret_cast<const volatile float*>(
                    cos_sin)[rope_token * kHeadDim + column];
            }
          }
          const float local_sum_squares =
              (sum_squares_0 + sum_squares_1) +
              (sum_squares_2 + sum_squares_3);
          const float subgroup_sum = sycl::reduce_over_group(
              sub_group, local_sum_squares, sycl::plus<float>());
          if (lane == 0) {
            row_sums[thread / kSubGroupSize] = subgroup_sum;
          }
          // Publish RoPE values to the other subgroups.
          sycl::group_barrier(item.get_group());
          const float partial_sum = lane < kSubGroupsPerRow
              ? row_sums[row_in_group * kSubGroupsPerRow + lane]
              : 0.0f;
          const float sum_squares = sycl::reduce_over_group(
              sub_group, partial_sum, sycl::plus<float>());
          const float inverse_rms = sycl::rsqrt(
              sum_squares / static_cast<float>(width) + epsilon);
#pragma unroll
          for (int index = 0; index < kAccessesPerThread; ++index) {
            const int column = row_thread + index * kThreadsPerRow;
            if (valid_token && column < pairs_per_row / kPairsPerAccess) {
              // Arbitrary head counts use a streaming second pass instead of
              // a fixed-size private array. Common widths retain saved loads.
              packed_vec_t packed_output;
              if constexpr (Heads == 0) {
                packed_output = packed_row[column];
              } else {
                packed_output = input_values[index];
              }
#pragma unroll
              for (int word = 0; word < kPairsPerAccess; ++word) {
                const int pair = column * kPairsPerAccess + word;
                const uint32_t packed = packed_output.val[word];
                const float first = sycl::bit_cast<float>(packed << 16);
                const float second = sycl::bit_cast<float>(
                    packed & 0xffff0000u);
                const float first_value = static_cast<float>(bf16_t(
                    round_to_bf16(first * inverse_rms) *
                    static_cast<float>(sycl::bit_cast<bf16_t>(
                    weight[2 * pair]))));
                const float second_value = static_cast<float>(bf16_t(
                    round_to_bf16(second * inverse_rms) *
                    static_cast<float>(sycl::bit_cast<bf16_t>(
                    weight[2 * pair + 1]))));
                const int rope_offset =
                    row_in_group * kHeadDim + pair % kPairsPerHead;
                const float cosine = rope_slm[rope_offset];
                const float sine = rope_slm[rope_offset + kPairsPerHead];
                const bf16_t first_result = bf16_t(
                    first_value * cosine - second_value * sine);
                const bf16_t second_result = bf16_t(
                    first_value * sine + second_value * cosine);
                packed_output.val[word] =
                    static_cast<uint32_t>(
                        sycl::bit_cast<uint16_t>(first_result)) |
                    (static_cast<uint32_t>(
                         sycl::bit_cast<uint16_t>(second_result)) << 16);
              }
              output[column] = packed_output;
            }
          }

    }
  };
  deepklox::nd_launch<WanNormRopeWidthKernel<Heads, kWorkGroupSize>>(
      queue,
      sycl::nd_range<1>(
          sycl::range<1>(3 * ((tokens + kRowsPerWorkGroup - 1) / kRowsPerWorkGroup) * kWorkGroupSize),
          sycl::range<1>(kWorkGroupSize)),
      Kernel{qkv, q_output, k_output, v_output, q_weight, k_weight,
             cos_sin, positions, tokens, width, epsilon});
}

constexpr int kVTileRows = 64;
constexpr int kVBlockRows = 32;
constexpr int kVMxfp8SlmWords = kVTileRows * (kPairsPerHead + 1);
constexpr int kVMxfp4SlmWords =
    kVTileRows * (kPairsPerHead + 1) + kVBlockRows * kHeadDim / 8 + kHeadDim;

// Device-only V tile body, called by the shared Q/K/V launch.
template <bool BF16Scores>
inline void wan_v_quant_mxfp4(
    sycl::nd_item<1> item,
    uint32_t* slm,
    int64_t head,
    int64_t tile,
    const bf16_t* qkv,
    uint8_t* v_quant,
    uint8_t* v_scales,
    int64_t tokens,
    int64_t heads) {
  constexpr int kWorkGroupSize = 128;
  constexpr int kTileRows = kVTileRows;
  constexpr int kInputStride = kPairsPerHead + 1;
  constexpr int kOutputOffset = kTileRows * kInputStride;
  constexpr int kScaleOffset = kOutputOffset + kVBlockRows * kHeadDim / 8;
  const int64_t tiles = (tokens + kTileRows - 1) / kTileRows;
  const int thread = static_cast<int>(item.get_local_id(0));
  using input_vec_t = vec_n_t<uint32_t, 8>;
#pragma unroll
    for (int slot = 0; slot < kTileRows / 16; ++slot) {
      if (thread < kWorkGroupSize) {
        const int word = (slot * kWorkGroupSize + thread) * 8;
        const int row = word / kPairsPerHead;
        const int column = word % kPairsPerHead;
        const int source_key =
          BF16Scores ? 2 * (row >> 3) + 16 * ((row >> 1) & 3) + (row & 1)
                     : (row >> 1) + 32 * (row & 1);
      const int64_t token = tile * kTileRows + source_key;
        input_vec_t packed{};
        if (token < tokens) {
          packed = *reinterpret_cast<const input_vec_t*>(
              qkv + ((token * 3 + 2) * heads + head) * kHeadDim + column * 2);
        }
#pragma unroll
        for (int index = 0; index < 8; ++index) {
          slm[row * kInputStride + column + index] = packed.val[index];
        }
      }
    }
    sycl::group_barrier(item.get_group());

#pragma unroll
  for (int block = 0; block < 2; ++block) {
    // Each lane owns one column of the current 32-token quant group.
    if (thread < kWorkGroupSize) {
      float values[4][8];
      float absmax = 0.0f;
#pragma unroll
      for (int row = 0; row < 32; ++row) {
        const int input_row = block * kVBlockRows + row;
        const uint32_t word = slm[input_row * kInputStride + thread / 2];
        const uint16_t bits = word >> (16 * (thread & 1));
        const float value = float(sycl::bit_cast<bf16_t>(bits));
        values[row / 8][row % 8] = value;
        absmax = sycl::fmax(absmax, sycl::fabs(value));
      }
      float inverse_scale;
      slm[kScaleOffset + thread] = mxfp4::native_scale(absmax, inverse_scale);
#pragma unroll
      for (int index = 0; index < 4; ++index) {
        slm[kOutputOffset + thread * 4 + index] =
            mxfp4::mxfp4_pack8<float>(values[index], inverse_scale);
      }
    }
    sycl::group_barrier(item.get_group());

    // Each block supplies 8B of every original 16B BDPAS chunk.
    using output_vec_t = vec_n_t<uint32_t, 2>;
    for (int chunk = thread; chunk < 256;
         chunk += static_cast<int>(item.get_local_range(0))) {
      const int q = chunk & 7;
      const int bb = (chunk >> 3) & 15;
      const int nbase =
          2 * ((q >> 2) & 1) + 16 * (q & 1) + 64 * ((q >> 1) & 1) +
          32 * (chunk >> 7) + 4 * (bb & 3);
      output_vec_t packed{};
#pragma unroll
      for (int byte = 0; byte < 8; ++byte) {
        const int k = 8 * (bb >> 2) + 2 * (byte & 3);
        const int n = nbase + ((byte >> 2) & 1);
        const uint32_t word = slm[kOutputOffset + n * 4 + k / 8];
        packed.val[byte / 4] |=
            ((word >> (4 * (k % 8))) & 255) << (8 * (byte % 4));
      }
      reinterpret_cast<output_vec_t*>(v_quant)[
          (head * tiles + tile) * 512 + chunk * 2 + block] = packed;
    }
    if (thread < kWorkGroupSize) {
      v_scales[((head * tiles + tile) * 2 + block) * kHeadDim + thread] =
          slm[kScaleOffset + thread];
    }
    if (block == 0) {
      sycl::group_barrier(item.get_group());
    }
  }
}

template <int Heads, int kWorkGroupSize, bool BF16Scores = false>
void launch_wan_norm_rope_quant_mxfp4(
    sycl::queue& queue,
    const bf16_t* qkv,
    const bf16_t* q_weight,
    const bf16_t* k_weight,
    const float* cos_sin,
    const int64_t* positions,
    uint8_t* q_quant,
    uint8_t* k_quant,
    uint8_t* v_quant,
    uint8_t* q_scales,
    uint8_t* k_scales,
    uint8_t* v_scales,
    int64_t tokens,
    int64_t heads,
    int64_t scale_width,
    float epsilon) {
  constexpr int kQuantGroupSize = 32;
  constexpr int kSubGroupSize = 32;
  constexpr int kSubGroupsPerWorkGroup = kWorkGroupSize / kSubGroupSize;
  constexpr int kValuesPerQuantLane = mx::kVec;
  constexpr int kLanesPerQuantGroup =
      kQuantGroupSize / kValuesPerQuantLane;
  constexpr int kQuantGroupsPerSubGroup =
      kSubGroupSize / kLanesPerQuantGroup;
  constexpr int kQuantGroupsPerWorkGroupIteration =
      kSubGroupsPerWorkGroup * kQuantGroupsPerSubGroup;
  constexpr int kTensorKinds = 3;
  const int64_t head_count = Heads == 0 ? heads : Heads;
  const int64_t width = head_count * kHeadDim;
  const int capacity_width = Heads == 0 ? width : Heads * kHeadDim;
  const int kMaxQuantGroups = capacity_width / kQuantGroupSize;
  constexpr int kInputWordsPerLoad = 4;
  const int kScaleSlmOffset = capacity_width / 2;
    const int kRopeSlmOffset =
      kScaleSlmOffset + kMaxQuantGroups;
  const int kSlmWords = sycl::max(kRopeSlmOffset + kHeadDim, kVMxfp4SlmWords);
  static_assert(kWorkGroupSize >= kHeadDim);
  static_assert(kWorkGroupSize % kSubGroupSize == 0);
  // mxfp4_pack8 / mxfp8_pack8 consume exactly 8 values per lane.
  static_assert(kValuesPerQuantLane == 8);
  static_assert(kHeadDim % kQuantGroupSize == 0);
  static_assert(kHeadDim % kSubGroupSize == 0);
  static_assert(kQuantGroupSize % kValuesPerQuantLane == 0);
  static_assert(kSubGroupSize % kLanesPerQuantGroup == 0);
  static_assert(kHeadDim % (2 * kInputWordsPerLoad) == 0);

  const int64_t quant_groups_per_row = width / kQuantGroupSize;
  TORCH_CHECK(
      width % kQuantGroupSize == 0 &&
          scale_width == quant_groups_per_row,
      "scale_width ", scale_width,
      " does not match quant group size ", kQuantGroupSize);
  if constexpr (Heads == 0) {
    TORCH_CHECK(kSlmWords * sizeof(uint32_t) <= queue.get_device().get_info<
                    sycl::info::device::local_mem_size>(),
                "head count exceeds device local-memory capacity");
  }
  const int64_t padded_tokens = ((tokens + 63) / 64) * 64;
  const int64_t qk_groups = 2 * padded_tokens;
  const int64_t v_groups = head_count * (padded_tokens / kVTileRows);
  if (tokens == 0) {
    return;
  }

  struct Kernel {
    const bf16_t *qkv, *q_weight, *k_weight;
    const float* cos_sin;
    const int64_t* positions;
    uint8_t *q_quant, *k_quant, *v_quant, *q_scales, *k_scales, *v_scales;
    int64_t tokens, heads;
    int kSlmWords;
    float epsilon;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return grf128_properties<kSubGroupSize>(kSlmWords * sizeof(uint32_t));
    }
    void operator()(sycl::nd_item<1> item) const {
          uint32_t* input_slm = deepklox::scratch_ptr<uint32_t>();
          const int64_t head_count = Heads == 0 ? heads : Heads;
          const int64_t width = head_count * kHeadDim;
          const int capacity_width = Heads == 0 ? width : Heads * kHeadDim;
          const int kMaxQuantGroups = capacity_width / kQuantGroupSize;
          const int kMaxQuantGroupIterations =
              (kMaxQuantGroups + kQuantGroupsPerWorkGroupIteration - 1) / kQuantGroupsPerWorkGroupIteration;
          const int kInputLoadsPerThread =
              (capacity_width / (2 * kInputWordsPerLoad) + kWorkGroupSize - 1) / kWorkGroupSize;
          const int kScaleSlmOffset = capacity_width / 2;
          const int kRopeSlmOffset = kScaleSlmOffset + kMaxQuantGroups;
          const int64_t quant_groups_per_row = width / kQuantGroupSize;
          const int64_t padded_tokens = ((tokens + 63) / 64) * 64;
          // Interleave 64-token Q/K batches with their V tile WGs.
          const int64_t batch = item.get_group(0) / (2 * kVTileRows + head_count);
          const int64_t slot = item.get_group(0) % (2 * kVTileRows + head_count);
          if (slot >= 2 * kVTileRows) {
            wan_v_quant_mxfp4<BF16Scores>(
                item, input_slm,
                slot - 2 * kVTileRows,
                batch,
                qkv, v_quant, v_scales, tokens,
                head_count);
            return;
          }
          const int64_t token = batch * kVTileRows + slot / 2;
          const int tensor_kind = slot % 2;
          if (token >= tokens) {
            uint8_t* output = tensor_kind == 0 ? q_quant : k_quant;
            uint8_t* scales = tensor_kind == 0 ? q_scales : k_scales;
            for (int64_t word = item.get_local_id(0); word < width / 8;
                 word += kWorkGroupSize) {
              const int64_t head = word / (kHeadDim / 8);
              reinterpret_cast<uint32_t*>(output)[
                  (head * padded_tokens + token) * (kHeadDim / 8) +
                  word % (kHeadDim / 8)] = 0;
            }
            for (int64_t group = item.get_local_id(0);
                 group < quant_groups_per_row; group += kWorkGroupSize) {
              scales[group * padded_tokens + token] = 127;
            }
            return;
          }
          const int thread = static_cast<int>(item.get_local_id(0));
          const auto sub_group = item.get_sub_group();
          const int sub_group_lane =
              static_cast<int>(sub_group.get_local_linear_id());
          const int quant_group_slot =
              sub_group_lane / kLanesPerQuantGroup;
          const int lane_in_quant_group =
              sub_group_lane % kLanesPerQuantGroup;
          const int sub_group_index = thread / kSubGroupSize;
          const int64_t row_offset = token * kTensorKinds * width;
          using input_vec_t = vec_n_t<uint32_t, kInputWordsPerLoad>;
          const input_vec_t* input =
              reinterpret_cast<const input_vec_t*>(qkv) +
              tensor_kind * width / (2 * kInputWordsPerLoad);
          const volatile uint16_t* weight = reinterpret_cast<
              const volatile uint16_t*>(
                  tensor_kind == 0 ? q_weight : k_weight);

          int64_t rope_token = token;
          if (positions != nullptr) {
            rope_token =
                reinterpret_cast<const volatile int64_t*>(positions)[token];
          }
          if (thread < kHeadDim) {
            input_slm[kRopeSlmOffset + thread] = sycl::bit_cast<uint32_t>(
                cos_sin[rope_token * kHeadDim + thread]);
          }
          float sum_squares_0 = 0.0f;
          float sum_squares_1 = 0.0f;
          float sum_squares_2 = 0.0f;
          float sum_squares_3 = 0.0f;

#pragma unroll
          for (int load_slot = 0; load_slot < kInputLoadsPerThread;
               ++load_slot) {
            const int64_t column = load_slot * kWorkGroupSize + thread;
            if (column < width / (2 * kInputWordsPerLoad)) {
              const input_vec_t packed =
                  input[row_offset / (2 * kInputWordsPerLoad) + column];
              const int64_t logical_word = column * kInputWordsPerLoad;
#pragma unroll
              for (int pair = 0; pair < kInputWordsPerLoad / 2; ++pair) {
                const int word = pair * 2;
                input_slm[logical_word + word] =
                    packed.val[word];
                input_slm[logical_word + word + 1] =
                    packed.val[word + 1];
              }

#pragma unroll
                for (int pair = 0; pair < kInputWordsPerLoad / 2; ++pair) {
                  const int word = pair * 2;
                  const uint32_t packed_lo = packed.val[word];
                  const uint32_t packed_hi = packed.val[word + 1];
                  const float value_0 = sycl::bit_cast<float>(packed_lo << 16);
                  const float value_1 = sycl::bit_cast<float>(
                      packed_lo & 0xffff0000u);
                  const float value_2 = sycl::bit_cast<float>(packed_hi << 16);
                  const float value_3 = sycl::bit_cast<float>(
                      packed_hi & 0xffff0000u);
                  sum_squares_0 = sycl::fma(value_0, value_0, sum_squares_0);
                  sum_squares_1 = sycl::fma(value_1, value_1, sum_squares_1);
                  sum_squares_2 = sycl::fma(value_2, value_2, sum_squares_2);
                  sum_squares_3 = sycl::fma(value_3, value_3, sum_squares_3);
                }
              }
            }

          float sum_squares =
              (sum_squares_0 + sum_squares_1) +
              (sum_squares_2 + sum_squares_3);

          sum_squares = sycl::reduce_over_group(
                item.get_group(), sum_squares, sycl::plus<float>());
          const float inverse_rms = sycl::rsqrt(
                sum_squares / static_cast<float>(width) + epsilon);
          sycl::group_barrier(item.get_group());

          uint8_t* quant_output = tensor_kind == 0 ? q_quant : k_quant;
#pragma unroll
          for (int quant_group_iteration = 0;
               quant_group_iteration < kMaxQuantGroupIterations;
               ++quant_group_iteration) {
              const int64_t quant_group_index =
                  quant_group_iteration *
                      kQuantGroupsPerWorkGroupIteration +
                  sub_group_index * kQuantGroupsPerSubGroup +
                  quant_group_slot;
              const bool valid_quant_group =
                  quant_group_index < quant_groups_per_row;
              float values[kValuesPerQuantLane] = {};
              if (valid_quant_group) {
                const int64_t column =
                    quant_group_index * kQuantGroupSize +
                    lane_in_quant_group * kValuesPerQuantLane;
#pragma unroll
                for (int pair = 0; pair < kValuesPerQuantLane / 2; ++pair) {
                  const uint32_t packed =
                    input_slm[column / 2 + pair];
                  values[pair * 2] =
                    sycl::bit_cast<float>(packed << 16);
                  values[pair * 2 + 1] =
                    sycl::bit_cast<float>(packed & 0xffff0000u);
                }

#pragma unroll
                  for (int index = 0; index < kValuesPerQuantLane; ++index) {
                    const float weighted = round_to_bf16(
                        round_to_bf16(values[index] * inverse_rms) *
                        static_cast<float>(sycl::bit_cast<bf16_t>(
                            weight[column + index])));
                    values[index] = weighted;
                  }
#pragma unroll
                  for (int pair = 0; pair < kValuesPerQuantLane; pair += 2) {
                    const int64_t first = column + pair;
                    const int64_t rope_offset =
                        first % kHeadDim / 2;
                    const float cosine = sycl::bit_cast<float>(
                        input_slm[kRopeSlmOffset + rope_offset]);
                    const float sine = sycl::bit_cast<float>(
                        input_slm[
                            kRopeSlmOffset + kPairsPerHead + rope_offset]);
                    const float first_value = values[pair];
                    const float second_value = values[pair + 1];
                    values[pair] = round_to_bf16(
                        first_value * cosine - second_value * sine);
                    values[pair + 1] = round_to_bf16(
                        first_value * sine + second_value * cosine);
                  }
                }

              float local_absmax = 0.0f;
#pragma unroll
              for (int index = 0; index < kValuesPerQuantLane; ++index) {
                local_absmax = sycl::fmax(local_absmax, sycl::fabs(values[index]));
              }
              const float absmax = mx::quant_group_absmax(
                  sub_group, local_absmax, kLanesPerQuantGroup);
              float inverse_scale;
            const uint8_t scale =
                  mxfp4::native_scale(absmax, inverse_scale);
              const uint32_t packed = mxfp4::mxfp4_pack8<float>(
                  values, inverse_scale);
              if (valid_quant_group) {
                const int64_t head = quant_group_index / 4;
                auto* destination = reinterpret_cast<uint32_t*>(
                    quant_output + (head * padded_tokens + token) *
                        (kHeadDim / 2) +
                    (quant_group_index % 4) * (kQuantGroupSize / 2));
                destination[lane_in_quant_group] = packed;
              }
              if (valid_quant_group && lane_in_quant_group == 0) {
                input_slm[kScaleSlmOffset + quant_group_index] = scale;
            }
          }

          sycl::group_barrier(item.get_group());
          uint8_t* scale_output = tensor_kind == 0 ? q_scales : k_scales;
          for (int group = thread; group < quant_groups_per_row;
               group += kWorkGroupSize) {
            scale_output[group * padded_tokens + token] =
                input_slm[kScaleSlmOffset + group];
          }
    }
  };
  deepklox::nd_launch<WanNormRopeQuantMxfp4WidthKernel<Heads, kWorkGroupSize, BF16Scores>>(
      queue,
      sycl::nd_range<1>(sycl::range<1>((qk_groups + v_groups) * kWorkGroupSize),
                        sycl::range<1>(kWorkGroupSize)),
      Kernel{qkv, q_weight, k_weight, cos_sin, positions, q_quant, k_quant, v_quant,
             q_scales, k_scales, v_scales, tokens, heads, kSlmWords, epsilon});
}


// DeepSymm hybrid V: [H, padded_S, D], scales [H, padded_S/32, D].
// Unlike the pure-MXFP4 V path, the native mixed quantizer writes this grid
// directly; no FP4 BDPAS nibble permutation applies to FP8 bytes.
inline uint8_t wan_mxfp8_bf16_scale(float amax, float& inverse) {
  const float scale = mxfp4::pow2_ceil_scale(
      sycl::fmax(amax / 448.0f, 1e-30f), inverse);
  return encode_e8m0(scale);
}

template <typename value_t = float, bool NativeMxfp8 = false>
inline void wan_v_quant_mxfp8(
    sycl::nd_item<1> item, uint32_t* slm,
    int64_t group, const bf16_t* qkv,
    uint8_t* output, uint8_t* scales, int64_t tokens, int64_t heads,
    int64_t valid_tokens = -1) {
  const int thread = item.get_local_id(0);
  const int64_t tiles = (tokens + 63) / 64;
  const int64_t head = group / tiles;
  const int64_t tile = group % tiles;
  constexpr int stride = kPairsPerHead + 1;
  using input_vec = vec_n_t<uint32_t, 8>;
#pragma unroll
  for (int slot = 0; slot < kVTileRows / 16; ++slot) {
      if (thread < kHeadDim) {
        const int word = (slot * 128 + thread) * 8;
        const int row = word / kPairsPerHead;
        const int column = word % kPairsPerHead;
        const int64_t token = tile * kVTileRows + row;
        input_vec packed{};
        if (token < (NativeMxfp8 ? valid_tokens : tokens)) {
          packed = *reinterpret_cast<const input_vec*>(
              qkv + ((token * 3 + 2) * heads + head) * kHeadDim + column * 2);
        }
#pragma unroll
      for (int index = 0; index < 8; ++index) {
          slm[row * stride + column + index] = packed.val[index];
        }
      }
    }
    sycl::group_barrier(item.get_group());
#pragma unroll
  for (int block = 0; block < 2; ++block) {
    if (thread < kHeadDim) {
      value_t values[4][8];
      float amax = 0.0f;
#pragma unroll
      for (int row = 0; row < 32; ++row) {
        const uint32_t word = slm[(block * kVBlockRows + row) * stride + thread / 2];
        const float value = float(sycl::bit_cast<bf16_t>(
            static_cast<uint16_t>(word >> (16 * (thread & 1)))));
        values[row / 8][row % 8] = value_t(value);
        amax = sycl::fmax(amax, sycl::fabs(value));
      }
      const float value = amax > 0.0f ? amax / 448.0f : 1.0f;
      const uint32_t bits = sycl::bit_cast<uint32_t>(value);
      uint32_t exponent = (bits >> 23) & 255;
      const uint32_t mantissa = bits & 0x7fffff;
      if (mantissa && exponent != 254 &&
          !(exponent == 0 && mantissa <= 0x400000)) {
        ++exponent;
      }
      float inverse;
      if constexpr (NativeMxfp8) {
        exponent = wan_mxfp8_bf16_scale(amax, inverse);
        if (tile * 64 + block * 32 >= valid_tokens) {
          exponent = 127;
          inverse = 1.0f;
        }
      } else {
        inverse = sycl::ldexp(1.0f, 127 - int(exponent));
      }
      scales[((head * tiles + tile) * 2 + block) * kHeadDim + thread] = exponent;
#pragma unroll
      for (int index = 0; index < 4; ++index) {
#pragma unroll
        for (int row = 0; row < 8; ++row) {
          output[((head * tiles + tile) * 64 + block * 32 + index * 8 + row) *
                 kHeadDim + thread] =
              NativeMxfp8
                  ? mx::fcvt_half_e4m3(static_cast<sycl::half>(
                    float(values[index][row]) * inverse))
                : mx::fcvt_half_e4m3(static_cast<sycl::half>(
                  bf16_t(float(values[index][row]) * inverse)));
        }
      }
    }
  }
}

template <int Heads, int kWorkGroupSize>
void launch_wan_norm_rope_quant_mxfp8(
    sycl::queue& queue,
    const bf16_t* qkv,
    const bf16_t* q_weight,
    const bf16_t* k_weight,
    const float* cos_sin,
    const int64_t* positions,
    uint8_t* q_quant,
    uint8_t* k_quant,
    uint8_t* v_quant,
    uint8_t* q_scales,
    uint8_t* k_scales,
    uint8_t* v_scales,
    int64_t tokens,
    int64_t heads,
    int64_t scale_width,
    float epsilon) {
  constexpr int kQuantGroupSize = 32;
  constexpr int kSubGroupSize = 32;
  constexpr int kSubGroupsPerWorkGroup = kWorkGroupSize / kSubGroupSize;
  constexpr int kValuesPerQuantLane = mx::kVec;
  constexpr int kLanesPerQuantGroup =
      kQuantGroupSize / kValuesPerQuantLane;
  constexpr int kQuantGroupsPerSubGroup =
      kSubGroupSize / kLanesPerQuantGroup;
  constexpr int kQuantGroupsPerWorkGroupIteration =
      kSubGroupsPerWorkGroup * kQuantGroupsPerSubGroup;
  constexpr int kTensorKinds = 3;
  const int64_t head_count = Heads == 0 ? heads : Heads;
  const int64_t width = head_count * kHeadDim;
  const int capacity_width = Heads == 0 ? width : Heads * kHeadDim;
  const int kMaxQuantGroups = capacity_width / kQuantGroupSize;
  constexpr int kInputWordsPerLoad = 4;
    const int kScaleSlmOffset = capacity_width / 2;
    const int kRopeSlmOffset =
      kScaleSlmOffset + kMaxQuantGroups;
  const int kSlmWords = sycl::max(kRopeSlmOffset + kHeadDim, kVMxfp8SlmWords);
  static_assert(kWorkGroupSize >= kHeadDim);
  static_assert(kWorkGroupSize % kSubGroupSize == 0);
  // mxfp4_pack8 / mxfp8_pack8 consume exactly 8 values per lane.
  static_assert(kValuesPerQuantLane == 8);
  static_assert(kHeadDim % kQuantGroupSize == 0);
  static_assert(kHeadDim % kSubGroupSize == 0);
  static_assert(kQuantGroupSize % kValuesPerQuantLane == 0);
  static_assert(kSubGroupSize % kLanesPerQuantGroup == 0);
  static_assert(kHeadDim % (2 * kInputWordsPerLoad) == 0);

  const int64_t quant_groups_per_row = width / kQuantGroupSize;
  TORCH_CHECK(
      width % kQuantGroupSize == 0 &&
          scale_width == quant_groups_per_row,
      "scale_width ", scale_width,
      " does not match quant group size ", kQuantGroupSize);
  if constexpr (Heads == 0) {
    TORCH_CHECK(kSlmWords * sizeof(uint32_t) <= queue.get_device().get_info<
                    sycl::info::device::local_mem_size>(),
                "head count exceeds device local-memory capacity");
  }
  const int64_t padded_tokens = (tokens + 63) / 64 * 64;
  const int64_t token_tiles = padded_tokens / 64;
  const int64_t groups_per_tile = 128 + head_count;
  if (tokens == 0) return;

  struct Kernel {
    const bf16_t *qkv, *q_weight, *k_weight;
    const float* cos_sin;
    const int64_t* positions;
    uint8_t *q_quant, *k_quant, *v_quant, *q_scales, *k_scales, *v_scales;
    int64_t tokens, heads;
    int kSlmWords;
    float epsilon;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return grf128_properties<kSubGroupSize>(kSlmWords * sizeof(uint32_t));
    }
    void operator()(sycl::nd_item<1> item) const {
          uint32_t* input_slm = deepklox::scratch_ptr<uint32_t>();
          const int64_t head_count = Heads == 0 ? heads : Heads;
          const int64_t width = head_count * kHeadDim;
          const int capacity_width = Heads == 0 ? width : Heads * kHeadDim;
          const int kMaxQuantGroups = capacity_width / kQuantGroupSize;
          const int kMaxQuantGroupIterations =
              (kMaxQuantGroups + kQuantGroupsPerWorkGroupIteration - 1) / kQuantGroupsPerWorkGroupIteration;
          const int kInputLoadsPerThread =
              (capacity_width / (2 * kInputWordsPerLoad) + kWorkGroupSize - 1) / kWorkGroupSize;
          const int kScaleSlmOffset = capacity_width / 2;
          const int kRopeSlmOffset = kScaleSlmOffset + kMaxQuantGroups;
          const int64_t quant_groups_per_row = width / kQuantGroupSize;
          const int64_t padded_tokens = (tokens + 63) / 64 * 64;
          const int64_t token_tiles = padded_tokens / 64;
          const int64_t groups_per_tile = 128 + head_count;
          const int64_t tile = item.get_group(0) / groups_per_tile;
          const int64_t slot = item.get_group(0) % groups_per_tile;
          if (slot >= 128) {
            wan_v_quant_mxfp8(item, input_slm,
                             (slot - 128) * token_tiles + tile, qkv,
                             v_quant, v_scales, tokens, head_count);
            return;
          }
          const int tensor_kind = slot % 2;
          const int64_t token = tile * 64 + slot / 2;
          if (token >= tokens) {
            uint8_t* output = tensor_kind == 0 ? q_quant : k_quant;
            uint8_t* scales = tensor_kind == 0 ? q_scales : k_scales;
            for (int64_t word = item.get_local_id(0); word < width / 8;
                 word += kWorkGroupSize) {
              const int64_t head = word / (kHeadDim / 8);
              reinterpret_cast<uint32_t*>(output)[
                  (head * padded_tokens + token) * (kHeadDim / 8) +
                  word % (kHeadDim / 8)] = 0;
            }
            for (int64_t group = item.get_local_id(0);
                 group < quant_groups_per_row; group += kWorkGroupSize) {
              scales[group * padded_tokens + token] = 127;
            }
            return;
          }
          const int thread = static_cast<int>(item.get_local_id(0));
          const auto sub_group = item.get_sub_group();
          const int sub_group_lane =
              static_cast<int>(sub_group.get_local_linear_id());
          const int quant_group_slot =
              sub_group_lane / kLanesPerQuantGroup;
          const int lane_in_quant_group =
              sub_group_lane % kLanesPerQuantGroup;
          const int sub_group_index = thread / kSubGroupSize;
          const int64_t row_offset = token * kTensorKinds * width;
          using input_vec_t = vec_n_t<uint32_t, kInputWordsPerLoad>;
          const input_vec_t* input =
              reinterpret_cast<const input_vec_t*>(qkv) +
              tensor_kind * width / (2 * kInputWordsPerLoad);
          const volatile uint16_t* weight = reinterpret_cast<
              const volatile uint16_t*>(
                  tensor_kind == 0 ? q_weight : k_weight);

          int64_t rope_token = token;
          if (positions != nullptr) {
            rope_token =
                reinterpret_cast<const volatile int64_t*>(positions)[token];
          }
          if (thread < kHeadDim) {
            input_slm[kRopeSlmOffset + thread] = sycl::bit_cast<uint32_t>(
                cos_sin[rope_token * kHeadDim + thread]);
          }
          float sum_squares_0 = 0.0f;
          float sum_squares_1 = 0.0f;
          float sum_squares_2 = 0.0f;
          float sum_squares_3 = 0.0f;

#pragma unroll
          for (int load_slot = 0; load_slot < kInputLoadsPerThread;
               ++load_slot) {
            const int64_t column = load_slot * kWorkGroupSize + thread;
            if (column < width / (2 * kInputWordsPerLoad)) {
              const input_vec_t packed =
                  input[row_offset / (2 * kInputWordsPerLoad) + column];
              const int64_t logical_word = column * kInputWordsPerLoad;
#pragma unroll
              for (int pair = 0; pair < kInputWordsPerLoad / 2; ++pair) {
                const int word = pair * 2;
                input_slm[logical_word + word] =
                    packed.val[word];
                input_slm[logical_word + word + 1] =
                    packed.val[word + 1];
              }

#pragma unroll
                for (int pair = 0; pair < kInputWordsPerLoad / 2; ++pair) {
                  const int word = pair * 2;
                  const uint32_t packed_lo = packed.val[word];
                  const uint32_t packed_hi = packed.val[word + 1];
                  const float value_0 = sycl::bit_cast<float>(packed_lo << 16);
                  const float value_1 = sycl::bit_cast<float>(
                      packed_lo & 0xffff0000u);
                  const float value_2 = sycl::bit_cast<float>(packed_hi << 16);
                  const float value_3 = sycl::bit_cast<float>(
                      packed_hi & 0xffff0000u);
                  sum_squares_0 = sycl::fma(value_0, value_0, sum_squares_0);
                  sum_squares_1 = sycl::fma(value_1, value_1, sum_squares_1);
                  sum_squares_2 = sycl::fma(value_2, value_2, sum_squares_2);
                  sum_squares_3 = sycl::fma(value_3, value_3, sum_squares_3);
                }
              }
            }

          float sum_squares =
              (sum_squares_0 + sum_squares_1) +
              (sum_squares_2 + sum_squares_3);

          sum_squares = sycl::reduce_over_group(
                item.get_group(), sum_squares, sycl::plus<float>());
          const float inverse_rms = sycl::rsqrt(
                sum_squares / static_cast<float>(width) + epsilon);
          sycl::group_barrier(item.get_group());

          uint8_t* quant_output = tensor_kind == 0 ? q_quant : k_quant;
#pragma unroll
          for (int quant_group_iteration = 0;
               quant_group_iteration < kMaxQuantGroupIterations;
               ++quant_group_iteration) {
              const int64_t quant_group_index =
                  quant_group_iteration *
                      kQuantGroupsPerWorkGroupIteration +
                  sub_group_index * kQuantGroupsPerSubGroup +
                  quant_group_slot;
              const bool valid_quant_group =
                  quant_group_index < quant_groups_per_row;
              float values[kValuesPerQuantLane] = {};
              if (valid_quant_group) {
                const int64_t column =
                    quant_group_index * kQuantGroupSize +
                    lane_in_quant_group * kValuesPerQuantLane;
#pragma unroll
                for (int pair = 0; pair < kValuesPerQuantLane / 2; ++pair) {
                  const uint32_t packed =
                    input_slm[column / 2 + pair];
                  values[pair * 2] =
                    sycl::bit_cast<float>(packed << 16);
                  values[pair * 2 + 1] =
                    sycl::bit_cast<float>(packed & 0xffff0000u);
                }

#pragma unroll
                  for (int index = 0; index < kValuesPerQuantLane; ++index) {
                    const float weighted = round_to_bf16(
                        round_to_bf16(values[index] * inverse_rms) *
                        static_cast<float>(sycl::bit_cast<bf16_t>(
                            weight[column + index])));
                    values[index] = weighted;
                  }
#pragma unroll
                  for (int pair = 0; pair < kValuesPerQuantLane; pair += 2) {
                    const int64_t first = column + pair;
                    const int64_t rope_offset =
                        first % kHeadDim / 2;
                    const float cosine = sycl::bit_cast<float>(
                        input_slm[kRopeSlmOffset + rope_offset]);
                    const float sine = sycl::bit_cast<float>(
                        input_slm[
                            kRopeSlmOffset + kPairsPerHead + rope_offset]);
                    const float first_value = values[pair];
                    const float second_value = values[pair + 1];
                    values[pair] = round_to_bf16(
                        first_value * cosine - second_value * sine);
                    values[pair + 1] = round_to_bf16(
                        first_value * sine + second_value * cosine);
                  }
              }

              float local_absmax = 0.0f;
#pragma unroll
              for (int index = 0; index < kValuesPerQuantLane; ++index) {
                local_absmax = sycl::fmax(local_absmax, sycl::fabs(values[index]));
              }
              const float absmax = mx::quant_group_absmax(
                  sub_group, local_absmax, kLanesPerQuantGroup);
              float inverse_scale;
              float scale;
              {
                // DeepSymm E2M1 scale has no epsilon floor; zero groups use 127.
                const uint32_t bits = sycl::bit_cast<uint16_t>(bf16_t(absmax));
                int exponent = 0;
                if (bits != 0) {
                  int e = int(bits >> 7);
                  int mantissa = int(bits & 127);
                  if (e == 0) {
                    const int leading = 31 - sycl::clz(uint32_t(mantissa));
                    e = leading - 133;
                    mantissa = (mantissa << (7 - leading)) & 127;
                  } else {
                    e -= 127;
                  }
                  exponent = sycl::clamp(e - 2 + int(mantissa > 64), -127, 127);
                }
                scale = sycl::bit_cast<float>(
                    exponent == -127 ? 0x00400000u
                                     : uint32_t(exponent + 127) << 23);
                inverse_scale = sycl::bit_cast<float>(
                    exponent == 127 ? 0x00400000u
                                    : uint32_t(127 - exponent) << 23);
                const uint32_t packed = mxfp4::mxfp4_pack8<float>(
                    values, inverse_scale);
                if (valid_quant_group) {
                  const int64_t head = quant_group_index / 4;
                  auto* destination = reinterpret_cast<uint32_t*>(
                      quant_output + (head * padded_tokens + token) *
                          (kHeadDim / 2) +
                      (quant_group_index % 4) * (kQuantGroupSize / 2));
                  destination[lane_in_quant_group] = packed;
                }
              }
              if (valid_quant_group && lane_in_quant_group == 0) {
                input_slm[kScaleSlmOffset + quant_group_index] =
                    encode_e8m0(scale);
              }
            }
          sycl::group_barrier(item.get_group());
          uint8_t* scale_output = tensor_kind == 0 ? q_scales : k_scales;
          for (int group = thread; group < quant_groups_per_row;
               group += kWorkGroupSize) {
            scale_output[group * padded_tokens + token] =
                input_slm[kScaleSlmOffset + group];
          }
    }
  };
  using KernelName = std::conditional_t<Heads == 40, WanNormRopeQuantMxfp8Kernel,
      WanNormRopeQuantMxfp8WidthKernel<Heads, kWorkGroupSize>>;
  deepklox::nd_launch<KernelName>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(token_tiles * groups_per_tile * kWorkGroupSize),
                        sycl::range<1>(kWorkGroupSize)),
      Kernel{qkv, q_weight, k_weight, cos_sin, positions, q_quant, k_quant, v_quant,
             q_scales, k_scales, v_scales, tokens, heads, kSlmWords, epsilon});
}
inline std::array<uint32_t, 4> wan_rotation_mask(int64_t seed) {
  static std::mutex mutex;
  static std::map<int64_t, std::array<uint32_t, 4>> masks;
  std::lock_guard<std::mutex> guard(mutex);
  auto found = masks.find(seed);
  if (found != masks.end()) return found->second;
  const auto signs = at::randint(
      0, 2, {128}, at::detail::createCPUGenerator(uint64_t(seed)),
      at::TensorOptions().dtype(at::kLong).device(at::kCPU));
  std::array<uint32_t, 4> mask{};
  for (int index = 0; index < 128; ++index) {
    if (signs.data_ptr<int64_t>()[index] == 0) {
      mask[index / 32] |= uint32_t(1) << (index % 32);
    }
  }
  masks.emplace(seed, mask);
  return mask;
}

inline void wan_v_smooth_mxfp8(
    sycl::nd_item<1> item, const bf16_t* qkv,
    uint8_t* output, uint8_t* scales, const float* value_mean,
    int64_t tokens, int64_t heads, int64_t valid_tokens) {
  auto* local = deepklox::scratch_ptr<uint32_t>();
  const int thread = item.get_local_id(0);
  const int64_t head = item.get_group(0) % heads;
  const int64_t tile = item.get_group(0) / heads;
  const int64_t padded = (tokens + 63) / 64 * 64;
#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const int row = step * 16 + thread / 8;
    const int column = thread % 8 * 8;
    const int64_t token = tile * 32 + row;
    vec_n_t<uint32_t, 8> packed{};
    if (token < valid_tokens) {
      packed = *reinterpret_cast<const vec_n_t<uint32_t, 8>*>(
          qkv + ((token * 3 + 2) * heads + head) * 128 + column * 2);
    }
#pragma unroll
    for (int index = 0; index < 8; ++index) {
      local[row * 65 + column + index] = packed.val[index];
    }
  }
  sycl::group_barrier(item.get_group());
  const float center = value_mean[head * 128 + thread];
  float values[32];
  float maximum = 0.0f;
#pragma unroll
  for (int row = 0; row < 32; ++row) {
    const int64_t token = tile * 32 + row;
    const uint16_t bits =
        local[row * 65 + thread / 2] >> (16 * (thread % 2));
    values[row] = token < valid_tokens
        ? float(sycl::bit_cast<bf16_t>(bits)) - center : 0.0f;
    maximum = sycl::fmax(maximum, sycl::fabs(values[row]));
  }
  float inverse;
  uint8_t scale = wan_mxfp8_bf16_scale(maximum, inverse);
  if (tile * 32 >= valid_tokens) {
    scale = 127;
    inverse = 1.0f;
  }
  scales[(head * (padded / 32) + tile) * 128 + thread] = scale;
#pragma unroll
  for (int row = 0; row < 32; ++row) {
    output[(head * padded + tile * 32 + row) * 128 + thread] =
        mx::fcvt_half_e4m3(
            mx::fp32_to_fp16_round_to_odd(values[row] * inverse));
  }
}

template <int Heads, int Threads, bool SmoothV, bool RotateQk, int MeanChunk>
class WanNormRopeQuantAllMxfp8Kernel;

template <int Heads, int Threads, bool SmoothV, bool RotateQk, int MeanChunk>
void launch_wan_norm_rope_quant_all_mxfp8(
    sycl::queue& queue, const bf16_t* qkv,
    const bf16_t* q_weight, const bf16_t* k_weight,
    const float* cos_sin, const int64_t* positions,
    uint8_t* q_quant, uint8_t* k_quant, uint8_t* v_quant,
    uint8_t* q_scales, uint8_t* k_scales, uint8_t* v_scales,
    int64_t tokens, int64_t heads, int64_t scale_width, float epsilon,
    std::array<uint32_t, 4> rotation_mask,
    int64_t valid_kv_len, float* value_mean,
    const torch::TensorOptions& mean_options) {
  constexpr int kQkSlotsPerTile = 2 * kVTileRows;
  constexpr int kSubGroupSize = 32;
  constexpr int kVec = 16;
  constexpr int kLoadWords = 8;
  constexpr int kValuesPerSubGroup = kSubGroupSize * kVec;
  if (tokens == 0) return;
  const int64_t width = heads * kHeadDim;
  constexpr int mean_chunk = MeanChunk;
  const int64_t mean_splits_wide = SmoothV
      ? sycl::max<int64_t>(
            valid_kv_len / mean_chunk + (valid_kv_len % mean_chunk != 0),
            int64_t(1))
      : 1;
  if constexpr (SmoothV) {
    TORCH_CHECK(
        mean_splits_wide <= int64_t(std::numeric_limits<int>::max()) - 7,
        "fused_norm_rope_quant: valid_kv_len exceeds the supported split count");
  }
  const int mean_splits = static_cast<int>(mean_splits_wide);
  constexpr int slm_words = SmoothV ? 1024 : kVMxfp8SlmWords;
  TORCH_CHECK(
      scale_width == width / 32,
      "invalid scale_width: got ", scale_width,
      ", expected ", (width / 32),
      " (width=", width, ", heads=", heads, ")");
  TORCH_CHECK(slm_words * sizeof(uint32_t) <= queue.get_device().get_info<
                  sycl::info::device::local_mem_size>(),
              "head count exceeds device local-memory capacity");
  auto mean_storage = SmoothV
      ? torch::empty({mean_splits, heads, kHeadDim}, mean_options)
      : torch::Tensor();
  float* mean_partials = SmoothV ? mean_storage.data_ptr<float>() : nullptr;

  struct Kernel {
    const bf16_t *qkv, *q_weight, *k_weight;
    const float* cos_sin;
    const int64_t* positions;
    uint8_t *q_quant, *k_quant, *v_quant, *q_scales, *k_scales, *v_scales;
    int64_t tokens, heads;
    int slm_words;
    float epsilon;
    std::array<uint32_t, 4> rotation_mask;
    int64_t valid_kv_len;
    int mean_splits;
    float* mean_partials;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
      return grf128_properties<kSubGroupSize>(slm_words * sizeof(uint32_t));
    }
    void operator()(sycl::nd_item<1> item) const {
      uint32_t* slm = deepklox::scratch_ptr<uint32_t>();
      const int64_t head_count = Heads == 0 ? heads : Heads;
      const int64_t width = head_count * kHeadDim;
      const int64_t padded = (tokens + kVTileRows - 1) / kVTileRows * kVTileRows;
      const int64_t tiles = padded / kVTileRows;
      const int64_t group = item.get_group(0);
      const int64_t head_groups = (head_count + 7) / 8;
      const int64_t qk_slots = SmoothV ? 2 * mean_chunk : kQkSlotsPerTile;
      const int64_t slots = SmoothV ? qk_slots + head_groups
                   : qk_slots + head_count;
      const int64_t tile = group / slots;
      int64_t slot = group % slots;
      if constexpr (SmoothV) {
        if (slot < head_groups) {
          if (tile >= mean_splits) return;
          const int thread = item.get_local_id(0);
          const int vector = thread % 8;
          const int token_lane = thread / 64;
          const int64_t head = slot * 8 + (thread % 64) / 8;
          const int64_t begin = tile * mean_chunk;
          const int64_t end = sycl::min(begin + mean_chunk, valid_kv_len);
          float values[16] = {};
          if (thread < 128 && head < head_count) {
            for (int64_t token = begin + token_lane; token < end; token += 2) {
              const auto packed = *reinterpret_cast<const vec_n_t<uint32_t, 8>*>(
                  qkv + ((token * 3 + 2) * heads + head) * 128 + vector * 16);
#pragma unroll
              for (int index = 0; index < 16; ++index) {
                const uint16_t bits = packed.val[index / 2] >> (16 * (index % 2));
                values[index] += float(sycl::bit_cast<bf16_t>(bits));
              }
            }
          }
          float* local = reinterpret_cast<float*>(slm);
          if (thread >= 64 && thread < 128) {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
              local[(thread % 64) * 16 + index] = values[index];
            }
          }
          sycl::group_barrier(item.get_group());
          if (thread < 64 && head < head_count) {
#pragma unroll
            for (int index = 0; index < 16; ++index) {
              mean_partials[(tile * heads + head) * 128 + vector * 16 + index] =
                  values[index] + local[thread * 16 + index];
            }
          }
          return;
        }
        slot -= head_groups;
      }
      if (slot >= qk_slots) {
        wan_v_quant_mxfp8<bf16_t, true>(
            item, slm, (slot - qk_slots) * tiles + tile,
            qkv, v_quant, v_scales, tokens, head_count, valid_kv_len);
        return;
      }
      const int thread = item.get_local_id(0);
      const int64_t token = tile * (SmoothV ? mean_chunk : kVTileRows) +
                slot / 2;
      if (token >= padded) return;
      const int qk = slot % 2;
      uint8_t* output = qk == 0 ? q_quant : k_quant;
      uint8_t* scales = qk == 0 ? q_scales : k_scales;
      if (token >= (qk == 0 ? tokens : valid_kv_len)) {
        for (int64_t column = thread; column < width / 4; column += Threads) {
          reinterpret_cast<uint32_t*>(output)[
              (column / 32 * padded + token) * 32 + column % 32] = 0;
        }
        for (int64_t group = thread; group < width / 32; group += Threads) {
          scales[group * padded + token] = 127;
        }
        return;
      }
      const bf16_t* weight = qk == 0 ? q_weight : k_weight;
      const bf16_t* input = qkv + (token * 3 + qk) * width;
      const int64_t position = positions == nullptr ? token : positions[token];
      if (thread < kHeadDim) {
        slm[thread] = sycl::bit_cast<uint32_t>(
            cos_sin[position * kHeadDim + thread]);
      }
      using input_vec_t = vec_n_t<uint32_t, kLoadWords>;
      float sum = 0.0f;
      for (int64_t column = thread; column < width / (2 * kLoadWords); column += Threads) {
        const auto packed = reinterpret_cast<const input_vec_t*>(input)[column];
#pragma unroll
        for (int word = 0; word < kLoadWords; ++word) {
          const float first = sycl::bit_cast<float>(packed.val[word] << 16);
          const float second = sycl::bit_cast<float>(packed.val[word] & 0xffff0000u);
          sum = sycl::fma(first, first, sum);
          sum = sycl::fma(second, second, sum);
        }
      }
      const auto sub_group = item.get_sub_group();
      for (int offset = 1; offset < kSubGroupSize; offset *= 2) {
        sum += sycl::permute_group_by_xor(sub_group, sum, offset);
      }
      if (thread % kSubGroupSize == 0) {
        slm[kHeadDim + thread / kSubGroupSize] = sycl::bit_cast<uint32_t>(sum);
      }
      sycl::group_barrier(item.get_group());
      sum = 0;
      for (int subgroup = 0; subgroup < Threads / kSubGroupSize; ++subgroup) {
        sum += sycl::bit_cast<float>(slm[kHeadDim + subgroup]);
      }
      const float inverse_rms = sycl::rsqrt(sum / float(width) + epsilon);
      sycl::group_barrier(item.get_group());
      const int64_t subgroup_width =
          (width + kValuesPerSubGroup - 1) / kValuesPerSubGroup * kValuesPerSubGroup;
      for (int64_t column = thread * kVec; column < subgroup_width; column += Threads * kVec) {
        float values[kVec] = {};
        if (column < width) {
          const auto weights =
              *reinterpret_cast<const vec_n_t<uint32_t, kVec / 2>*>(weight + column);
#pragma unroll
          for (int pair = 0; pair < kVec / 2; ++pair) {
            const uint32_t packed = reinterpret_cast<const uint32_t*>(input)[column / 2 + pair];
            const float first_weight = sycl::bit_cast<float>(weights.val[pair] << 16);
            const float second_weight = sycl::bit_cast<float>(weights.val[pair] & 0xffff0000u);
            const float first = round_to_bf16(round_to_bf16(
                sycl::bit_cast<float>(packed << 16) * inverse_rms) *
                first_weight);
            const float second = round_to_bf16(round_to_bf16(
                sycl::bit_cast<float>(packed & 0xffff0000u) * inverse_rms) *
                second_weight);
            const int rope = (column % kHeadDim) / 2 + pair;
            const float cosine = sycl::bit_cast<float>(slm[rope]);
            const float sine = sycl::bit_cast<float>(slm[kPairsPerHead + rope]);
            values[pair * 2] = round_to_bf16(first * cosine - second * sine);
            values[pair * 2 + 1] = round_to_bf16(first * sine + second * cosine);
          }
        }
        if constexpr (RotateQk) {
#pragma unroll
          for (int index = 0; index < kVec; ++index) {
            const int dim = (column + index) % kHeadDim;
            if ((rotation_mask[dim / 32] >> (dim % 32)) & 1u) {
              values[index] = -values[index];
            }
          }
#pragma unroll
          for (int stride = 1; stride < kVec; stride *= 2) {
#pragma unroll
            for (int base = 0; base < kVec; base += 2 * stride) {
#pragma unroll
              for (int offset = 0; offset < stride; ++offset) {
                const float lower = values[base + offset];
                const float upper = values[base + offset + stride];
                values[base + offset] = lower + upper;
                values[base + offset + stride] = lower - upper;
              }
            }
          }
#pragma unroll
          for (int mask = 1; mask < 128 / kVec; mask *= 2) {
#pragma unroll
            for (int index = 0; index < kVec; ++index) {
              const float other = sycl::permute_group_by_xor(
                  sub_group, values[index], uint32_t(mask));
              values[index] = (thread & mask) ? other - values[index]
                                             : values[index] + other;
            }
          }
#pragma unroll
          for (int index = 0; index < kVec; ++index) {
            values[index] = round_to_bf16(values[index] * 0.08838834764831845f);
          }
        }
        float absmax = 0.0f;
#pragma unroll
        for (int index = 0; index < kVec; ++index) {
          absmax = sycl::fmax(absmax, sycl::fabs(values[index]));
        }
        absmax = mx::quant_group_absmax(sub_group, absmax, 32 / kVec);
        if (column >= width) continue;
        float inverse_scale;
        const uint8_t scale = wan_mxfp8_bf16_scale(absmax, inverse_scale);
        vec_n_t<uint8_t, kVec> packed;
#pragma unroll
        for (int index = 0; index < kVec; ++index) {
          packed.val[index] = mx::fcvt_half_e4m3(
              static_cast<sycl::half>(values[index] * inverse_scale));
        }
        *reinterpret_cast<vec_n_t<uint8_t, kVec>*>(output +
            (column / kHeadDim * padded + token) * kHeadDim +
            column % kHeadDim) = packed;
        if (column % 32 == 0) {
          scales[column / 32 * padded + token] = scale;
        }
      }
    }
  };
  deepklox::nd_launch<WanNormRopeQuantAllMxfp8Kernel<Heads, Threads, SmoothV, RotateQk, MeanChunk>>(
      queue, sycl::nd_range<1>(
        sycl::range<1>((SmoothV
          ? (tokens + mean_chunk - 1) / mean_chunk *
                (2 * mean_chunk + (heads + 7) / 8)
              : (tokens + kVTileRows - 1) / kVTileRows * (kQkSlotsPerTile + heads)) * Threads),
          sycl::range<1>(Threads)),
      Kernel{qkv, q_weight, k_weight, cos_sin, positions,
             q_quant, k_quant, v_quant, q_scales, k_scales, v_scales,
             tokens, heads, slm_words, epsilon, rotation_mask,
             valid_kv_len, mean_splits, mean_partials});
  if constexpr (SmoothV) {
    struct MeanReduceKernel {
      const float* partials;
      float* value_mean;
      int64_t heads;
      int mean_splits;
      float inverse_mean_length;
      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return grf128_properties<32>(0);
      }
      void operator()(sycl::nd_item<1> item) const {
        const int64_t column = item.get_global_id(0);
        if (column >= heads * 128) return;
        float sums[8] = {};
        for (int slice = 0; slice < 8; ++slice) {
          for (int split = slice; split < mean_splits; split += 8) {
            sums[slice] += partials[split * heads * 128 + column];
          }
        }
        value_mean[column] = (((sums[0] + sums[1]) + (sums[2] + sums[3])) +
                             ((sums[4] + sums[5]) + (sums[6] + sums[7]))) * inverse_mean_length;
      }
    };
    deepklox::nd_launch(queue,
        sycl::nd_range<1>(sycl::range<1>((heads * 128 + 127) / 128 * 128),
                          sycl::range<1>(128)),
        MeanReduceKernel{mean_partials, value_mean, heads, mean_splits,
                         valid_kv_len > 0 ? 1.0f / float(valid_kv_len) : 0.0f});
    struct QuantKernel {
      const bf16_t* qkv;
      uint8_t *output, *scales;
      const float* value_mean;
      int64_t tokens, heads, valid_tokens;
      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<32>,
            DEEPKLOX_GRF_PROP(128),
            sycl::ext::oneapi::experimental::work_group_scratch_size(size_t(32 * 65 * 4))};
      }
      void operator()(sycl::nd_item<1> item) const {
        wan_v_smooth_mxfp8(item, qkv, output, scales, value_mean,
                           tokens, heads, valid_tokens);
      }
    };
    constexpr int kQuantWorkGroupSize = 128;
    deepklox::nd_launch(queue,
        sycl::nd_range<1>(sycl::range<1>(heads * ((tokens + 63) / 64) * 2 * 128),
                          sycl::range<1>(kQuantWorkGroupSize)),
        QuantKernel{qkv, v_quant, v_scales, value_mean, tokens, heads, valid_kv_len});
  }
}

// The 40-head BF16 path uses 512 threads for short inputs, otherwise 256.
// Other widths come from qkv.size(2); uncommon heads use streaming launchers.
template <typename Launch>
void dispatch_heads(int64_t heads, Launch launch) {
  switch (heads) {
    case 16: launch(std::integral_constant<int, 16>{}); break;
    case 24: launch(std::integral_constant<int, 24>{}); break;
    case 32: launch(std::integral_constant<int, 32>{}); break;
    case 40: launch(std::integral_constant<int, 40>{}); break;
    case 64: launch(std::integral_constant<int, 64>{}); break;
    default: launch(std::integral_constant<int, 0>{}); break;
  }
}
}  // namespace deepklox::wan

namespace FLASH_NAMESPACE {
std::vector<torch::Tensor> fused_norm_rope_quant(
    torch::Tensor qkv,
    const torch::Tensor& q_weight,
    const torch::Tensor& k_weight,
    const torch::Tensor& cos_sin,
    double epsilon,
    const c10::optional<torch::Tensor>& positions,
    const std::string& ring_precision,
    bool smooth_v,
    const c10::optional<std::string>& qk_rotation,
    int64_t rotation_seed,
    const c10::optional<int64_t>& valid_kv_len) {
  using namespace deepklox::wan;
  RingPrecision precision;
  if (ring_precision == "bf16") {
    precision = RingPrecision::kBf16;
  } else if (ring_precision == "fp8_mixed") {
    precision = RingPrecision::kFp8Mixed;
  } else if (ring_precision == "mxfp4") {
    precision = RingPrecision::kMxFp4;
  } else if (ring_precision == "mxfp8") {
    precision = RingPrecision::kMxFp8;
  } else {
    TORCH_CHECK(
        false,
        "Unsupported ring_precision '", ring_precision,
        "'; expected 'bf16', 'fp8_mixed', 'mxfp4', or 'mxfp8'");
  }
  TORCH_CHECK(qkv.device().is_xpu(), "qkv must be an XPU tensor");
  TORCH_CHECK(
      q_weight.device() == qkv.device() && k_weight.device() == qkv.device());
  TORCH_CHECK(cos_sin.device() == qkv.device());
  TORCH_CHECK(qkv.is_contiguous());
  TORCH_CHECK(q_weight.is_contiguous() && k_weight.is_contiguous());
  TORCH_CHECK(cos_sin.is_contiguous());
  TORCH_CHECK(qkv.scalar_type() == at::kBFloat16);
  TORCH_CHECK(q_weight.scalar_type() == at::kBFloat16);
  TORCH_CHECK(k_weight.scalar_type() == at::kBFloat16);
  TORCH_CHECK(cos_sin.scalar_type() == at::kFloat);
  TORCH_CHECK(
      qkv.dim() == 4 && qkv.size(1) == 3 && qkv.size(3) == kHeadDim,
      "qkv must have shape [tokens, 3, heads, ", kHeadDim, "]");
  TORCH_CHECK(qkv.size(2) > 0 &&
                  qkv.size(2) <= (std::numeric_limits<int>::max() - 256) / kHeadDim,
              "heads must be positive and flattened width must fit int range");
  TORCH_CHECK(precision != RingPrecision::kMxFp8 || qkv.size(2) % 2 == 0,
              "heads must be even; got ", qkv.size(2));
  TORCH_CHECK(
      precision != RingPrecision::kMxFp8 ||
          (reinterpret_cast<std::uintptr_t>(qkv.data_ptr()) % 32 == 0 &&
           reinterpret_cast<std::uintptr_t>(q_weight.data_ptr()) % 32 == 0 &&
           reinterpret_cast<std::uintptr_t>(k_weight.data_ptr()) % 32 == 0),
      "MXFP8 qkv, q_weight and k_weight must be 32-byte aligned");
  TORCH_CHECK(q_weight.numel() == qkv.size(2) * kHeadDim);
  TORCH_CHECK(k_weight.numel() == qkv.size(2) * kHeadDim);
  TORCH_CHECK(cos_sin.dim() >= 2 && cos_sin.size(-1) == kHeadDim);
  const bool has_positions = positions.has_value() && positions->defined();
  if (has_positions) {
    TORCH_CHECK(positions->device() == qkv.device());
    TORCH_CHECK(positions->scalar_type() == at::kLong);
    TORCH_CHECK(positions->is_contiguous());
    TORCH_CHECK(positions->numel() == qkv.size(0));
  } else {
    TORCH_CHECK(cos_sin.numel() >= qkv.size(0) * kHeadDim);
  }

  const auto byte_options = qkv.options().dtype(torch::kUInt8);
  const int64_t tokens = qkv.size(0);
  const int64_t heads = qkv.size(2);
  const int64_t width = heads * kHeadDim;
  const bool rotate = qk_rotation.has_value() && *qk_rotation != "none";
  TORCH_CHECK(!rotate || *qk_rotation == "auto" || *qk_rotation == "rh128",
              "qk_rotation must be 'none', 'auto', 'rh128', or None");
  const int64_t valid_tokens = valid_kv_len.value_or(tokens);
  TORCH_CHECK(valid_tokens >= 0 && valid_tokens <= tokens,
              "valid_kv_len must be in [0, tokens]");
  TORCH_CHECK(precision == RingPrecision::kMxFp8 ||
                  (!smooth_v && !rotate && !valid_kv_len.has_value()),
              "smoothing, rotation, valid_kv_len and V mean require mxfp8");
  TORCH_CHECK(tokens > 0 || !smooth_v,
              "returning V mean requires a nonempty sequence");
  const int64_t* positions_ptr =
      has_positions ? positions->data_ptr<int64_t>() : nullptr;

  at::DeviceGuard device_guard(qkv.device());
#ifndef NDEBUG
  // All BF16/MXFP4/FP8-mixed launches below share this validated lookup range.
  // Cache rows are flattened so [S,128] and [S,1,128] have identical semantics.
  // Device reductions and their host synchronization are debug-only; release
  // callers must supply positions in [0, cos_sin.numel() / kHeadDim).
  if (has_positions && tokens > 0) {
    const int64_t cache_rows = cos_sin.numel() / kHeadDim;
    const auto bounds = at::aminmax(*positions);
    const int64_t min_position = std::get<0>(bounds).item<int64_t>();
    const int64_t max_position = std::get<1>(bounds).item<int64_t>();
    TORCH_CHECK(min_position >= 0 && max_position < cache_rows,
                "positions must be in [0, ", cache_rows,
                "); got min=", min_position, ", max=", max_position);
  }
#endif
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  if (precision == RingPrecision::kBf16) {
    auto q_output = torch::empty({tokens, heads, kHeadDim}, qkv.options());
    auto k_output = torch::empty({tokens, heads, kHeadDim}, qkv.options());
    auto v_output = torch::empty({tokens, heads, kHeadDim}, qkv.options());
    dispatch_heads(heads, [&](auto head_config) {
      constexpr int Heads = decltype(head_config)::value;
      constexpr int Threads = Heads == 64 ? 512 : Heads == 16 ? 128 : 256;
      auto launch = [&](auto thread_config) {
        constexpr int WorkGroupSize = decltype(thread_config)::value;
      launch_wan_norm_rope<Heads, WorkGroupSize>(
          queue,
          reinterpret_cast<bf16_t*>(qkv.data_ptr()),
          reinterpret_cast<bf16_t*>(q_output.data_ptr()),
          reinterpret_cast<bf16_t*>(k_output.data_ptr()),
          reinterpret_cast<bf16_t*>(v_output.data_ptr()),
          reinterpret_cast<const bf16_t*>(q_weight.data_ptr()),
          reinterpret_cast<const bf16_t*>(k_weight.data_ptr()),
          cos_sin.data_ptr<float>(),
          positions_ptr,
          tokens,
          heads,
          static_cast<float>(epsilon));
    };
      if constexpr (Heads == 40) {
        if (tokens <= 512) {
          launch(std::integral_constant<int, 512>{});
          return;
        }
      }
      launch(std::integral_constant<int, Threads>{});
    });
    return {
        q_output,
        k_output,
        v_output,
        torch::empty({0}, byte_options),
        torch::empty({0}, byte_options),
        torch::empty({0}, byte_options)};
  }

  // MX quant-group size; the quant launcher verifies it matches this value.
  constexpr int64_t kMxBlockSize = 32;
  const bool qk_mxfp8 = precision == RingPrecision::kMxFp8;
  const bool v_mxfp8 = precision == RingPrecision::kFp8Mixed || qk_mxfp8;
  const char* score_mode = std::getenv("DEEPKLOX_SAGE_V3_BF16_SCORES");
  const bool bf16_scores = score_mode != nullptr &&
      std::strcmp(score_mode, "1") == 0;
  const int64_t scale_width = width / kMxBlockSize;
  const int64_t padded_tokens = ((tokens + 63) / 64) * 64;
    // Shapes describe physical storage. Kernels keep their original linear
    // pointer addressing; no extra kernel, copy, transpose or view is needed.
    const std::vector<int64_t> qk_shape = {
      heads, padded_tokens, qk_mxfp8 ? kHeadDim : kHeadDim / 2};
    const std::vector<int64_t> qk_scale_shape = {
      heads, kHeadDim / kMxBlockSize, padded_tokens};
    auto q_quant = torch::empty(qk_shape, byte_options);
    auto k_quant = torch::empty(qk_shape, byte_options);
    // MXFP4 V stores BDPAS tile bytes, not a token-major packed head dimension.
    auto v_quant = v_mxfp8
      ? torch::empty({heads, padded_tokens, kHeadDim}, byte_options)
      : torch::empty(
        {heads, padded_tokens / kVTileRows, kVTileRows * kHeadDim / 2},
        byte_options);
    auto q_scales = torch::empty(qk_scale_shape, byte_options);
    auto k_scales = torch::empty(qk_scale_shape, byte_options);
    auto v_scales = torch::empty(
      {heads, padded_tokens / kMxBlockSize, kHeadDim}, byte_options);
  auto value_mean = smooth_v
      ? torch::empty({1, heads, kHeadDim}, qkv.options().dtype(torch::kFloat32))
      : torch::Tensor();
  const auto rotation_mask = rotate ? wan_rotation_mask(rotation_seed)
                                    : std::array<uint32_t, 4>{};

  dispatch_heads(heads, [&](auto head_config) {
    constexpr int Heads = decltype(head_config)::value;
    constexpr int Threads = Heads != 0 && Heads <= 40 ? 128 : 256;
    if (qk_mxfp8) {
      auto launch = [&](auto smoothing, auto rotation) {
        auto launch_chunk = [&](auto chunk) {
          launch_wan_norm_rope_quant_all_mxfp8<
              Heads, Threads, decltype(smoothing)::value,
              decltype(rotation)::value, decltype(chunk)::value>(
            queue, reinterpret_cast<const bf16_t*>(qkv.data_ptr()),
            reinterpret_cast<const bf16_t*>(q_weight.data_ptr()),
            reinterpret_cast<const bf16_t*>(k_weight.data_ptr()),
            cos_sin.data_ptr<float>(), positions_ptr,
            q_quant.data_ptr<uint8_t>(), k_quant.data_ptr<uint8_t>(),
            v_quant.data_ptr<uint8_t>(), q_scales.data_ptr<uint8_t>(),
            k_scales.data_ptr<uint8_t>(), v_scales.data_ptr<uint8_t>(),
            tokens, heads, scale_width, static_cast<float>(epsilon),
            rotation_mask, valid_tokens,
            smooth_v ? value_mean.data_ptr<float>() : nullptr,
            qkv.options().dtype(torch::kFloat32));
        };
        if constexpr (decltype(smoothing)::value) {
          if (tokens <= 512) {
            launch_chunk(std::integral_constant<int, 64>{});
            return;
          }
          if (tokens <= 14352) {
            launch_chunk(std::integral_constant<int, 192>{});
            return;
          }
        }
        launch_chunk(std::integral_constant<int, 384>{});
      };
      if (smooth_v) {
        if (rotate) launch(std::true_type{}, std::true_type{});
        else launch(std::true_type{}, std::false_type{});
      } else {
        if (rotate) launch(std::false_type{}, std::true_type{});
        else launch(std::false_type{}, std::false_type{});
      }
      return;
    }
    auto launch = v_mxfp8 ? launch_wan_norm_rope_quant_mxfp8<Heads, Threads>
               : bf16_scores ? launch_wan_norm_rope_quant_mxfp4<Heads, Threads, true>
               : launch_wan_norm_rope_quant_mxfp4<Heads, Threads, false>;
    launch(
      queue,
      reinterpret_cast<const bf16_t*>(qkv.data_ptr()),
      reinterpret_cast<const bf16_t*>(q_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(k_weight.data_ptr()),
      cos_sin.data_ptr<float>(),
      positions_ptr,
      q_quant.data_ptr<uint8_t>(),
      k_quant.data_ptr<uint8_t>(),
      v_quant.data_ptr<uint8_t>(),
      q_scales.data_ptr<uint8_t>(),
      k_scales.data_ptr<uint8_t>(),
      v_scales.data_ptr<uint8_t>(),
      tokens,
      heads,
      scale_width,
      static_cast<float>(epsilon));
  });

  std::vector<torch::Tensor> outputs = {
      q_quant, k_quant, v_quant, q_scales, k_scales, v_scales};
  if (smooth_v) outputs.push_back(value_mean);
  return outputs;
}
}  // namespace FLASH_NAMESPACE

