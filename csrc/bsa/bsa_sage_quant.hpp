/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <type_traits>
#include <cstdlib>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/math.hpp>
#include "cute/arch/legacy/copy_xe.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"
#include "../namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

// cuDNN Sage FP8 contract: Q is scaled per row, mean-centered K is scaled per
// 16-token block, V is scaled per channel, and every surface is
// sequence-padded with native HND/NHD strides.

namespace FLASH_NAMESPACE::bsa::sage_quant {

constexpr int kWg = 256;
constexpr int kDim = 128;
constexpr int kQWg = 256;
constexpr int kQTile = 64;
constexpr int kK16Wg = 32;
constexpr int kK16BlocksPerWg = 1;
constexpr float kFp8Max = 448.0f;
using Fp8 = sycl::ext::oneapi::experimental::fp8_e4m3;

inline uint8_t fp32_to_e4m3(float value) {
  // Round to odd before the hardware half-to-E4M3 conversion to avoid
  // double rounding at E4M3 midpoints.
  sycl::half truncated =
      sycl::vec<float, 1>(value).convert<sycl::half, sycl::rounding_mode::rtz>()[0];
  uint16_t bits = sycl::bit_cast<uint16_t>(truncated);
  if (float(truncated) != value) bits |= 1;
  return Fp8(sycl::bit_cast<sycl::half>(bits)).vals[0];
}


template <typename T, int N>
struct alignas(sizeof(T) * N) Vec {
  T v[N];

  template <bool Aligned>
  static Vec load(const T* ptr) {
    if constexpr (Aligned) {
      return *reinterpret_cast<const Vec*>(ptr);
    } else {
      Vec result;
#pragma unroll
      for (int i = 0; i < N; ++i) result.v[i] = ptr[i];
      return result;
    }
  }

  static bool is_aligned(const T* ptr, size_t head_stride, size_t token_stride) {
    return reinterpret_cast<uintptr_t>(ptr) % alignof(Vec) == 0 &&
           head_stride % N == 0 && token_stride % N == 0;
  }
};


#if defined(__SYCL_DEVICE_ONLY__)
#define BSA_SAGE_PACKED_CVT 1
// Preserve BF16 product rounding before converting through FP16 to E4M3.
static inline void sage_quantize8(Vec<sycl::ext::oneapi::bfloat16, 8> const& src,
                                sycl::ext::oneapi::bfloat16 inv_scale,
                                Vec<uint8_t, 8>& dst) {
  auto const& in =
      reinterpret_cast<cute::intel::vector_t<uint16_t, 8> const&>(src);
  auto& out = reinterpret_cast<cute::intel::vector_t<uint8_t, 8>&>(dst);
  float scale = float(inv_scale);
  asm(
      "{\n"
      ".decl IN_BF   v_type=G type=BF num_elts=128 alias=<%1,0>\n"
      ".decl OUT_B   v_type=G type=B  num_elts=128 alias=<%0,0>\n"
      ".decl SCALE_F v_type=G type=F  num_elts=1   alias=<%2,0>\n"
      ".decl TMP_F   v_type=G type=F  num_elts=128 align=64\n"
      ".decl TMP_BF  v_type=G type=BF num_elts=128 align=64\n"
      ".decl TMP_HF  v_type=G type=HF num_elts=128 align=64\n"
      // BF16 -> F32 (exact), product in F32 with the broadcast scale
      "mov (M1_NM,32) TMP_F(0,0)<1>    IN_BF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,32)<1>   IN_BF(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,64)<1>   IN_BF(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,96)<1>   IN_BF(0,96)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,0)<1>    TMP_F(0,0)<1;1,0>   SCALE_F(0,0)<0;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,32)<1>   TMP_F(0,32)<1;1,0>  SCALE_F(0,0)<0;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,64)<1>   TMP_F(0,64)<1;1,0>  SCALE_F(0,0)<0;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,96)<1>   TMP_F(0,96)<1;1,0>  SCALE_F(0,0)<0;1,0>\n"
      // F32 -> BF16 (RNE; the contractual product rounding) -> F32 (exact)
      "mov (M1_NM,32) TMP_BF(0,0)<1>   TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,32)<1>  TMP_F(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,64)<1>  TMP_F(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,96)<1>  TMP_F(0,96)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,0)<1>    TMP_BF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,32)<1>   TMP_BF(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,64)<1>   TMP_BF(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,96)<1>   TMP_BF(0,96)<1;1,0>\n"
      // F32 -> HF (RNE) -> E4M3 (hardware fcvt, RNE)
      "mov (M1_NM,32) TMP_HF(0,0)<1>   TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,32)<1>  TMP_F(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,64)<1>  TMP_F(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,96)<1>  TMP_F(0,96)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,0)<1>  TMP_HF(0,0)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,32)<1> TMP_HF(0,32)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,64)<1> TMP_HF(0,64)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,96)<1> TMP_HF(0,96)<1;1,0>\n"
      "}\n"
      : "=rw"(out)
      : "rw"(in), "rw.u"(scale));
}

/* Per-channel-scale variant for the V producer: same reference chain, but
   each of the eight channels has its own bf16 inverse scale. The V producer
   runs SIMD32, so subgroup-wide element counts double to 256. */
static inline void sage_quantize8_per_channel(
    Vec<sycl::ext::oneapi::bfloat16, 8> const& src,
    Vec<sycl::ext::oneapi::bfloat16, 8> const& inv_scale,
    Vec<uint8_t, 8>& dst) {
  auto const& in =
      reinterpret_cast<cute::intel::vector_t<uint16_t, 8> const&>(src);
  auto const& inv =
      reinterpret_cast<cute::intel::vector_t<uint16_t, 8> const&>(inv_scale);
  auto& out = reinterpret_cast<cute::intel::vector_t<uint8_t, 8>&>(dst);
  asm(
      "{\n"
      ".decl IN_BF   v_type=G type=BF num_elts=256 alias=<%1,0>\n"
      ".decl INV_BF  v_type=G type=BF num_elts=256 alias=<%2,0>\n"
      ".decl OUT_B   v_type=G type=B  num_elts=256 alias=<%0,0>\n"
      ".decl TMP_F   v_type=G type=F  num_elts=256 align=64\n"
      ".decl SCL_F   v_type=G type=F  num_elts=256 align=64\n"
      ".decl TMP_BF  v_type=G type=BF num_elts=256 align=64\n"
      ".decl TMP_HF  v_type=G type=HF num_elts=256 align=64\n"
      // BF16 -> F32 (exact) for values and per-channel inverse scales
      "mov (M1_NM,32) TMP_F(0,0)<1>    IN_BF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,32)<1>   IN_BF(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,64)<1>   IN_BF(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,96)<1>   IN_BF(0,96)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,128)<1>  IN_BF(0,128)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,160)<1>  IN_BF(0,160)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,192)<1>  IN_BF(0,192)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,224)<1>  IN_BF(0,224)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,0)<1>    INV_BF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,32)<1>   INV_BF(0,32)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,64)<1>   INV_BF(0,64)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,96)<1>   INV_BF(0,96)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,128)<1>  INV_BF(0,128)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,160)<1>  INV_BF(0,160)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,192)<1>  INV_BF(0,192)<1;1,0>\n"
      "mov (M1_NM,32) SCL_F(0,224)<1>  INV_BF(0,224)<1;1,0>\n"
      // product in F32 with per-channel scales
      "mul (M1_NM,32) TMP_F(0,0)<1>    TMP_F(0,0)<1;1,0>    SCL_F(0,0)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,32)<1>   TMP_F(0,32)<1;1,0>   SCL_F(0,32)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,64)<1>   TMP_F(0,64)<1;1,0>   SCL_F(0,64)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,96)<1>   TMP_F(0,96)<1;1,0>   SCL_F(0,96)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,128)<1>  TMP_F(0,128)<1;1,0>  SCL_F(0,128)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,160)<1>  TMP_F(0,160)<1;1,0>  SCL_F(0,160)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,192)<1>  TMP_F(0,192)<1;1,0>  SCL_F(0,192)<1;1,0>\n"
      "mul (M1_NM,32) TMP_F(0,224)<1>  TMP_F(0,224)<1;1,0>  SCL_F(0,224)<1;1,0>\n"
      // F32 -> BF16 (RNE; contractual product rounding) -> F32 -> HF -> E4M3
      "mov (M1_NM,32) TMP_BF(0,0)<1>   TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,32)<1>  TMP_F(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,64)<1>  TMP_F(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,96)<1>  TMP_F(0,96)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,128)<1> TMP_F(0,128)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,160)<1> TMP_F(0,160)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,192)<1> TMP_F(0,192)<1;1,0>\n"
      "mov (M1_NM,32) TMP_BF(0,224)<1> TMP_F(0,224)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,0)<1>    TMP_BF(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,32)<1>   TMP_BF(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,64)<1>   TMP_BF(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,96)<1>   TMP_BF(0,96)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,128)<1>  TMP_BF(0,128)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,160)<1>  TMP_BF(0,160)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,192)<1>  TMP_BF(0,192)<1;1,0>\n"
      "mov (M1_NM,32) TMP_F(0,224)<1>  TMP_BF(0,224)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,0)<1>   TMP_F(0,0)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,32)<1>  TMP_F(0,32)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,64)<1>  TMP_F(0,64)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,96)<1>  TMP_F(0,96)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,128)<1> TMP_F(0,128)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,160)<1> TMP_F(0,160)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,192)<1> TMP_F(0,192)<1;1,0>\n"
      "mov (M1_NM,32) TMP_HF(0,224)<1> TMP_F(0,224)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,0)<1>   TMP_HF(0,0)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,32)<1>  TMP_HF(0,32)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,64)<1>  TMP_HF(0,64)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,96)<1>  TMP_HF(0,96)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,128)<1> TMP_HF(0,128)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,160)<1> TMP_HF(0,160)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,192)<1> TMP_HF(0,192)<1;1,0>\n"
      "fcvt (M1_NM,32) OUT_B(0,224)<1> TMP_HF(0,224)<1;1,0>\n"
      "}\n"
      : "=rw"(out)
      : "rw"(in), "rw"(inv));
}
#else
#define BSA_SAGE_PACKED_CVT 0
#endif

template <typename T, bool AlignedInput, int Tile,
          bool TokenMajorOrder = false>
struct QuantQRows {
  const T* in;
  uint8_t* out;
  float* scales;
  int heads, seq, padded;
  size_t head_stride, token_stride;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(
      sycl::nd_item<1> item) const {
    int gid = int(item.get_group(0));
    int tiles = (seq + Tile - 1) / Tile;
    int head = TokenMajorOrder ? gid % heads : gid / tiles;
    int tile = TokenMajorOrder ? gid / heads : gid % tiles;
    int rows = sycl::min(Tile, seq - tile * Tile);
    int count = rows * kDim;
    int tid = int(item.get_local_id(0));
    constexpr int rows_per_thread = Tile * kDim / (kQWg * 8);
    Vec<T, 8> cache[rows_per_thread];
    float local_max[rows_per_thread] = {};
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
      int x = (tid + i * kQWg) * 8;
      int row = x / kDim;
      int channel = x % kDim;
      Vec<T, 8> values =
          x < count
              ? Vec<T, 8>::template load<AlignedInput>(
                    in + size_t(head) * head_stride +
                    size_t(tile * Tile + row) * token_stride + channel)
              : Vec<T, 8>{};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        cache[i].v[j] = values.v[j];
        local_max[i] =
            sycl::fmax(local_max[i], sycl::fabs(float(values.v[j])));
      }
    }
    T inv[rows_per_thread];
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
      int row = tid / 16 + i * (kQWg / 16);
      float maximum = sycl::reduce_over_group(
          item.get_sub_group(), local_max[i], sycl::maximum<float>{});
      float scale = sycl::fmax(maximum, 1.0e-3f) / kFp8Max;
      T rounded_scale = T(scale);
      inv[i] = T(1.0f) / rounded_scale;
      if (item.get_sub_group().get_local_linear_id() == 0 && row < rows)
        scales[size_t(head) * seq + tile * Tile + row] = scale;
    }
#pragma unroll
    for (int i = 0; i < rows_per_thread; ++i) {
      int x = (tid + i * kQWg) * 8;
      if (x < count) {
        Vec<uint8_t, 8> values;
#if BSA_SAGE_PACKED_CVT
        sage_quantize8(cache[i], inv[i], values);
#else
#pragma unroll
        for (int j = 0; j < 8; ++j)
          values.v[j] =
              Fp8(sycl::half(T(cache[i].v[j] * inv[i]))).vals[0];
#endif
        *reinterpret_cast<Vec<uint8_t, 8>*>(
            out + (size_t(head) * padded + tile * Tile) * kDim + x) = values;
      }
    }
  }
};

template <typename T, bool BlockLoads, bool TokenMajorOrder = false>
struct KMeanPartial {
  const T* in;
  float* partial;
  int heads, seq, chunks;
  size_t head_stride, token_stride;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(
      sycl::nd_item<1> item) const {
    int task = int(item.get_group(0));
    int head = TokenMajorOrder ? task % heads : task / chunks;
    int chunk = TokenMajorOrder ? task / heads : task % chunks;
    int channel = int(item.get_local_id(0));
    int first_channel = int(item.get_sub_group().get_group_linear_id()) * 16;
    int rows = sycl::min(256, seq - chunk * 256);
    const T* base = in + size_t(head) * head_stride
                      + size_t(chunk * 256) * token_stride;
    float sum = 0.0f;
    if constexpr (BlockLoads) {
      for (int offset = 0; offset < rows; offset += 32) {
        T values[32];
        cute::XE_2D_U16x32x16_LD_N::copy(
            base, kDim * sizeof(T), rows, token_stride * sizeof(T),
            cute::intel::coord_t{first_channel, offset}, values);
#pragma unroll
        for (int i = 0; i < 32; ++i) sum += float(values[i]);
      }
    } else {
      for (int row = 0; row < rows; ++row)
        sum += float(base[size_t(row) * token_stride + channel]);
    }
    partial[(size_t(head) * chunks + chunk) * kDim + channel] = sum;
  }
};

struct KMeanFinalize {
  const float* partial;
  float* mean;
  int seq, chunks;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int head = int(item.get_group(0));
    int channel = int(item.get_local_id(0));
    float sum = 0.0f;
    for (int chunk = 0; chunk < chunks; ++chunk)
      sum += partial[(size_t(head) * chunks + chunk) * kDim + channel];
    mean[head * kDim + channel] =
        sycl::ext::intel::math::fdiv_rn(sum, float(seq));
  }
};

template <typename T, bool AlignedInput, bool TokenMajorOrder = false>
struct QuantK16 {
  const T* in;
  uint8_t* out;
  const float* mean;
  float* scales;
  int heads, seq, padded, blocks;
  size_t head_stride, token_stride;
  // Optional old -> new 64-token tile map for the packed output (null keeps
  // the source order).
  int const* tile_dest = nullptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(
      sycl::nd_item<1> item) const {
    int const groups_per_head = (blocks + kK16BlocksPerWg - 1)
                              / kK16BlocksPerWg;
    int const gid = int(item.get_group(0));
    int const head = TokenMajorOrder ? gid % heads : gid / groups_per_head;
    int const block_group = TokenMajorOrder ? gid / heads
                                            : gid % groups_per_head;
    int const block = block_group * kK16BlocksPerWg
                    + int(item.get_local_id(0)) / kK16Wg;
    if (block >= blocks) return;
    int const tid = int(item.get_local_id(0)) % kK16Wg;
    int col = (tid % 16) * 8;
    Vec<float, 8> center = *reinterpret_cast<Vec<float, 8> const*>(
        mean + head * kDim + col);
    float centered[8][8];
    float local_max = 0.0f;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      int seq_idx = block * 16 + tid / 16 + pair * 2;
      Vec<T, 8> source = seq_idx < seq
          ? Vec<T, 8>::template load<AlignedInput>(
                in + size_t(head) * head_stride + size_t(seq_idx) * token_stride + col)
          : Vec<T, 8>{};
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // cuDNN includes zero-filled tail rows in the centered-block absmax.
        centered[pair][i] = float(source.v[i]) - center.v[i];
        local_max = sycl::fmax(local_max, sycl::fabs(centered[pair][i]));
      }
    }
    float maximum = sycl::reduce_over_group(
        item.get_sub_group(), local_max, sycl::maximum<float>{});
    float scale = sycl::ext::intel::math::fdiv_rn(
        sycl::fmax(maximum, 1.0e-3f), kFp8Max);
    int const dest_block = tile_dest == nullptr
        ? block
        : tile_dest[block / 4] * 4 + block % 4;
    if (tid == 0) scales[head * blocks + dest_block] = scale;
    float reciprocal = sycl::native::recip(scale);
    reciprocal = sycl::fma(
        sycl::fma(-scale, reciprocal, 1.0f), reciprocal, reciprocal);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
      int seq_idx = block * 16 + tid / 16 + pair * 2;
      if (seq_idx < seq) {
        Vec<uint8_t, 8> result;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          float quotient = centered[pair][i] * reciprocal;
          quotient = sycl::fma(
              sycl::fma(-quotient, scale, centered[pair][i]), reciprocal, quotient);
          result.v[i] = fp32_to_e4m3(quotient);
        }
        int const dest_idx = dest_block * 16 + (seq_idx - block * 16);
        *reinterpret_cast<Vec<uint8_t, 8>*>(
            out + (size_t(head) * padded + dest_idx) * kDim + col) = result;
      }
    }
  }
};

template <typename T>
struct GlobalAbsMax {
  const T* in;
  float* maximum;
  size_t count;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t i = item.get_global_id(0) * 8;
    float value = 0.0f;
    if (i < count) {
      Vec<T, 8> values = *reinterpret_cast<Vec<T, 8> const*>(in + i);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        value = sycl::fmax(value, sycl::fabs(float(values.v[j])));
    }
    float group_max = sycl::reduce_over_group(
        item.get_group(), value, sycl::maximum<float>{});
    if (item.get_local_id(0) == 0) {
      auto& bits = *reinterpret_cast<unsigned int*>(maximum);
      sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed,
                       sycl::memory_scope::device>
          atom(bits);
      atom.fetch_max(sycl::bit_cast<unsigned int>(group_max));
    }
  }
};

template <typename T>
struct QuantKCommon {
  const T* in;
  uint8_t* out;
  const float* maximum;
  float* scales;
  int heads, seq, padded, scale_cols;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t i = item.get_global_id(0) * 8;
    size_t count = size_t(heads) * seq * kDim;
    float m = *maximum;
    if (i < count) {
      size_t row = i / kDim;
      size_t channel = i % kDim;
      size_t head = row / seq;
      size_t token = row % seq;
      sycl::half inv = sycl::half(m > 0.0f ? kFp8Max / m : 0.0f);
      Vec<T, 8> source = *reinterpret_cast<Vec<T, 8> const*>(in + i);
      Vec<uint8_t, 8> values;
#pragma unroll
      for (int j = 0; j < 8; ++j)
        values.v[j] = Fp8(sycl::half(source.v[j]) * inv).vals[0];
      *reinterpret_cast<Vec<uint8_t, 8>*>(
          out + (head * padded + token) * kDim + channel) = values;
    }
    size_t scale_count = size_t(heads) * scale_cols;
    for (size_t s = item.get_global_id(0); s < scale_count;
         s += item.get_global_range(0))
      scales[s] = m > 0.0f ? m / kFp8Max : 1.0f;
  }
};

template <typename F, typename... Flags>
inline void dispatch_bools(F&& f, bool flag, Flags... flags) {
  auto invoke = [&](auto value) {
    if constexpr (sizeof...(Flags) == 0) {
      f(value);
    } else {
      dispatch_bools([&](auto... values) { f(value, values...); }, flags...);
    }
  };
  if (flag) invoke(std::true_type{});
  else invoke(std::false_type{});
}

template <typename T>
inline void launch_q(sycl::queue& queue, const T* q, uint8_t* q_out,
                     float* q_scale, int heads, int sq, int q_padded,
                     size_t head_stride = 0, size_t token_stride = 0,
                     bool token_major_order = false) {
  constexpr int q_tile = 128;
  int q_groups = heads * ((sq + q_tile - 1) / q_tile);
  size_t hs = head_stride ? head_stride : size_t(sq) * kDim;
  size_t ts = token_stride ? token_stride : size_t(kDim);
  auto submit = [&](auto aligned, auto token_major) {
    using Kernel = QuantQRows<T, decltype(aligned)::value,
                              q_tile,
                              decltype(token_major)::value>;
    Kernel q_kernel{q, q_out, q_scale, heads, sq, q_padded, hs, ts};
    deepklox::nd_launch<Kernel>(
        queue, sycl::nd_range<1>(size_t(q_groups) * kQWg, kQWg), q_kernel);
  };
  bool const aligned = Vec<T, 8>::is_aligned(q, hs, ts);
  dispatch_bools(submit, aligned, token_major_order);
}

template <typename T>
inline void launch_k16(sycl::queue& queue, const T* k, uint8_t* k_out,
                       float* k_scale, float* k_mean, float* k_partial,
                       int heads, int skv,
                       int kv_padded, size_t head_stride = 0,
                       size_t token_stride = 0,
                       bool token_major_order = false,
                       int const* tile_dest = nullptr) {
  size_t hs = head_stride ? head_stride : size_t(skv) * kDim;
  size_t ts = token_stride ? token_stride : size_t(kDim);
  int chunks = (skv + 255) / 256;
  auto submit_mean = [&](auto block_loads, auto token_major) {
    using Kernel = KMeanPartial<
        T, decltype(block_loads)::value, decltype(token_major)::value>;
    Kernel mean_kernel{k, k_partial, heads, skv, chunks, hs, ts};
    deepklox::nd_launch<Kernel>(
        queue, sycl::nd_range<1>(size_t(heads) * chunks * kDim, kDim),
        mean_kernel);
  };
  // Contiguous tensors may start at an unaligned storage offset.
  bool const block_loads = reinterpret_cast<uintptr_t>(k) % 64 == 0 &&
      hs * sizeof(T) % 64 == 0 && ts * sizeof(T) % 4 == 0 &&
      ts * sizeof(T) <= 0xFFFFFF;
  dispatch_bools(submit_mean, block_loads, token_major_order);
  KMeanFinalize finalize{k_partial, k_mean, skv, chunks};
  deepklox::nd_launch<KMeanFinalize>(
      queue, sycl::nd_range<1>(size_t(heads) * kDim, kDim), finalize);
  int blocks = (skv + 15) / 16;
  auto submit_quant = [&](auto aligned, auto token_major) {
    using Kernel = QuantK16<
        T, decltype(aligned)::value, decltype(token_major)::value>;
    Kernel quant_kernel{
        k, k_out, k_mean, k_scale, heads, skv, kv_padded, blocks, hs, ts,
        tile_dest};
    deepklox::nd_launch<Kernel>(
        queue,
        sycl::nd_range<1>(
            size_t(heads) * ((blocks + kK16BlocksPerWg - 1)
                             / kK16BlocksPerWg)
                * (kK16Wg * kK16BlocksPerWg),
            kK16Wg * kK16BlocksPerWg),
        quant_kernel);
  };
  bool const aligned = Vec<T, 8>::is_aligned(k, hs, ts);
  dispatch_bools(submit_quant, aligned, token_major_order);
}

template <typename T>
inline void launch_k(sycl::queue& queue, const T* k, uint8_t* k_out,
                     float* k_scale, float* k_max, int heads, int skv,
                     int kv_padded) {
  queue.memset(k_max, 0, sizeof(float));
  size_t k_count = size_t(heads) * skv * kDim;
  size_t vectors = (k_count + 7) / 8;
  size_t global = ((vectors + kWg - 1) / kWg) * kWg;
  GlobalAbsMax<T> max_kernel{k, k_max, k_count};
  deepklox::nd_launch<GlobalAbsMax<T>>(
      queue, sycl::nd_range<1>(global, kWg), max_kernel);
  QuantKCommon<T> k_kernel{
      k, k_out, k_max, k_scale, heads, skv, kv_padded, (skv + 15) / 16};
  deepklox::nd_launch<QuantKCommon<T>>(
      queue, sycl::nd_range<1>(global, kWg), k_kernel);
}

}  // namespace FLASH_NAMESPACE::bsa::sage_quant
