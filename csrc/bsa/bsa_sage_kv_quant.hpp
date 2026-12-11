/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Fused common-scale K and per-channel V E4M3 quantization for Xe3P BSA.
 *
 *   Stage 1: one workgroup per (row, seq-chunk). 256 threads;
 *     each thread owns 8 consecutive channels (16-byte vector load per token)
 *     and folds its per-channel absmax into a tiny [num_rows, head_dim] buffer
 *     via atomic_fetch_max on the float bits (monotonic for non-negative floats;
 *     no float atomic_max in this runtime).
 *   Stage 2: computes each channel's scale and rounded reciprocal once.
 *   Stage 3: same parallelism as Stage 1. Reads V, multiplies by the cached
 *     reciprocal in the NATIVE type (T), and converts with the
 *     SYCL e4m3 constructor (round-to-even, saturates to 448) -- a single
 *     hardware cvt on Xe3 -- and writes 8 bytes of e4m3 per 16 bytes read.
 *
 * This BSA-private copy keeps native HND/NHD stride and padded-output support
 * out of SageAttention's V-only quantizer.
 **************************************************************************************************/

#if !defined(BSA_SAGE_KV_QUANT_HPP)
#define BSA_SAGE_KV_QUANT_HPP

#include <sycl/sycl.hpp>
#include "bsa_sage_quant.hpp"
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"  // sycl::ext::oneapi::experimental::fp8_e4m3
#include "../namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

// In the production library these come from the cutlass headers; define them
// for standalone compilation (SYCL host/device code is unified, so they can be
// empty / plain pragmas).
#ifndef CUTLASS_DEVICE
#define CUTLASS_DEVICE
#endif
#ifndef CUTLASS_PRAGMA_UNROLL
#define CUTLASS_PRAGMA_UNROLL _Pragma("unroll")
#endif

namespace FLASH_NAMESPACE::bsa::sage_kv_quant {

constexpr float kVqFP8Max   = 448.0f;  // E4M3 max magnitude
constexpr int   kVqWgSize   = 256;     // work-group size of the quant kernels
constexpr int   kVqSubGroup = 32;      // lanes per SYCL subgroup
constexpr int   kVqSeqChunk = 128;     // tokens per (row, workgroup) in Stage 1/3

// Naturally aligned vector so IGC emits one wide load/store per access.
template <typename U, int N>
using BsaVec = sage_quant::Vec<U, N>;

// Reinterpret a non-negative float as its bit pattern. The bit pattern of a
// non-negative float increases monotonically with its value, so an integer
// max on the bits equals a float max on the values.
CUTLASS_DEVICE unsigned int fpos_bits(float x) { return sycl::bit_cast<unsigned int>(x); }

// Stage 1: per-channel absmax across the whole row, folded into a tiny
// [num_rows, head_dim] buffer (zero-initialized) via atomic_fetch_max.
// Data layout: [num_rows, seq_len, head_dim] contiguous (channel innermost).
template <typename T, bool AlignedInput, bool TokenMajorOrder = false>
struct BsaKVQuantAbsMax {
  const T* in;
  const T* k_in = nullptr;
  float* max_buf;  // [num_rows, head_dim], zero-initialized by the caller
  float* k_max = nullptr;
  int seq_len, seq_chunk, head_dim;
  size_t nrows, nsplit;
  size_t input_row_stride, input_token_stride;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) run<128>(item);
    else run<64>(item);
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kVec  = 8;
    constexpr int kTPT  = HeadDim / kVec;          // threads per token
    constexpr int kRows = kVqWgSize / kTPT;        // tokens per workgroup

    int g = int(item.get_global_id(0)) / kVqWgSize;
    int row = TokenMajorOrder ? int(g % nrows) : int(g / nsplit);
    int chunk_idx = TokenMajorOrder ? int(g / nrows) : int(g % nsplit);

    int tid = static_cast<int>(item.get_local_id(0));
    int token_off = tid / kTPT;
    int channel0  = (tid % kTPT) * kVec;

    int local_seq = seq_len - chunk_idx * seq_chunk;
    if (local_seq > seq_chunk) local_seq = seq_chunk;

    const T* chunk_ptr =
        in + size_t(row) * input_row_stride +
        size_t(chunk_idx) * seq_chunk * input_token_stride;

    // Per-channel max over 8 channels in registers.
    float m[kVec];
    float k_local_max = 0.0f;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kVec; ++j) m[j] = 0.0f;
    for (int t = token_off; t < local_seq; t += kRows) {
      BsaVec<T, kVec> pack = BsaVec<T, kVec>::template load<AlignedInput>(
          chunk_ptr + size_t(t) * input_token_stride + channel0);
      BsaVec<T, kVec> kpack{};
      if (k_in) {
        kpack = BsaVec<T, kVec>::template load<AlignedInput>(
            k_in + size_t(row) * input_row_stride
            + size_t(chunk_idx * seq_chunk + t) * input_token_stride
            + channel0);
      }
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kVec; ++j)
        m[j] = sycl::fmax(m[j], sycl::fabs(static_cast<float>(pack.v[j])));
      if (k_in) {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kVec; ++j)
          k_local_max = sycl::fmax(
              k_local_max, sycl::fabs(static_cast<float>(kpack.v[j])));
      }
    }
    if (k_in) {
      float km = sycl::reduce_over_group(
          item.get_group(), k_local_max, sycl::maximum<float>{});
      if (tid == 0) {
        unsigned int& slot = *reinterpret_cast<unsigned int*>(k_max);
        sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed,
                         sycl::memory_scope::device>
            atom(slot);
        atom.fetch_max(fpos_bits(km), sycl::memory_order::relaxed);
      }
    }

    // Workgroup reduce: 256 threads x 8 channels -> 128 per-channel maxima.
    auto slm = sycl::ext::oneapi::group_local_memory_for_overwrite<
        float[kVqWgSize * kVec]>(item.get_group());
    float* s = *slm;
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kVec; ++j) s[tid * kVec + j] = m[j];
    sycl::group_barrier(item.get_group());

    // One thread per channel folds this WG's max into the global max.
    for (int c = tid; c < HeadDim; c += kVqWgSize) {
      int block = c / kVec, slot = c % kVec;
      float mval = 0.0f;
      CUTLASS_PRAGMA_UNROLL
      for (int k = 0; k < kRows; ++k)
        mval = sycl::fmax(mval, s[(k * kTPT + block) * kVec + slot]);
      unsigned int bits = fpos_bits(mval);
      unsigned int& slotref =
          reinterpret_cast<unsigned int*>(max_buf)[size_t(row) * HeadDim + c];
      sycl::atomic_ref<unsigned int, sycl::memory_order::relaxed,
                       sycl::memory_scope::device>
          atom(slotref);
      atom.fetch_max(bits, sycl::memory_order::relaxed);
    }
  }
};

template <typename T>
struct BsaVQuantScales {
  float* maxima_then_inverse;
  float* scales;
  size_t count;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    size_t i = item.get_global_linear_id();
    if (i < count) {
      float scale = sycl::fmax(maxima_then_inverse[i], 1.0e-3f) / kVqFP8Max;
      scales[i] = scale;
      maxima_then_inverse[i] = float(T(1.0f / scale));
    }
  }
};

// Initializing the 20 KiB V-max buffer with a driver memset costs roughly
// 0.6 ms on this runtime.  A small vector store kernel keeps the operation on
// the same in-order queue and removes that launch path from preparation.
struct BsaKVQuantInit {
  float* v_max;
  float* k_max;
  size_t v_vectors;

  void operator()(sycl::item<1> item) const {
    size_t const i = item.get_linear_id();
    if (i < v_vectors)
      *reinterpret_cast<BsaVec<float, 8>*>(v_max + i * 8) =
          BsaVec<float, 8>{};
    if (i == 0 && k_max != nullptr) *k_max = 0.0f;
  }
};

// Stage 3: read the precomputed rounded reciprocal, quantize, and
// write e4m3. Vectorized 16B loads + 8B stores; native-type multiply + the
// hardware e4m3 conversion.
template <typename T, bool AlignedInput, bool TokenMajorOrder = false>
struct BsaKVQuantApply {
  const T* in;
  const T* k_in = nullptr;
  uint8_t* out;
  uint8_t* k_out = nullptr;
  const float* inverse;  // [num_rows, head_dim], rounded to T in Stage 2
  const float* k_max = nullptr;
  float* k_scales = nullptr;
  int k_scale_cols = 0;
  int seq_len, out_seq_len, seq_chunk, head_dim;
  size_t nrows, nsplit;
  size_t input_row_stride, input_token_stride;
  // Optional old -> new 64-token tile map for the packed outputs (null keeps
  // the source order).
  int const* tile_dest = nullptr;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<32>,
        DEEPKLOX_GRF_PROP(512)};
  }

  void operator()(sycl::nd_item<1> item) const {
    if (head_dim == 128) run<128>(item);
    else run<64>(item);
  }

  template <int HeadDim>
  void run(sycl::nd_item<1> item) const {
    constexpr int kVec  = 8;
    constexpr int kTPT  = HeadDim / kVec;
    constexpr int kRows = kVqWgSize / kTPT;

    int g = int(item.get_global_id(0)) / kVqWgSize;
    int row = TokenMajorOrder ? int(g % nrows) : int(g / nsplit);
    int chunk_idx = TokenMajorOrder ? int(g / nrows) : int(g % nsplit);

    int tid = static_cast<int>(item.get_local_id(0));
    int token_off = tid / kTPT;
    int channel0  = (tid % kTPT) * kVec;

    int local_seq = seq_len - chunk_idx * seq_chunk;
    if (local_seq > seq_chunk) local_seq = seq_chunk;

    // Inverse scales in the native type T (7-bit mantissa >> e4m3's 3-bit), so
    // the hardware multiply+convert is accurate.
    BsaVec<T, kVec> inv;
    auto inverse_values = *reinterpret_cast<BsaVec<float, kVec> const*>(
        inverse + size_t(row) * HeadDim + channel0);
    CUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < kVec; ++j) {
      inv.v[j] = T(inverse_values.v[j]);
    }

    const T* chunk_ptr =
        in + size_t(row) * input_row_stride +
        size_t(chunk_idx) * seq_chunk * input_token_stride;
    uint8_t* out_ptr = out + size_t(row) * size_t(out_seq_len) * HeadDim;
    uint8_t* k_out_ptr = k_out
        ? k_out + size_t(row) * size_t(out_seq_len) * HeadDim
        : nullptr;
    int const chunk_first = chunk_idx * seq_chunk;
    sycl::half k_inv = sycl::half(
        k_max && *k_max > 0.0f ? kVqFP8Max / *k_max : 0.0f);

    for (int t = token_off; t < local_seq; t += kRows) {
      BsaVec<T, kVec> pack = BsaVec<T, kVec>::template load<AlignedInput>(
          chunk_ptr + size_t(t) * input_token_stride + channel0);
      BsaVec<uint8_t, kVec> vout;
#if BSA_SAGE_PACKED_CVT
      if constexpr (kVec == 8 && std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        sage_quant::sage_quantize8_per_channel(pack, inv, vout);
      } else {
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kVec; ++j)
          vout.v[j] = sycl::ext::oneapi::experimental::fp8_e4m3(
              sycl::half(T(pack.v[j] * inv.v[j]))).vals[0];
      }
#else
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < kVec; ++j)
        vout.v[j] = sycl::ext::oneapi::experimental::fp8_e4m3(
            sycl::half(T(pack.v[j] * inv.v[j]))).vals[0];
#endif
      BsaVec<uint8_t, kVec> kout;
      if (k_in) {
        BsaVec<T, kVec> kpack = BsaVec<T, kVec>::template load<AlignedInput>(
            k_in + size_t(row) * input_row_stride
            + size_t(chunk_idx * seq_chunk + t) * input_token_stride
            + channel0);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < kVec; ++j)
          kout.v[j] = sycl::ext::oneapi::experimental::fp8_e4m3(
              sycl::half(kpack.v[j]) * k_inv).vals[0];
      }
      int const token = chunk_first + t;
      int const dest = tile_dest == nullptr
          ? token
          : tile_dest[token / 64] * 64 + token % 64;
      *reinterpret_cast<BsaVec<uint8_t, kVec>*>(
          out_ptr + size_t(dest) * HeadDim + channel0) = vout;
      if (k_in)
        *reinterpret_cast<BsaVec<uint8_t, kVec>*>(
            k_out_ptr + size_t(dest) * HeadDim + channel0) = kout;
    }
    size_t linear = item.get_global_id(0);
    size_t scale_count = size_t(nrows) * k_scale_cols;
    if (k_scales && linear < scale_count)
      k_scales[linear] = *k_max > 0.0f ? *k_max / kVqFP8Max : 1.0f;
  }
};

template <typename T>
inline void launch_kvquant(
    sycl::queue& queue, const T* k, const T* v, uint8_t* k_out,
    uint8_t* v_out, float* k_scales, float* v_scales, float* k_max,
    float* v_max, int num_rows, int seq_len, int head_dim, int out_seq_len,
    size_t input_row_stride = 0, size_t input_token_stride = 0,
    bool token_major_order = false, int const* tile_dest = nullptr) {
  int nsplit = (seq_len + kVqSeqChunk - 1) / kVqSeqChunk;
  size_t ngroups = size_t(num_rows) * nsplit;
  sycl::nd_range<1> range(ngroups * kVqWgSize, kVqWgSize);
  size_t const max_count = size_t(num_rows) * head_dim;
  BsaKVQuantInit init{v_max, k_max, (max_count + 7) / 8};
  queue.submit([&](sycl::handler& h) {
    h.parallel_for<BsaKVQuantInit>(
        sycl::range<1>(((init.v_vectors + 255) / 256) * 256), init);
  });
  size_t hs = input_row_stride ? input_row_stride : size_t(seq_len) * head_dim;
  size_t ts = input_token_stride ? input_token_stride : size_t(head_dim);
  bool aligned = BsaVec<T, 8>::is_aligned(v, hs, ts) &&
                 (k == nullptr || BsaVec<T, 8>::is_aligned(k, hs, ts));
  auto submit_max = [&](auto aligned_input, auto token_major) {
    using Kernel = BsaKVQuantAbsMax<
        T, decltype(aligned_input)::value, decltype(token_major)::value>;
    Kernel k1{};
    k1.in = v; k1.k_in = k; k1.max_buf = v_max; k1.k_max = k_max;
    k1.seq_len = seq_len; k1.seq_chunk = kVqSeqChunk; k1.head_dim = head_dim;
    k1.nrows = num_rows; k1.nsplit = nsplit;
    k1.input_row_stride = hs; k1.input_token_stride = ts;
    deepklox::nd_launch<Kernel>(queue, range, k1);
  };
  sage_quant::dispatch_bools(submit_max, aligned, token_major_order);
  size_t channels = size_t(num_rows) * head_dim;
  BsaVQuantScales<T> finalize{v_max, v_scales, channels};
  deepklox::nd_launch<BsaVQuantScales<T>>(
      queue, sycl::nd_range<1>(((channels + 255) / 256) * 256, 256), finalize);
  auto submit_apply = [&](auto aligned_input, auto token_major) {
    using Kernel = BsaKVQuantApply<
        T, decltype(aligned_input)::value, decltype(token_major)::value>;
    Kernel k2{};
    k2.in = v; k2.k_in = k; k2.out = v_out; k2.k_out = k_out;
    k2.inverse = v_max; k2.k_max = k_max;
    k2.k_scales = k_scales; k2.k_scale_cols = (seq_len + 15) / 16;
    k2.seq_len = seq_len; k2.out_seq_len = out_seq_len;
    k2.seq_chunk = kVqSeqChunk; k2.head_dim = head_dim;
    k2.nrows = num_rows; k2.nsplit = nsplit;
    k2.input_row_stride = hs; k2.input_token_stride = ts;
    k2.tile_dest = tile_dest;
    deepklox::nd_launch<Kernel>(queue, range, k2);
  };
  sage_quant::dispatch_bools(submit_apply, aligned, token_major_order);
}

}  // namespace FLASH_NAMESPACE::bsa::sage_kv_quant

#endif  // BSA_SAGE_KV_QUANT_HPP
