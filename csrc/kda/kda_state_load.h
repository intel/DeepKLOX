/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cutlass/bfloat16.h>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstring>
#include <type_traits>

// 16-bit state is decoded as bf16, so it must be one of the bf16 types.
template <typename T>
inline constexpr bool kda_state_is_bf16_v =
    std::is_same_v<T, sycl::ext::oneapi::bfloat16> ||
    std::is_same_v<T, cutlass::bfloat16_t>;

template <int N>
using kda_state_u32v = uint32_t __attribute__((ext_vector_type(N)));

// 8 elements held as dwords (bf16 pairs pack element 2 e in the low half and
// 2 e + 1 in the high half) -> fp32. One shl / and per bf16 element.
template <typename T>
inline void kda_unpack_state8(const kda_state_u32v<2 * sizeof(T)>& data,
                              float (&dst)[8]) {
  static_assert(std::is_same_v<T, float> || kda_state_is_bf16_v<T>,
                "state must be float or bfloat16");
  if constexpr (std::is_same_v<T, float>) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      dst[e] = sycl::bit_cast<float>(data[e]);
    }
  } else {
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      dst[2 * e] = sycl::bit_cast<float>(uint32_t(data[e]) << 16);
      dst[2 * e + 1] = sycl::bit_cast<float>(uint32_t(data[e]) & 0xffff0000u);
    }
  }
}

// Loads one lane's 8 consecutive state elements (16-byte aligned) as float.
// Device: one .st.uc load (state rows are read once per kernel, so they
// stream through L1 and skip L2 allocation).
template <typename T>
inline void kda_load_state8(const T* src, float (&dst)[8]) {
  constexpr int kWords = 2 * sizeof(T);
  kda_state_u32v<kWords> data;
#if defined(__SYCL_DEVICE_ONLY__)
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  asm volatile("{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n}\n"
               : "=rw"(data)
               : "rw"(addr), "P"(kWords)
               : "memory");
#else
  std::memcpy(&data, src, 8 * sizeof(T));
#endif
  kda_unpack_state8<T>(data, dst);
}

// State store cache policy (each row is written once per token).
//   kUcUc: .uc.uc, bypass L1 and L2.
//   kUcWb: .uc.wb, skip L1, L2 write-back.
//   kStUc: .st.uc, L1 streaming, bypass L2.
enum class KdaStateStore { kUcUc, kUcWb, kStUc };

#if defined(__SYCL_DEVICE_ONLY__)
// One SIMD16 store of N dwords per lane at `addr` with the given policy.
template <KdaStateStore Store, int N>
inline void kda_store_state_words(uintptr_t addr,
                                  const kda_state_u32v<N> &data) {
#define KDA_STATE_STORE_ASM(CC)                                                \
  asm volatile("{\nlsc_store.ugm" CC                                           \
               " (M1, 16) flat[%1]:a64 %0:d32x%2 \n}\n" ::"rw"(data),          \
               "rw"(addr), "P"(N)                                              \
               : "memory")
  if constexpr (Store == KdaStateStore::kUcUc) {
    KDA_STATE_STORE_ASM(".uc.uc");
  } else if constexpr (Store == KdaStateStore::kStUc) {
    KDA_STATE_STORE_ASM(".st.uc");
  } else {
    KDA_STATE_STORE_ASM(".uc.wb");
  }
#undef KDA_STATE_STORE_ASM
}
#endif
