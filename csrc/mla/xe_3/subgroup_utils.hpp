/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../namespace_config.h"

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

namespace cute {

// Unordered subgroup SLM exchange. The split-D score exchange only consumes
// fragments elementwise, so the in-slot permutation is unobservable as long as
// the store and load use the same message width.
template <int VecDwords, class Engine, class Layout>
CUTE_HOST_DEVICE
void copy_block_r2s_unordered(Tensor<Engine, Layout> const& src, float* dst) {
  static_assert(sizeof_bits_v<typename Engine::value_type> == 32,
                "Only 32-bit data supported");
  static constexpr int N = size(Layout{});
  static_assert(N % VecDwords == 0,
                "fragment size must be a multiple of the message width");
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  static constexpr int SG = int(intel::sg_size);
  auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::oneapi::experimental::contiguous_memory,
      sycl::ext::oneapi::experimental::alignment<sizeof(uint32_t) * VecDwords>};
  CUTE_UNROLL
  for (int j = 0; j < N / VecDwords; ++j) {
    sycl::vec<uint32_t, VecDwords> v;
    CUTE_UNROLL
    for (int k = 0; k < VecDwords; ++k) {
      v[k] = sycl::bit_cast<uint32_t>(src(j * VecDwords + k));
    }
    sycl::ext::oneapi::experimental::group_store(
        sg, v, reinterpret_cast<uint32_t*>(dst) + static_cast<int>(j * VecDwords * SG), props);
  }
#else
  CUTE_INVALID_CONTROL_PATH("Trying to use SLM stores on non-Xe hardware");
#endif
}

template <int VecDwords, class Engine, class Layout>
CUTE_HOST_DEVICE
void copy_block_s2r_unordered(float const* src,
                              Tensor<Engine, Layout>& dst) {
  static_assert(sizeof_bits_v<typename Engine::value_type> == 32,
                "Only 32-bit data supported");
  static constexpr int N = size(Layout{});
  static_assert(N % VecDwords == 0,
                "fragment size must be a multiple of the message width");
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  static constexpr int SG = int(intel::sg_size);
  auto sg = sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_sub_group();
  auto props = sycl::ext::oneapi::experimental::properties{
      sycl::ext::oneapi::experimental::contiguous_memory,
      sycl::ext::oneapi::experimental::alignment<sizeof(uint32_t) * VecDwords>};
  CUTE_UNROLL
  for (int j = 0; j < N / VecDwords; ++j) {
    sycl::vec<uint32_t, VecDwords> v;
    sycl::ext::oneapi::experimental::group_load(
        sg, reinterpret_cast<uint32_t const*>(src) + static_cast<int>(j * VecDwords * SG), v,
        props);
    CUTE_UNROLL
    for (int k = 0; k < VecDwords; ++k) {
      dst(j * VecDwords + k) =
          sycl::bit_cast<typename Engine::value_type>(v[k]);
    }
  }
#else
  CUTE_INVALID_CONTROL_PATH("Trying to use SLM loads on non-Xe hardware");
#endif
}

} // namespace cute

namespace FLASH_NAMESPACE {

// Scratch tiles written by sparse MLA kernels are consumed immediately by
// block-2D loads. The source-level SYCL cache hint is dropped by the current
// XE3P compiler, so force the validated write-back policy in vISA.
template <int VEC32>
CUTLASS_DEVICE void sparse_mla_scratch_store_wb(
  uintptr_t addr,
  const cute::intel::vector_t<uint32_t, VEC32>& value) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  asm volatile(
    "{\n"
    "lsc_store.ugm.wb.wb.uc (M1, 16) flat[%1]:a64 %0:d32x%2 \n"
    "}\n"
    :: "rw"(value), "rw"(addr), "P"(VEC32));
#endif
}

// Returns a subgroup-uniform flag: nonzero iff any lane in the subgroup has
// lhs < rhs. The result can safely guard subgroup-wide rescale work without
// divergence.
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
CUTE_DEVICE
uint32_t subgroup_any_less(float const& lhs, float const& rhs) {
  uint32_t result = 0;
  asm (
    "{\n"
    ".decl OUT_UD v_type=G type=UD num_elts=16 alias=<%0,0>\n"
    ".decl LHS_F v_type=G type=F num_elts=16 alias=<%1,0>\n"
    ".decl RHS_F v_type=G type=F num_elts=16 alias=<%2,0>\n"
    ".decl ANY_LESS v_type=P num_elts=16\n"
    "cmp.lt (M1_NM, 16) ANY_LESS LHS_F(0,0)<1;1,0> RHS_F(0,0)<1;1,0>\n"
    "(ANY_LESS.any) sel (M1_NM, 16) OUT_UD(0,0)<1> 0x1:ud 0x0:ud\n"
    "}\n"
    : "=rw"(result)
    : "rw"(lhs), "rw"(rhs)
  );
  return result;
}
#else
CUTE_DEVICE
uint32_t subgroup_any_less(float const& /* lhs */, float const& /* rhs */) {
  CUTE_INVALID_CONTROL_PATH(
      "subgroup_any_less requires Intel Xe SYCL device target");
  return 0;
}
#endif

} // namespace FLASH_NAMESPACE
