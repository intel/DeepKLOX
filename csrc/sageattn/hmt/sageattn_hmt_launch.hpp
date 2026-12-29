/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <ATen/ATen.h>

#include <cstdlib>
#include <cstring>

#include "sageattn_hmt_gemm.hpp"

namespace deepklox::sageattn::hmt {

inline bool gemm_enabled() {
  static const bool enabled = [] {
    char const* backend = std::getenv("DEEPKLOX_HMT_BACKEND");
    TORCH_CHECK(backend == nullptr || std::strcmp(backend, "fwht") == 0 ||
                    std::strcmp(backend, "gemm") == 0,
                "DEEPKLOX_HMT_BACKEND must be 'fwht' or 'gemm'");
    return backend == nullptr || std::strcmp(backend, "gemm") == 0;
  }();
  return enabled;
}

template <class Element, int Dimension>
struct BuildHmtMatrix {
  Element* matrix;
  float const* signs;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int const index = int(item.get_global_linear_id());
    if (index >= Dimension * Dimension) return;
    int const row = index / Dimension;
    int const column = index % Dimension;
    float const value = (sycl::popcount(unsigned(row & column)) & 1) ? -1.f : 1.f;
    matrix[index] = Element(value * (signs ? signs[row] : 1.f));
  }
};

template <class Element, int Dimension = 128>
at::Tensor make_matrix(at::Tensor const& input, sycl::queue& queue,
                       float const* signs = nullptr) {
  auto matrix = at::empty({Dimension, Dimension}, input.options());
  deepklox::nd_launch(
      queue, sycl::nd_range<1>(Dimension * Dimension, 256),
      BuildHmtMatrix<Element, Dimension>{
          reinterpret_cast<Element*>(matrix.data_ptr()), signs});
  return matrix;
}

template <class Element, int Dimension>
struct StageHmtInput {
  Element const* source;
  Element* destination;
  int64_t sequence, stride_s, stride_h, elements;

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(128)};
  }

  void operator()(sycl::nd_item<1> item) const {
    int64_t const index = item.get_global_linear_id();
    if (index >= elements) return;
    int64_t const row = index / Dimension;
    int64_t const head = row / sequence;
    destination[index] =
        source[head * stride_h + (row % sequence) * stride_s + index % Dimension];
  }
};

template <class Epilogue, class Element = cutlass::bfloat16_t, int Dimension = 128,
          class NhdPairPolicy = GemmPolicy<>>
void launch_pair(sycl::queue& queue, Element const* q, Element const* k,
                  at::Tensor const& matrix, uint8_t* q_payload,
                  uint8_t* q_scales, uint8_t* k_payload, uint8_t* k_scales,
                  int64_t sequence_q, int64_t sequence_k, int64_t padded_q,
                  int64_t padded_k, int64_t heads_q, int64_t heads_k,
                  int64_t q_stride_s, int64_t q_stride_h, int64_t k_stride_s,
                  int64_t k_stride_h, int32_t const* head_map = nullptr,
                  int64_t source_heads_q = -1, int64_t source_heads_k = -1,
                  Epilogue epilogue = {}) {
  auto stage_if_needed = [&](Element const*& source, int64_t sequence,
                             int64_t heads, int64_t source_heads,
                             int64_t& stride_s, int64_t& stride_h) {
    at::Tensor staging;
    if (reinterpret_cast<uintptr_t>(source) % 64 == 0 && stride_h > 0 &&
        stride_h % 32 == 0 && stride_s >= Dimension && stride_s % 8 == 0 &&
        stride_s <= (1 << 23))
      return staging;
    TORCH_CHECK(!head_map || source_heads > 0,
                "GEMM HMT requires source head count for mapped staging");
    int64_t const physical_heads = head_map ? source_heads : heads;
    staging = at::empty({physical_heads, sequence, Dimension}, matrix.options());
    int64_t const elements = staging.numel();
    deepklox::nd_launch_1d<StageHmtInput<Element, Dimension>>(
        queue, elements,
        StageHmtInput<Element, Dimension>{
            source, reinterpret_cast<Element*>(staging.data_ptr()), sequence,
            stride_s, stride_h, elements});
    source = reinterpret_cast<Element const*>(staging.data_ptr());
    stride_s = Dimension;
    stride_h = sequence * Dimension;
    return staging;
  };
  auto q_staging = stage_if_needed(q, sequence_q, heads_q, source_heads_q,
                                   q_stride_s, q_stride_h);
  at::Tensor k_staging;
  if (heads_k > 0) {
    k_staging = stage_if_needed(k, sequence_k, heads_k, source_heads_k,
                                k_stride_s, k_stride_h);
  } else {
    k = q;
    k_stride_s = q_stride_s;
    k_stride_h = q_stride_h;
  }
  auto launch = [&](auto policy, auto output) {
    using Kernel = GemmHmt<Dimension, decltype(output), decltype(policy), Element>;
    Kernel kernel{q, k, reinterpret_cast<Element const*>(matrix.data_ptr()),
                  head_map, q_payload, q_scales, k_payload, k_scales,
                  sequence_q, sequence_k, padded_q, padded_k, heads_q,
                  q_stride_s, q_stride_h, k_stride_s, k_stride_h};
    kernel.heads_k = heads_k;
    kernel.epilogue = output;
    launch_gemm_hmt(queue, kernel);
  };
  const bool dense_pair = !head_map && heads_q > 1 && heads_k > 1;
  const bool nhd_pair = q_stride_s > q_stride_h && k_stride_s > k_stride_h;
  if constexpr (Dimension == 128 && requires { epilogue.for_long_pair(); }) {
    if (dense_pair && (padded_q >= 65536 || padded_k >= 65536)) {
      if (nhd_pair) {
        launch(GemmPolicy<false, true>{}, epilogue.for_long_pair());
      } else {
        // Avoid traversing wide head pitches in consecutive workgroups.
        launch(GemmPolicy<true>{}, epilogue.for_long_pair());
      }
      return;
    }
  }
  if (dense_pair && sequence_q >= 65536 && sequence_k >= 65536) {
    using Policy = GemmPolicy<false, true>;
    launch(Policy{}, epilogue);
  } else if (dense_pair && nhd_pair) {
    launch(NhdPairPolicy{}, epilogue);
  } else {
    launch(GemmPolicy<>{}, epilogue);
  }
}

}  // namespace deepklox::sageattn::hmt
