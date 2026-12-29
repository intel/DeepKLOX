/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cstdint>

#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "cute/tensor.hpp"
#include "cutlass/bfloat16.h"
#include "cutlass/half.h"
#include "cutlass/gemm/collective/collective_mma_decl.hpp"
#include "cutlass/gemm/collective/xe_mma.hpp"

namespace deepklox::sageattn::hmt {

namespace syclex = sycl::ext::oneapi::experimental;

template <bool Subgroup = false, bool TokenMajor = false> struct GemmPolicy {
  static constexpr bool subgroup = Subgroup;
  static constexpr bool token_major = TokenMajor;
};

// Codec owns rounding, scale selection and byte encoding, not the GEMM.
// Payload is [H,S,D*bytes_per_group/32]; scales are [H,D/32,S].
template <class Codec>
struct PackedMxEpilogue {
  auto for_long_pair() const requires requires { typename Codec::LongPair; } {
    return PackedMxEpilogue<typename Codec::LongPair>{};
  }

  CUTLASS_DEVICE static void store(float const (&values)[32], uint8_t* payload,
                                   uint8_t* scales, int64_t head, int64_t row,
                                   int channel, int64_t padded, int dimension,
                                   int64_t) {
    Codec::encode(values,
                  payload + (head * padded + row) * (dimension / 32) *
                                Codec::bytes_per_group +
                      (channel / 32) * Codec::bytes_per_group,
                  scales + (head * (dimension / 32) + channel / 32) * padded + row);
  }
};

// Caller validates aligned strided inputs, matrix, map and disjoint outputs.
// Matrix is the explicit unnormalized [D,D] transform; normalization follows GEMM.
template <int Dimension, class Epilogue, class Policy = GemmPolicy<>,
          class Input = cutlass::bfloat16_t>
struct GemmHmt {
  static_assert(Dimension == 128);
  using Element = Input;
  using StrideA = cute::Stride<int64_t, cute::_1, cute::_0>;
  using StrideB = cute::Stride<cute::_1, int64_t, cute::_0>;
  static constexpr int rows = 16;
  static constexpr int threads = 64;
  using Tile = cute::Shape<cute::Int<rows>, cute::_128, cute::_32>;
  using Mma = typename cute::TiledMMAHelper<
      cute::MMA_Atom<cute::XE_DPAS_TT<8, float, Element>>, cute::Layout<Tile>,
      cute::Layout<cute::Shape<cute::_1, cute::_4, cute::_1>>>::TiledMMA;
  using Mainloop = cutlass::gemm::collective::CollectiveMma<
      cutlass::gemm::MainloopXeL1Staged<2, cutlass::gemm::KernelXe>, Tile,
      Element, StrideA, Element, StrideB, Mma, void, void, void, cute::identity,
      void, void, void, cute::identity>;
  Element const* __restrict q;
  Element const* __restrict k;
  Element const* __restrict matrix;
  int32_t const* __restrict head_map;
  uint8_t* __restrict q_payload;
  uint8_t* __restrict q_scales;
  uint8_t* __restrict k_payload;
  uint8_t* __restrict k_scales;
  int64_t sequence_q, sequence_k, padded_q, padded_k, heads;
  int64_t q_stride_s, q_stride_h, k_stride_s, k_stride_h;
  int64_t heads_k = -1;
  Epilogue epilogue{};

  auto get(syclex::properties_tag) const {
    if constexpr (Policy::subgroup) {
      return syclex::properties{syclex::sub_group_size<16>,
                                DEEPKLOX_GRF_PROP(128)};
    } else {
      return syclex::properties{
          syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(128),
          syclex::work_group_scratch_size(rows * 128 * sizeof(float))};
    }
  }

  [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<1> item) const {
    using namespace cute;
    using cute::get;
    int const tid = int(item.get_local_id(0));
    int64_t job = int64_t(item.get_group(0));
    int64_t const q_groups = heads * (padded_q / rows);
    bool const is_k = job >= q_groups;
    if (is_k) job -= q_groups;
    int64_t const padded = is_k ? padded_k : padded_q;
    int64_t const sequence = is_k ? sequence_k : sequence_q;
    int64_t row, slot;
    if constexpr (Policy::token_major) {
      int64_t const heads_kv = heads_k < 0 ? heads : heads_k;
      int64_t const slots = is_k ? heads_kv : heads;
      row = (job / slots) * rows;
      slot = job % slots;
    } else {
      row = (job % (padded / rows)) * rows;
      slot = job / (padded / rows);
    }
    int64_t const head = head_map ? head_map[slot] : slot;
    auto const* src = is_k ? k : q;
    int64_t const stride_s = is_k ? k_stride_s : q_stride_s;
    int64_t const stride_h = is_k ? k_stride_h : q_stride_h;
    auto* payload = is_k ? k_payload : q_payload;
    auto* scales = is_k ? k_scales : q_scales;

    Mma mma;
    auto acc = partition_fragment_C(mma, Shape<Int<rows>, _128>{});
    clear(acc);
    if (row < sequence) {
      int const valid = int(sycl::min(int64_t(rows), sequence - row));
      auto a =
          make_tensor(make_gmem_ptr(src + head * stride_h + row * stride_s),
                      make_layout(make_shape(valid, Dimension, 1),
                                  StrideA{stride_s, _1{}, _0{}}));
      auto b = make_tensor(make_gmem_ptr(matrix),
                           make_layout(make_shape(128, Dimension, 1),
                                       StrideB{_1{}, Dimension, _0{}}));
      typename Mainloop::Params params{a, b};
      auto ca = make_identity_tensor(make_shape(rows, Dimension, 1));
      auto cb = make_identity_tensor(make_shape(128, Dimension, 1));
      auto ga = local_tile(ca, select<0, 2>(Tile{}), make_coord(0, _, 0));
      auto gb = local_tile(cb, select<1, 2>(Tile{}), make_coord(0, _, 0));
      auto iter = make_coord_iterator(idx2crd(0, make_shape(Dimension)),
                                      make_shape(Dimension));
      Mainloop{}(acc, ga, gb, acc, iter, Dimension / 32, make_coord(0, 0, _, 0),
                 0, tid, params);
    }
    auto coords = mma.get_slice(tid).partition_C(
        make_identity_tensor(Shape<Int<rows>, _128>{}));
    constexpr float norm = 0x1.6a09e6p-4f;
    if constexpr (Policy::subgroup) {
      auto sg = item.get_sub_group();
      int const lane = int(sg.get_local_linear_id());
      float tile[2][16];
      CUTE_UNROLL
      for (int m = 0; m < 2; ++m) {
        CUTE_UNROLL
        for (int v = 0; v < 8; ++v) {
          int const r = int(get<0>(coords(v, m, 0)));
          CUTE_UNROLL
          for (int n = 0; n < 2; ++n) tile[n][r] = acc(v, m, n) * norm;
        }
      }
      CUTE_UNROLL
      for (int step = 0; step < 4; ++step) {
        int const bit = 1 << step;
        CUTE_UNROLL
        for (int r = 0; r < 16; ++r) {
          if ((r & bit) == 0) {
            CUTE_UNROLL
            for (int n = 0; n < 2; ++n) {
              float const low = sycl::select_from_group(sg, tile[n][r], lane ^ bit);
              float const high = sycl::select_from_group(sg, tile[n][r + bit], lane ^ bit);
              if (lane & bit) tile[n][r] = high;
              else tile[n][r + bit] = low;
            }
          }
        }
      }
      float values[32];
      CUTE_UNROLL
      for (int i = 0; i < 16; ++i) {
        values[i] = tile[0][i];
        values[i + 16] = tile[1][i];
      }
      epilogue.store(values, payload, scales, slot, row + lane,
                     int(get<1>(coords(0, 0, 0))) / 32 * 32, padded, Dimension,
                     sequence);
    } else {
      auto* shared = deepklox::scratch_ptr<float>();
      CUTE_UNROLL
      for (int m = 0; m < 2; ++m) {
        CUTE_UNROLL
        for (int v = 0; v < 8; ++v) {
          CUTE_UNROLL
          for (int n = 0; n < 2; ++n) {
            auto c = coords(v, m, n);
            shared[int(get<0>(c)) * 128 + int(get<1>(c))] = acc(v, m, n) * norm;
          }
        }
      }
      sycl::group_barrier(item.get_group());
      float values[32];
      CUTE_UNROLL
      for (int i = 0; i < 32; ++i)
        values[i] = shared[tid * 32 + i];
      epilogue.store(values, payload, scales, slot, row + tid / 4,
                     (tid % 4) * 32, padded, Dimension, sequence);
    }
  }
};

template <int Dimension, class Epilogue, class Policy, class Input>
void launch_gemm_hmt(sycl::queue& queue,
                     GemmHmt<Dimension, Epilogue, Policy, Input> const& kernel) {
  using Kernel = GemmHmt<Dimension, Epilogue, Policy, Input>;
  int64_t const heads_k = kernel.heads_k < 0 ? kernel.heads : kernel.heads_k;
  int64_t const groups = kernel.heads * (kernel.padded_q / Kernel::rows) +
                         heads_k * (kernel.padded_k / Kernel::rows);
  deepklox::nd_launch(queue, sycl::nd_range<1>(groups * Kernel::threads,
                                              Kernel::threads), kernel);
}

}  // namespace deepklox::sageattn::hmt
