// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// HyperConnection up projection, sigmoid gate and stream mix in one pass:
// block_input = mean_s(combined_s * rstd_s * (1 + w_s) * sigmoid(lora @
// Wu_s^T)). The gate never leaves registers; combined is read once, overlapped
// with the stream's GEMM.
#pragma once

#include <c10/xpu/XPUStream.h>

#include <cstdint>
#include <sycl/sycl.hpp>

#include "cute/numeric/integral_constant.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/numeric_types.h"
#include "cutlass/platform/platform.h"
#include "cutlass/subbyte_reference.h"
#include "cutlass/util/packed_stride.hpp"

// CuTE's Xe DPAS declarations require tensor/integer definitions first.
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"
#include "cute/util/xe_split_barrier.hpp"

#include "../../register_policy.h"

namespace hc_up_xe3 {

using namespace cute;
using bf16_t = cute::bfloat16_t;

struct Params {
  const bf16_t *lora;        // [rows, rank]
  const bf16_t *up_weight;   // [hc * hidden, rank]
  const bf16_t *combined;    // [rows, hc * hidden]
  const float *rstd;         // [rows, hc]
  const bf16_t *norm_weight; // [hc * hidden]
  bf16_t *out;               // [rows, hidden]
  int rows;
};

template <int Hidden, int HcCount, int Rank> class HcUpGateMixKernel {
public:
  using Params = hc_up_xe3::Params;

  static constexpr int Width = Hidden * HcCount;
  static constexpr int TileM = 256;
  static constexpr int TileN = 64;
  static constexpr int TileK = 32;
  static constexpr int SgM = 8;
  static constexpr int SgN = 1;
  static constexpr int PrefetchDist = 2;
  static constexpr int SubgroupSize = 16;
  static constexpr int NumThreads = SgM * SgN * SubgroupSize;
  static constexpr int GrfSize = 512;
  static constexpr int KTiles = Rank / TileK;
  static constexpr int NTiles = Hidden / TileN;
  static constexpr int SharedStorageSize = 0;

  static_assert(Rank % TileK == 0 && Hidden % TileN == 0);

  using WGTile = Shape<Int<TileM>, Int<TileN>, Int<TileK>>;
  using SGLayout =
      Layout<Shape<Int<SgM>, Int<SgN>, _1>, Stride<Int<SgN>, _1, _0>>;
  using MMA = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bf16_t>>,
                                      Layout<WGTile>, SGLayout>::TiledMMA;

  static_assert(size(MMA{}) == NumThreads);

  CUTLASS_DEVICE void operator()(const Params &p, char *) const {
    const int local_id = static_cast<int>(ThreadIdxY());
    const int n_block = static_cast<int>(BlockIdxX());
    const int64_t row0 = static_cast<int64_t>(BlockIdxY()) * TileM;
    // Surfaces cover this row tile only: block 2D heights stay within their
    // 24-bit field, and loads and stores clip at p.rows.
    const int rows =
        static_cast<int>(sycl::min(static_cast<int64_t>(TileM), p.rows - row0));
    const int n0 = n_block * TileN;

    auto a_tensor =
        make_tensor(p.lora + row0 * Rank, make_layout(make_shape(rows, Rank),
                                                      make_stride(Rank, _1{})));
    auto w_tensor =
        make_tensor(p.up_weight, make_layout(make_shape(Width, Rank),
                                             make_stride(Rank, _1{})));
    auto x_tensor = make_tensor(
        p.combined + row0 * Width,
        make_layout(make_shape(rows, Width), make_stride(Width, _1{})));
    auto o_tensor = make_tensor(
        p.out + row0 * Hidden,
        make_layout(make_shape(rows, Hidden), make_stride(Hidden, _1{})));

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor gA = local_tile(make_identity_tensor(a_tensor.shape()),
                           select<0, 2>(wg_tile), make_coord(0, _));
    Tensor gW = local_tile(make_identity_tensor(w_tensor.shape()),
                           select<1, 2>(wg_tile), make_coord(_, _));
    Tensor gX = local_tile(make_identity_tensor(x_tensor.shape()),
                           select<0, 1>(wg_tile), make_coord(0, _));
    Tensor gO = local_tile(make_identity_tensor(o_tensor.shape()),
                           select<0, 1>(wg_tile), make_coord(0, _));

    auto copy_a = make_block_2d_copy_A(mma, a_tensor);
    auto copy_w = make_block_2d_copy_B(mma, w_tensor);
    auto copy_x = make_block_2d_copy_C(mma, x_tensor);
    auto copy_o = make_block_2d_copy_D(mma, o_tensor);
    auto thr_copy_a = copy_a.get_slice(local_id);
    auto thr_copy_w = copy_w.get_slice(local_id);
    auto thr_copy_x = copy_x.get_slice(local_id);
    auto thr_copy_o = copy_o.get_slice(local_id);
    Tensor tAgA = thr_copy_a.partition_S(gA);
    Tensor tWgW = thr_copy_w.partition_S(gW);
    Tensor tXgX = thr_copy_x.partition_S(gX);
    Tensor tOgO = thr_copy_o.partition_D(gO);

    auto prefetch_a = make_block_2d_prefetch(copy_a);
    auto prefetch_w = make_block_2d_prefetch(copy_w);
    Tensor pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
    Tensor pWgW = prefetch_w.get_slice(local_id).partition_S(gW);

    auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto tWrW = thr_copy_w.partition_sg_fragment_D(gW(_, _, 0, 0));
    auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto tCrW = thr_mma.partition_sg_fragment_B(gW(_, _, 0, 0));

    Tensor acc = partition_fragment_C(mma, select<0, 1>(wg_tile));
    auto mixed = thr_mma.partition_sg_fragment_C(gO(_, _, 0));
    auto tXrX = thr_copy_x.partition_sg_fragment_D(gX(_, _, 0));
    auto tCrX = thr_mma.partition_sg_fragment_C(gX(_, _, 0));
    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO(_, _, 0));
    Tensor tCcC =
        thr_mma.partition_C(make_identity_tensor(select<0, 1>(wg_tile)));
    clear(mixed);

    // Global k-step t covers stream t / KTiles; the lora tiles repeat per
    // stream, the weight tiles move to the stream's rows of up_weight.
    constexpr int Steps = HcCount * KTiles;
    auto prefetch_step = [&](int t) {
      const int s = t / KTiles;
      const int k = t % KTiles;
      prefetch(prefetch_a, pAgA(_, _, _, k));
      prefetch(prefetch_w, pWgW(_, _, _, s * NTiles + n_block, k));
    };
    int prefetch_t = 0;
    for (; prefetch_t < PrefetchDist; ++prefetch_t) {
      prefetch_step(prefetch_t);
    }

    for (int s = 0; s < HcCount; ++s) {
      const int x_tile = s * NTiles + n_block;
      clear(acc);
      // The combined tile is only consumed after the K loop: load it now so
      // it streams in under the DPAS work.
      copy(copy_x, tXgX(_, _, _, x_tile), tXrX);
      for (int k = 0; k < KTiles; ++k, ++prefetch_t) {
        barrier_arrive(ScopeWorkgroup);
        copy(copy_a, tAgA(_, _, _, k), tArA);
        copy(copy_w, tWgW(_, _, _, s * NTiles + n_block, k), tWrW);
        if (prefetch_t < Steps) {
          prefetch_step(prefetch_t);
        }
        reorder(tArA, tCrA);
        reorder(tWrW, tCrW);
        gemm(mma, tCrA, tCrW, acc);
        barrier_wait(ScopeWorkgroup);
      }

      reorder(tXrX, tCrX);
      // C fragment modes: (atom value = row, M atom, N atom); the column only
      // depends on the lane and the N atom.
      // Scale by 1 / HcCount before accumulating so large finite streams do not
      // overflow fp32 before the mean.
      constexpr float inv_hc = 1.0f / static_cast<float>(HcCount);
      float scale[size<2>(acc)];
      CUTE_UNROLL
      for (int n = 0; n < size<2>(acc); ++n) {
        const int col =
            s * Hidden + n0 + static_cast<int>(get<1>(tCcC(0, 0, n)));
        scale[n] = (1.0f + static_cast<float>(p.norm_weight[col])) * inv_hc;
      }
      CUTE_UNROLL
      for (int m = 0; m < size<1>(acc); ++m) {
        CUTE_UNROLL
        for (int v = 0; v < size<0>(acc); ++v) {
          // Rows past p.rows are clipped by the store; clamp their reads.
          const int64_t row =
              sycl::min(row0 + static_cast<int64_t>(get<0>(tCcC(v, m, 0))),
                        static_cast<int64_t>(p.rows - 1));
          const float rstd = p.rstd[row * HcCount + s];
          CUTE_UNROLL
          for (int n = 0; n < size<2>(acc); ++n) {
            const float gate =
                sycl::native::recip(1.0f + sycl::native::exp(-acc(v, m, n)));
            // Multiply gate into combined (0 <= gate <= 1, cannot overflow)
            // before scaling by rstd * scale[n], keeping reassociation off.
            {
#pragma clang fp reassociate(off)
              const float xg = static_cast<float>(tCrX(v, m, n)) * gate;
              const float rs = rstd * scale[n];
              mixed(v, m, n) += xg * rs;
            }
          }
        }
      }
    }

    reorder(mixed, tOrO);
    copy(copy_o, tOrO, tOgO(_, _, _, n_block));
  }
};

template <class K> inline void launch(const Params &params) {
  const auto grid_y = static_cast<unsigned int>(
      (static_cast<int64_t>(params.rows) + K::TileM - 1) / K::TileM);
  const auto grid = compat::dim3(K::NTiles, grid_y, 1);
  const auto block = compat::dim3(1, K::NumThreads, 1);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using namespace compat::experimental;
  launch_policy policy{
      grid, block,
      launch_properties{
          sycl::ext::oneapi::experimental::work_group_scratch_size(
              K::SharedStorageSize)},
      kernel_properties{
          sycl::ext::oneapi::experimental::sub_group_size<K::SubgroupSize>,
          DEEPKLOX_GRF_PROP(K::GrfSize)}};
  compat::experimental::launch<cutlass::device_kernel<K>, K>(policy, queue,
                                                             params);
}

} // namespace hc_up_xe3
