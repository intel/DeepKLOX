/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// BF16 conv3d forward, channels-last (NDHWC), stride 1, as an implicit GEMM
// with the spatial zero padding done by the loads.
//
//   y[d,h,w,co] = bias[co] + r[d,h,w,co] + sum_{kd,kh,kw,ci} xin[d+kd, h+kh-P,
//   w+kw-P, ci] * W[co, ci, kd, kh, kw]
//
// xin = [Z zero frames | xp (Tp frames) | x] along time, [D+KD-1, Hin, Win,
// Cin]; P is 0 or 1; y and the optional residual r are [D, H, W, Cout] with H =
// Hin+2P-2 and W = Win+2P-2; bias is fp32 or absent. One rounding to bf16.
//
// A sub-group tile is SGM consecutive output pixels of one output row. For tap
// (kd,kh,kw) its A block is rows w0+kw-P.. of the input row (d+kd, h+kh-P),
// loaded as a block-2D surface of one input row (Win x Cin), so pixels left and
// right of the row read as zeros. Input rows above or below the frame are
// loaded at an offset past the surface, which also reads zeros.
//
// K order: 32-channel chunk outer, taps inner, so a chunk's input rows are
// reused from L1 across the taps. Work-group: 8 x NS sub-groups, each SGM
// pixels x NT output channels; the grid covers ceil(Cout / (NS*NT)) column
// blocks; weight columns >= Cout are zero and not stored. Frame index is the
// fastest grid dimension, then the column block, so the work-groups of one
// spatial tile run together and share their input in L2.
#pragma once

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "conv3d/conv3d_instances.h"
#include "register_policy.h"
#include <cstdint>

namespace deepklox::conv3d_cl {

using namespace cute;
using bf16 = cute::bfloat16_t;

struct Geo {
  int D, H, W, Hin, Win, P, Cin, Cout, nc, tpr, tiles_per_frame, nb;
  int Z, Tp;        // zero front frames, frames taken from xp
  int64_t xp_off;   // xp - x in elements (frames of xp are addressed from x)
  bool block_store; // the output row pitch allows block-2D stores and loads
};

template <int NT, int NS, int SGM> struct Cfg {
  using WGTile = Shape<Int<8 * SGM>, Int<NS * NT>, _32>;
  using SG = Layout<Shape<_8, Int<NS>, _1>, Stride<Int<NS>, _1, _0>>;
  using MMA = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bf16>>,
                                      Layout<WGTile>, SG>::TiledMMA;
};

template <int NT, int NS, int KD, int SGM, bool PFA, bool RES, class BTensor,
          class TiledMMA>
CUTE_DEVICE void
conv3d_cl_device(const bf16 *__restrict__ x, BTensor const &B,
                 bf16 *__restrict__ y, const float *__restrict__ bias,
                 const bf16 *__restrict__ r, TiledMMA const &mma, Geo g) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  const int wg = int(item.get_group(0)), local_id = int(item.get_local_id(0));
  const int f = wg % g.D, rest = wg / g.D, nb = rest % g.nb, j = rest / g.nb;
  const int sg = local_id / 16, sgm = sg / NS, nc = g.nc;
  const int tile = j * 8 + sgm; // sub-group tile index inside the frame
  const int h = tile / g.tpr, w0 = (tile - h * g.tpr) * SGM;
  const bool live = h < g.H;

  auto lay_a = make_layout(make_shape(g.Win, g.Cin), make_stride(g.Cin, _1{}));
  Tensor cA = make_identity_tensor(lay_a.shape()); // (Win, Cin)
  Tensor cB = make_identity_tensor(B.shape());     // (Cout, K)
  auto wg_tile = mma.tile_mnk();

  // Input row of tap row (kd, kh): its pointer and the A row coordinate of the
  // work-group tile that puts this sub-group's rows at w0-P; rows outside the
  // frame and the zero front frames use a coordinate past the surface. Computed
  // where used (no per-tap arrays: the kd loop may stay rolled, and a
  // runtime-indexed array goes to memory).
  struct Row {
    const bf16 *p;
    int y;
  };
  const int64_t plane = int64_t(g.Hin) * g.Win * g.Cin,
                row_elems = int64_t(g.Win) * g.Cin;
  auto row = [=](int kd, int kh) {
    const int hi = h + kh - g.P, fi = f + kd - g.Z; // frame of [xp | x]
    const bool ok = live && hi >= 0 && hi < g.Hin && fi >= 0;
    const int64_t off =
        (fi < g.Tp ? g.xp_off : -g.Tp * plane) + fi * plane + hi * row_elems;
    return Row{x + (ok ? off : 0),
               (ok ? w0 - g.P : g.Win + 8 * SGM) - sgm * SGM};
  };
  auto copy_a_at = [&](Row r) {
    return make_block_2d_copy_A(mma, make_tensor(make_gmem_ptr(r.p), lay_a));
  };
  auto gA_at = [&](int ycoord) {
    return local_tile(domain_offset(make_coord(ycoord, 0), cA),
                      select<0, 2>(wg_tile), make_coord(0, _));
  };

  const Row row00 = row(0, 0);
  auto copy_a0 = copy_a_at(row00);
  auto copy_b = make_block_2d_copy_B(mma, B);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a0 = copy_a0.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_pf_b = prefetch_b.get_slice(local_id);

  Tensor gA0 = gA_at(0);
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(nb, _));

  auto tCrA = thr_mma.partition_sg_fragment_A(gA0(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tArA = thr_copy_a0.partition_sg_fragment_D(gA0(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tBgB = thr_copy_b.partition_S(gB);
  Tensor pBgB = thr_pf_b.partition_S(gB);
  Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));

  auto prefetch_a_tap = [&](Row r, int kw, int c) {
    auto pa = make_block_2d_prefetch(copy_a_at(r));
    prefetch(pa,
             pa.get_slice(local_id).partition_S(gA_at(r.y + kw))(_, _, _, c));
  };

  clear(tCrC);
  // The L1 prefetch runs 3 steps ahead: the same kw one kh row later. Warm-up:
  // taps (0,0,0..2) of chunk 0.
  CUTE_UNROLL
  for (int kw = 0; kw < 3; ++kw) {
    if constexpr (PFA)
      prefetch_a_tap(row00, kw, 0);
    prefetch(prefetch_b, pBgB(_, _, _, kw * nc));
  }
  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  for (int c = 0; c < nc; ++c) {
    CUTE_UNROLL
    for (int kd = 0; kd < KD; ++kd) {
      const Row rows[4] = {row(kd, 0), row(kd, 1), row(kd, 2),
                           kd + 1 < KD ? row(kd + 1, 0) : row00};
      CUTE_UNROLL
      for (int kh = 0; kh < 3; ++kh) {
        const Row r = rows[kh];
        auto copy_a = copy_a_at(r);
        auto thr_copy_a = copy_a.get_slice(local_id);
        CUTE_UNROLL
        for (int kw = 0; kw < 3; ++kw) {
          const int t = kd * 9 + kh * 3 + kw;
          barrier_arrive(barrier_scope);
          copy(copy_a, thr_copy_a.partition_S(gA_at(r.y + kw))(_, _, _, c),
               tArA);
          copy(copy_b, tBgB(_, _, _, t * nc + c), tBrB);
          // Next tap with the same kw: (kd, kh+1), else (kd+1, 0), else chunk
          // c+1 at (0, 0). The prefetch past the last chunk reads outside the
          // tensors, which block-2D prefetches ignore.
          const bool last_row = (kh == 2), last_plane = (kd == KD - 1);
          const int tp = (last_row && last_plane) ? kw : t + 3;
          const int cp = (last_row && last_plane) ? c + 1 : c;
          if constexpr (PFA)
            prefetch_a_tap(rows[kh + 1], kw, cp);
          prefetch(prefetch_b, pBgB(_, _, _, tp * nc + cp));
          reorder(tArA, tCrA);
          reorder(tBrB, tCrB);
          gemm(mma, tCrA, tCrB, tCrC);
          barrier_wait(barrier_scope);
        }
      }
    }
  }

  // Epilogue, per sub-group tile (SGM pixels of one output row x NT columns): +
  // bias + residual, one rounding to bf16, then a block-2D store when all SGM
  // pixels are inside the row, else masked stores of the valid ones. A
  // one-sub-group MMA of the same tile gives this thread's fragment layout and
  // its in-tile coordinates.
  if (!live)
    return;
  using SgMMA = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bf16>>,
                                        Layout<Shape<Int<SGM>, Int<NT>, _32>>,
                                        Layout<Shape<_1, _1, _1>>>::TiledMMA;
  SgMMA sg_mma{};
  auto thr_sg = sg_mma.get_slice(local_id % 16);
  Tensor tL = thr_sg.partition_C(make_identity_tensor(
      Shape<Int<SGM>, Int<NT>>{})); // (m, n) inside the tile
  static_assert(decltype(size(tL))::value == decltype(size(tCrC))::value);
  const int col0 = nb * (NS * NT) + (sg % NS) * NT;

  const int64_t row_off =
      (int64_t(f) * g.H + h) * g.W * g.Cout; // output row (f, h)
  bf16 *yrow = y + row_off;
  const bool full = g.block_store && w0 + SGM <= g.W;
  auto row_layout =
      make_layout(make_shape(g.W, g.Cout), make_stride(g.Cout, _1{}));
  Tensor gT =
      local_tile(domain_offset(make_coord(w0, col0),
                               make_identity_tensor(row_layout.shape())),
                 Shape<Int<SGM>, Int<NT>>{}, make_coord(0, 0));
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC); ++i) {
    const int n = col0 + get<1>(tL(i));
    if (bias && n < g.Cout)
      tCrC(i) += bias[n];
  }
  if constexpr (RES) {
    const bf16 *rrow = r + row_off;
    if (full) {
      auto copy_r = make_block_2d_copy_C(
          sg_mma, make_tensor(make_gmem_ptr(rrow), row_layout));
      auto thr_r = copy_r.get_slice(local_id % 16);
      auto r_ld = thr_r.partition_sg_fragment_D(gT);
      copy(copy_r, thr_r.partition_S(gT), r_ld);
      auto r_c = thr_sg.partition_sg_fragment_C(
          gT); // residual in the accumulator layout (fp32)
      reorder(r_ld, r_c);
      CUTE_UNROLL
      for (int i = 0; i < size(tCrC); ++i)
        tCrC(i) += r_c(i);
    } else {
      CUTE_UNROLL
      for (int i = 0; i < size(tCrC); ++i) {
        const int m = get<0>(tL(i)), n = col0 + get<1>(tL(i));
        if (w0 + m < g.W && n < g.Cout)
          tCrC(i) += float(rrow[int64_t(w0 + m) * g.Cout + n]);
      }
    }
  }
  auto frag = make_fragment_like<bf16>(tCrC);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC); ++i)
    frag(i) = bf16(tCrC(i));
  if (full) {
    auto copy_y = make_block_2d_copy_D(
        sg_mma, make_tensor(make_gmem_ptr(yrow), row_layout));
    copy(copy_y, frag, thr_sg.partition_C(gT));
  } else {
    CUTE_UNROLL
    for (int i = 0; i < size(frag); ++i) {
      const int m = get<0>(tL(i)), n = col0 + get<1>(tL(i));
      if (w0 + m < g.W && n < g.Cout)
        yrow[int64_t(w0 + m) * g.Cout + n] = frag(i);
    }
  }
}

template <int NT, int NS, int KD, int SGM, bool PFA, bool RES>
class Conv3dClKernel;

// Input frames [Z zeros | xp: Tp frames | x], D+KD-1 in all, each [Hin, Win,
// Cin] bf16; w: [KD*9*Cin, ldw] bf16 (K = tap*Cin + ci, tap = kd*9 + kh*3 +
// kw), ldw >= Cout with zero columns past Cout, ldw % 8 == 0 and ldw >= 32; y
// and r (residual, or nullptr): [D, H, W, Cout] bf16 with H = Hin+2P-2, W =
// Win+2P-2; bias: [Cout] fp32 or nullptr.
template <int NT, int NS, int KD, int SGM, bool PFA>
void launch(sycl::queue &q, const Args &a) {
  using C = Cfg<NT, NS, SGM>;
  typename C::MMA mma{};
  Geo g;
  g.D = a.D;
  g.Hin = a.Hin;
  g.Win = a.Win;
  g.P = a.P;
  g.H = a.Hin + 2 * a.P - 2;
  g.W = a.Win + 2 * a.P - 2;
  g.Cin = a.Cin;
  g.Cout = a.Cout;
  g.nc = a.Cin / 32;
  g.Z = a.Z;
  g.Tp = a.Tp;
  // Both are bf16 tensors in one device address space; the offset is in whole
  // elements.
  g.xp_off = a.xp ? (reinterpret_cast<intptr_t>(a.xp) -
                     reinterpret_cast<intptr_t>(a.x)) /
                        intptr_t(sizeof(bf16))
                  : 0;
  g.nb = (a.Cout + NS * NT - 1) / (NS * NT);
  g.block_store = a.Cout % 8 == 0 && a.Cout >= 32;
  g.tpr = (g.W + SGM - 1) / SGM; // sub-group tiles per output row
  g.tiles_per_frame =
      (g.H * g.tpr + 7) / 8; // work-groups per frame and column block
  const int K = KD * 9 * a.Cin;
  auto B =
      make_tensor(make_gmem_ptr(a.w),
                  make_layout(make_shape(a.ldw, K), make_stride(_1{}, a.ldw)));
  namespace syclex = sycl::ext::oneapi::experimental;
  syclex::properties props{syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  const size_t ls = size_t(size(mma)),
               nwg = size_t(a.D) * g.nb * g.tiles_per_frame;
  const bf16 *x = a.x, *r = a.r;
  const float *bias = a.bias;
  bf16 *y = a.y;
  const sycl::nd_range<1> nd(sycl::range<1>(nwg * ls), sycl::range<1>(ls));
  if (r)
    q.parallel_for<Conv3dClKernel<NT, NS, KD, SGM, PFA, true>>(
        nd, props, [=](auto) {
          conv3d_cl_device<NT, NS, KD, SGM, PFA, true>(x, B, y, bias, r, mma,
                                                       g);
        });
  else
    q.parallel_for<Conv3dClKernel<NT, NS, KD, SGM, PFA, false>>(
        nd, props, [=](auto) {
          conv3d_cl_device<NT, NS, KD, SGM, PFA, false>(x, B, y, bias, r, mma,
                                                        g);
        });
}

} // namespace deepklox::conv3d_cl
