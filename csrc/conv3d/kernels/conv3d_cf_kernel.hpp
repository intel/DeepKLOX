/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// BF16 conv3d forward, channels-first (NCDHW), stride 1, spatial zero padding
// done by the loads.
//
//   y[co,d,h,w] = bias[co] + sum_{cb,kd,kh,kw,ci} W[co, 16cb+ci, kd, kh, kw] *
//   xin[16cb+ci, d+kd, h+kh-P, w+kw-P]
//
// xin = [Z zero frames | xp (Tp frames) | x] along time, each [Cin, T, Hin,
// Win]; y is [Cout, D, H, W] with H = Hin+2P-2, W = Win+2P-2. Summation order:
// 16-channel block cb outer, then kd, kh, kw, then the 16 channels of the block
// inside one DPAS step; one fp32 accumulator per output, + bias, one rounding
// to bf16.
//
// GEMM: M = output channels (A = packed weights [Cout, K], K = ((cb*KD + kd)*3
// + kh)*3 + kw)*16 + ci), N = SGN consecutive output pixels of one output row
// per sub-group; a work-group's 8 sub-groups take 8 consecutive output rows.
// The B block of a tap is 16 channel rows x SGN pixels of one input row, from a
// block-2D surface whose rows are the channels of that input row (pitch = one
// channel plane), so pixels left and right of the row read as zeros. VNNI block
// loads need an even start pixel, so each input row is loaded once with two
// plain 16-channel x 32-pixel loads at even pixels e and e + 16, and every kw
// tap builds its B operand from them (vnni_tap: 32 register moves, any shift
// 0..3). Input rows above or below the frame and zero frames load at a
// coordinate past the surface. Consecutive taps of one accumulator issue as
// back-to-back DPAS pairs (also across kd bodies), which keeps the summation
// order. The output tile is stored through a surface whose rows are the output
// channels of one output row; channels >= Cout and pixels >= W fall outside it.
#pragma once

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include "conv3d/conv3d_instances.h"
#include "conv3d/kernels/conv3d_cf_vnni.hpp"
#include "register_policy.h"

namespace deepklox::conv3d_cf {

using namespace cute;
using bf16 = cute::bfloat16_t;

struct Geo {
  int D, H, W, Hin, Win, P, Cin, Cout, ncb, tpr, tiles_per_frame, nb, Z, Tp;
  CfStrides st;
  int64_t xp_off; // xp - x in elements
};

// MMA over K = 16 (one tap) and K = 32 (two consecutive taps: their two DPAS
// per accumulator issue back to back, which pairs them on the XMX while keeping
// the summation order).
template <int MT, int SGN, int KT> struct Cfg {
  using WGTile = Shape<Int<MT>, Int<8 * SGN>, Int<KT>>;
  using SG = Layout<Shape<_1, _8, _1>, Stride<_0, _1, _0>>;
  using MMA = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bf16>>,
                                      Layout<WGTile>, SG>::TiledMMA;
};

// A block-2D surface over bf16 data at p: base rounded down to 64 bytes, the
// remainder becomes a column shift.
struct Surf {
  const bf16 *base;
  int shift;
};
CUTE_HOST_DEVICE Surf align64(const bf16 *p) {
  const intptr_t a = reinterpret_cast<intptr_t>(p);
  const intptr_t b = a & ~intptr_t(63);
  return Surf{reinterpret_cast<const bf16 *>(b),
              int((a - b) / intptr_t(sizeof(bf16)))};
}

template <int MT, int SGN, int KD, bool ODD, class ATensor, class TiledMMA,
          class TiledMMA2>
CUTE_DEVICE void
conv3d_cf_device(const bf16 *__restrict__ x, ATensor const &A,
                 bf16 *__restrict__ y, const float *__restrict__ bias,
                 TiledMMA const &mma, TiledMMA2 const &mma2, Geo g) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<1>();
  const int wg = int(item.get_group(0)), local_id = int(item.get_local_id(0));
  const int f = wg % g.D, rest = wg / g.D, mb = rest % g.nb, j = rest / g.nb;
  const int sg = local_id / 16;
  // The 8 sub-groups take 8 consecutive output rows of one 32-pixel column, so
  // they share input rows in L1.
  const int rb = j / g.tpr, h = rb * 8 + sg, w0 = (j - rb * g.tpr) * SGN;
  const bool live = h < g.H;
  auto wg_tile = mma.tile_mnk();

  // Input row (kd, kh): surface over channel rows of that input row, and the
  // column of this sub-group's first tap pixel w0-P (+ the alignment shift);
  // invalid rows use a column past the surface.
  struct Row {
    const bf16 *p;
    int64_t pitch;
    int width, y;
  };
  const int64_t row_elems = g.Win;
  auto row = [=](int kd, int kh) {
    const int hi = h + kh - g.P, fi = f + kd - g.Z; // frame of [xp | x]
    const bool ok = live && hi >= 0 && hi < g.Hin && fi >= 0;
    const bool prev = fi < g.Tp;
    const int64_t off = prev ? g.xp_off + (fi * g.st.xp_fs + hi * row_elems)
                             : ((fi - g.Tp) * g.st.x_fs + hi * row_elems);
    const Surf s = align64(x + (ok ? off : 0));
    const int width = g.Win + s.shift;
    return Row{s.base, prev ? g.st.xp_cs : g.st.x_cs, width,
               ok ? s.shift + w0 - g.P : width + 8 * SGN};
  };

  // The weight prefetch uses a cute copy; loads and DPAS are issued per
  // register (conv3d_cf_vnni.hpp).
  Tensor cA = make_identity_tensor(A.shape()); // (Cout, K)
  auto gA_at = [&](auto const &m, int k) {
    return local_tile(domain_offset(make_coord(0, 16 * k), cA),
                      select<0, 2>(m.tile_mnk()), make_coord(mb, 0));
  };
  auto prefetch_a2 = make_block_2d_prefetch(make_block_2d_copy_A(mma2, A));
  auto thr_pf_a2 = prefetch_a2.get_slice(local_id);
  auto seg_start = [](Row r) {
    const int c1 = r.y + 1;
    return c1 - 2 + (c1 & 1);
  };

  constexpr int NM = MT / 8, NA = MT / 32; // 8-row DPAS atoms, 32-row A loads
  static_assert(SGN == 32 && MT % 32 == 0);
  const int K = g.ncb * KD * 9 * 16;
  f32x8 acc[NM][2];
  CUTE_UNROLL
  for (int m = 0; m < NM; ++m)
    acc[m][0] = acc[m][1] = 0.f;
  u16x32 pr[2][2]; // input row segments (plain loads at e, e + 16),
                   // double-buffered: next row loads one tap early
  b8 bt[2][2];     // B operands of two taps (slot) x two 16-pixel halves
  u16x64 at[NA];   // A of a tap pair: per 32 output channels, the two taps'
                   // 16 channels (one 2-block load)
#ifdef __SYCL_DEVICE_ONLY__
  int *pa = __builtin_IB_subgroup_createBlock2DAddressPayload(
      reinterpret_cast<long>(&A(0, 0)), K * 2 - 1, g.Cout - 1, K * 2 - 1, 0, 0,
      16, 32, 2);
#endif
  // K steps k, k + 1 (a tap pair): full 64-byte weight rows, as two 16-channel
  // blocks.
  auto load_a_pair = [&](int k) {
#ifdef __SYCL_DEVICE_ONLY__
    CUTE_UNROLL
    for (int i = 0; i < NA; ++i) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pa, 16 * k);
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pa,
                                                           mb * MT + 32 * i);
      cute::XE_LOAD_2D<16, 32, 32, 16>::copy(
          pa, reinterpret_cast<uint16_t *>(&at[i]));
    }
#endif
  };
  auto load_row = [&](Row r, int cb, auto buf) {
    constexpr int bi = decltype(buf)::value;
    const int e = seg_start(r);
#ifdef __SYCL_DEVICE_ONLY__
    int *pl = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(r.p), r.width * 2 - 1, g.Cin - 1,
        int(r.pitch * 2 - 1), e, cb * 16, 32, 16, 1);
    cute::XE_LOAD_2D<16, 16, 32>::copy(
        pl, reinterpret_cast<uint16_t *>(&pr[bi][0]));
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pl, e + 16);
    cute::XE_LOAD_2D<16, 16, 32>::copy(
        pl, reinterpret_cast<uint16_t *>(&pr[bi][1]));
#endif
  };
  // Tap kw of the current row starts at pixel 1 + kw - ODD of the segment (ODD:
  // the tap kw = 1 column is odd; the same for every row, see launch).
  auto build = [&](auto slot, int kw, auto buf) {
    constexpr int sl = decltype(slot)::value, bi = decltype(buf)::value;
    const u16x32 &p0 = pr[bi][0], &p1 = pr[bi][1];
    if constexpr (ODD) {
      if (kw == 0)
        vnni_tap<0>(p0, p1, bt[sl][0], bt[sl][1]);
      else if (kw == 1)
        vnni_tap<1>(p0, p1, bt[sl][0], bt[sl][1]);
      else
        vnni_tap<2>(p0, p1, bt[sl][0], bt[sl][1]);
    } else {
      if (kw == 0)
        vnni_tap<1>(p0, p1, bt[sl][0], bt[sl][1]);
      else if (kw == 1)
        vnni_tap<2>(p0, p1, bt[sl][0], bt[sl][1]);
      else
        vnni_tap<3>(p0, p1, bt[sl][0], bt[sl][1]);
    }
  };
  // Both taps into each accumulator back to back (slot 0 = the earlier K step):
  // a paired XMX issue.
  auto mma_pair = [&]() {
    cute::for_each(make_int_sequence<NM>{}, [&](auto mc) {
      constexpr int m = decltype(mc)::value;
      CUTE_UNROLL
      for (int n = 0; n < 2; ++n) {
        Mma::fma(acc[m][n], a_rows<0, m % 4>(at[m / 4]), bt[0][n], acc[m][n]);
        Mma::fma(acc[m][n], a_rows<1, m % 4>(at[m / 4]), bt[1][n], acc[m][n]);
      }
    });
  };
  auto mma_single = [&]() {
    cute::for_each(make_int_sequence<NM>{}, [&](auto mc) {
      constexpr int m = decltype(mc)::value;
      CUTE_UNROLL
      for (int n = 0; n < 2; ++n)
        Mma::fma(acc[m][n], a_rows<0, m % 4>(at[m / 4]), bt[0][n], acc[m][n]);
    });
  };

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  // One kd body (9 taps) of block cb; K step of tap t = 9 q + t with q = cb*KD
  // + kd. Taps alternate between the two slots; with phase 1 the body starts on
  // slot 1, pairing its tap 0 with tap 8 of the previous body.
  auto body = [&](int q, auto phase) {
    constexpr int ph = decltype(phase)::value;
    const int cb = q / KD, kd = q - cb * KD;
    const Row rows[4] = {row(kd, 0), row(kd, 1), row(kd, 2),
                         kd + 1 < KD ? row(kd + 1, 0) : row(0, 0)};
    cute::for_each(make_int_sequence<9>{}, [&](auto tc) {
      constexpr int t = decltype(tc)::value, kh = t / 3, kw = t % 3,
                    sl = (t + ph) % 2;
      constexpr int bi =
          (3 * ph + kh) % 2; // row buffer; rows alternate across the two bodies
      const int cb_next = (kh == 2 && kd == KD - 1) ? cb + 1 : cb;
      if constexpr (sl == 0)
        barrier_arrive(barrier_scope);
      if constexpr (kw == 1)
        load_row(rows[kh + 1], cb_next, Int<1 - bi>{});
      if constexpr (sl == 0)
        prefetch(prefetch_a2,
                 thr_pf_a2.partition_S(gA_at(mma2, 9 * q + t + 2)));
      build(Int<sl>{}, kw, Int<bi>{});
      if constexpr (sl == 1) {
        load_a_pair(9 * q + t - 1);
        mma_pair();
        barrier_wait(barrier_scope);
      }
    });
  };
  load_row(row(0, 0), 0, Int<0>{});
  prefetch(prefetch_a2, thr_pf_a2.partition_S(gA_at(mma2, 0)));
  const int nq = g.ncb * KD;
  for (int q = 0; q + 1 < nq; q += 2) {
    body(q, Int<0>{});
    body(q + 1, Int<1>{});
  }
  if (nq % 2) {
    body(nq - 1, Int<0>{});
    load_a_pair(9 * nq - 1); // the second block lies past K and loads zeros
    mma_single();
    barrier_wait(barrier_scope);
  }

  // Accumulators into the C fragment of the epilogue: element r + 8 m + 8 NM n
  // = row r of atom (m, n).
  Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
  CUTE_UNROLL
  for (int m = 0; m < NM; ++m)
    CUTE_UNROLL
  for (int n = 0; n < 2; ++n)
    CUTE_UNROLL
  for (int r = 0; r < 8; ++r)
    tCrC(r + 8 * m + 8 * NM * n) = acc[m][n][r];

  if (!live)
    return;
  // Epilogue: + bias, one rounding, a block-2D store of the MT x SGN tile into
  // output row (f, h).
  using SgMMA = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bf16>>,
                                        Layout<Shape<Int<MT>, Int<SGN>, _16>>,
                                        Layout<Shape<_1, _1, _1>>>::TiledMMA;
  SgMMA sg_mma{};
  auto thr_sg = sg_mma.get_slice(local_id % 16);
  Tensor tL = thr_sg.partition_C(make_identity_tensor(
      Shape<Int<MT>, Int<SGN>>{})); // (m, n) inside the tile
  static_assert(decltype(size(tL))::value == decltype(size(tCrC))::value);
  const int co0 = mb * MT;
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC); ++i) {
    const int co = co0 + get<0>(tL(i));
    if (bias && co < g.Cout)
      tCrC(i) += bias[co];
  }
  auto frag = make_fragment_like<bf16>(tCrC);
  CUTE_UNROLL
  for (int i = 0; i < size(tCrC); ++i)
    frag(i) = bf16(tCrC(i));
  const Surf ys = align64(y + f * g.st.y_fs + int64_t(h) * g.W);
  auto Y = make_tensor(make_gmem_ptr(const_cast<bf16 *>(ys.base)),
                       make_layout(make_shape(g.Cout, g.W + ys.shift),
                                   make_stride(g.st.y_cs, _1{})));
  auto copy_y = make_block_2d_copy_D(sg_mma, Y);
  Tensor gY = local_tile(domain_offset(make_coord(co0, ys.shift + w0),
                                       make_identity_tensor(Y.shape())),
                         Shape<Int<MT>, Int<SGN>>{}, make_coord(0, 0));
  copy(copy_y, frag, thr_sg.partition_C(gY));
}

template <int MT, int SGN, int KD, bool ODD> class Conv3dCfKernel;

// x / xp: Cin x T frames of [Hin, Win] bf16, y: Cout x D frames of [H, W],
// channel and frame strides in st (a [C, T, H, W] tensor, or a batch [T, C, H,
// W] for KD == 1); w: [Cout, ncb*KD*9*16] bf16 (see the K order above); bias:
// [Cout] fp32 or nullptr. Rows of x / xp: 64-byte aligned when P == 1 (checked
// by the host); channel strides a multiple of 16 bytes and below 2^24 bytes.
template <int MT, int SGN, int KD>
void launch(sycl::queue &q, const deepklox::conv3d_cl::Args &a,
            const CfStrides &st) {
  typename Cfg<MT, SGN, 16>::MMA mma{};
  typename Cfg<MT, SGN, 32>::MMA mma2{};
  Geo g;
  g.D = a.D;
  g.Hin = a.Hin;
  g.Win = a.Win;
  g.P = a.P;
  g.H = a.Hin + 2 * a.P - 2;
  g.W = a.Win + 2 * a.P - 2;
  g.Cin = a.Cin;
  g.Cout = a.Cout;
  g.ncb = a.Cin / 16;
  g.Z = a.Z;
  g.Tp = a.Tp;
  g.st = st;
  g.xp_off = a.xp ? (reinterpret_cast<intptr_t>(a.xp) -
                     reinterpret_cast<intptr_t>(a.x)) /
                        intptr_t(sizeof(bf16))
                  : 0;
  g.nb = (a.Cout + MT - 1) / MT;
  g.tpr = (g.W + SGN - 1) / SGN;
  g.tiles_per_frame =
      (g.H + 7) / 8 *
      g.tpr; // work-groups per frame and column block: 8 rows x one column
  const int K = g.ncb * KD * 9 * 16;
  auto A = make_tensor(make_gmem_ptr(a.w), make_layout(make_shape(a.Cout, K),
                                                       make_stride(K, _1{})));
  namespace syclex = sycl::ext::oneapi::experimental;
  syclex::properties props{syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(512)};
  const size_t ls = size_t(size(mma)),
               nwg = size_t(a.D) * g.nb * g.tiles_per_frame;
  const bf16 *x = a.x;
  const float *bias = a.bias;
  bf16 *y = a.y;
  const sycl::nd_range<1> nd(sycl::range<1>(nwg * ls), sycl::range<1>(ls));
  // The column of tap kw = 1 is shift + w0 + 1 - P with shift = (row address %
  // 64) / 2: even for padding 1 (rows 64-byte aligned), for padding 0 the
  // parity of bit 1 of the base, the same for all rows (Win even, checked).
  const bool odd = a.P == 0 && !((reinterpret_cast<intptr_t>(a.x) >> 1) & 1);
  if (!odd)
    q.parallel_for<Conv3dCfKernel<MT, SGN, KD, false>>(nd, props, [=](auto) {
      conv3d_cf_device<MT, SGN, KD, false>(x, A, y, bias, mma, mma2, g);
    });
  else
    q.parallel_for<Conv3dCfKernel<MT, SGN, KD, true>>(nd, props, [=](auto) {
      conv3d_cf_device<MT, SGN, KD, true>(x, A, y, bias, mma, mma2, g);
    });
}

} // namespace deepklox::conv3d_cf
