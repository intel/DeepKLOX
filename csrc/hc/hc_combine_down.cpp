/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Prefill HyperConnection combine + per-stream sum of squares + per-stream down
// projection in one pass over the residual:
//   b[t, k]              = bf16(block_output[t, k] + block_output2[t, k])  (b2
//   optional) combined[t, s*H + k] = bf16(fma(b[t, k], gate[t, s], residual[t,
//   s*H + k])) rstd[t, s]           = rsqrt(mean_k(combined[t, s*H + k]^2) +
//   eps) partials[s, t, n]    = bf16(sum_k combined[t, s*H + k] * weight_t[s*H
//   + k, n])
// gate[t, s] = 2 * sigmoid(injection[t, s] / hc) with injection, else 1.
//
// Decomposition: a work-group owns RG groups of 16 tokens of one stream and
// splits the stream's K (hidden) range over KS sub-groups per row group,
// interleaved by 32-column chunks, so that each step reads and writes KS * 64 B
// contiguous per row. The RG sub-groups of one K slice use the same weight
// tiles at the same step. Each sub-group keeps 16 x N fp32 accumulators over
// its chunks; the KS partial sums are added through SLM in a fixed order at
// the end. The block-2D loads of the residual are both the combine's and the
// DPAS A operand's registers, so no data is rearranged between the combine,
// the store and the MMA.

#include "hc_interface.h"

#include <ATen/DeviceGuard.h>
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <type_traits>

#include <cute/tensor.hpp>

#include "../register_policy.h"
#include "../sycl_launch.h"
#include "../utils.h"

namespace {

using bf16 = sycl::ext::oneapi::bfloat16;
typedef uint16_t u16x8 __attribute__((ext_vector_type(8)));
typedef uint16_t u16x16 __attribute__((ext_vector_type(16)));
typedef uint16_t u16x32 __attribute__((ext_vector_type(32)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x16 __attribute__((ext_vector_type(16)));
typedef uint32_t u32x32 __attribute__((ext_vector_type(32)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

constexpr int kSG = 16;
constexpr int kRows = 16;      // tokens per work-group
constexpr int kK = 32;         // K columns per sub-group step
constexpr int kRoundTiles = 4; // N tiles reduced per SLM round
constexpr int kMaxSGs = 32;

// d += A * B: A is 8 rows x 16 bf16 (row-major words), B 16 x 16 bf16 VNNI.
inline void dpas_bf16(f32x8 &d, const u16x8 &a, const u32x8 &b) {
#if defined(__SYCL_DEVICE_ONLY__)
  asm volatile("{\n"
               ".decl DST     v_type=G type=f  num_elts=128 alias=<%0,0>\n"
               ".decl SRC1_UD v_type=G type=UD num_elts=128 alias=<%2,0>\n"
               ".decl SRC2_UD v_type=G type=UD num_elts=64  alias=<%1,0>\n"
               "dpas.bf.bf.8.8 (M1, 16) DST.0 DST.0 SRC1_UD.0 SRC2_UD(0,0)\n"
               "}\n"
               : "+rw"(d)
               : "rw"(a), "rw"(b));
#else
  (void)d, (void)a, (void)b;
#endif
}

// Block-2D payload of a row-major bf16 surface [height, width] with row pitch
// `pitch` elements; the base is aligned down to 64 B and the x offset absorbs
// it.
struct Surface {
  long base;
  int width_bytes, height, pitch_bytes, x0;
};

inline Surface make_surface(const bf16 *ptr, int64_t width, int64_t height,
                            int64_t pitch) {
  const long addr = reinterpret_cast<long>(ptr);
  const long base = addr & ~long(63);
  const int skew = int(addr - base) / 2;
  return {base, int((width + skew) * 2), int(height), int(pitch * 2), skew};
}

#if defined(__SYCL_DEVICE_ONLY__)
inline int *payload(const Surface &s, int bw, int bh, int nb) {
  return __builtin_IB_subgroup_createBlock2DAddressPayload(
      s.base, s.width_bytes - 1, s.height - 1, s.pitch_bytes - 1, s.x0, 0, bw,
      bh, nb);
}
#endif

// SLM floats: per round, KS sub-groups x (2 x kRoundTiles) tiles of 16 lanes x
// 8, then KS x 16 row sums of squares.
inline int scratch_floats(int sgs) {
  return sgs * 2 * kRoundTiles * 128 + sgs * kRows;
}

template <int NT, bool HasInjection, bool HasB2> class HcCombineDownKernel {
public:
  HcCombineDownKernel(const bf16 *residual, const bf16 *block_output,
                      const bf16 *block_output2, const bf16 *injection,
                      const bf16 *weight_t, bf16 *combined, float *rstd,
                      bf16 *partials, int rows, int hidden, int hc, float eps,
                      int ks, int rg)
      : residual_(residual), block_output_(block_output),
        block_output2_(block_output2), injection_(injection),
        weight_t_(weight_t), combined_(combined), rstd_(rstd),
        partials_(partials), rows_(rows), hidden_(hidden), hc_(hc), eps_(eps),
        ks_(ks), rg_(rg) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<kSG>,
        DEEPKLOX_GRF_PROP(512),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            scratch_floats(ks_ * rg_) * sizeof(float))};
  }

  void operator()(const sycl::nd_item<1> &item) const {
#if defined(__SYCL_DEVICE_ONLY__)
    float *slm = deepklox::scratch_ptr<float>();
    const sycl::sub_group sg = item.get_sub_group();
    const int lane = int(sg.get_local_linear_id());
    const int sg_id = int(sg.get_group_linear_id());
    const int ks = ks_;
    // Sub-group = (row group, K slice); the row groups of one K slice share
    // the weight tiles of each step.
    const int j = sg_id % ks;
    const int rgi = sg_id / ks;
    const int wg = int(item.get_group(0));
    const int stream = wg % hc_;
    const int rb = wg / hc_;
    const int row0 = (rb * rg_ + rgi) * kRows;
    const int width = hidden_ * hc_;
    const int cols = NT * 16;

    // Lane i holds the gate of row i.
    float gl = 1.0f;
    if constexpr (HasInjection) {
      const int r = row0 + lane;
      if (r < rows_) {
        const float logit =
            float(injection_[int64_t(r) * hc_ + stream]) / float(hc_);
        gl = 2.0f * (1.0f / (1.0f + sycl::exp(-logit)));
      }
    }

    const Surface rs = make_surface(residual_, width, rows_, width);
    const Surface bs = make_surface(block_output_, hidden_, rows_, hidden_);
    const Surface b2s = make_surface(HasB2 ? block_output2_ : block_output_,
                                     hidden_, rows_, hidden_);
    const Surface cs = make_surface(combined_, width, rows_, width);
    const Surface ws = make_surface(weight_t_, cols, width, cols);
    int *pr = payload(rs, 16, 16, 2);
    int *pb = payload(bs, 16, 16, 2);
    int *pb2 = payload(b2s, 16, 16, 2);
    int *pc = payload(cs, 16, 8, 1);
    int *pw2 = payload(ws, 16, 32, 2);
    int *pw1 = payload(ws, 16, 32, 1);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pr, row0);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pb, row0);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pb2, row0);

    f32x8 acc[2][NT];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
        acc[m][n] = 0.0f;
    float ss[kRows];
#pragma unroll
    for (int i = 0; i < kRows; ++i)
      ss[i] = 0.0f;

    const int col_base = stream * hidden_;
    // This sub-group's chunks are j, j + ks, j + 2 ks, ... of the stream.
    const int nchunks = hidden_ / kK;
    const int steps = j < nchunks ? (nchunks - j + ks - 1) / ks : 0;
    // Row blocks start their K walk at different chunks (when every
    // sub-group has the same number of steps) so that concurrent
    // work-groups do not all request the same column offset. Stride 3 is
    // coprime with 20 (hidden 2560 at k_split 4); NT < 20 keeps stride 5.
    constexpr int kRotStride = NT >= 20 ? 3 : 5;
    const int rot =
        (nchunks % ks == 0 && steps > 0) ? (rb * kRotStride) % steps : 0;
    auto kof = [&](int i) {
      i += rot;
      i = i >= steps ? i - steps : i;
      return (i * ks + j) * kK;
    };
    auto load_rb = [&](int i, u16x32 &rv, u16x32 &bv, u16x32 &b2v) {
      const int k = kof(i);
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
          pr, rs.x0 + col_base + k);
      cute::XE_LOAD_2D<16, 16, 32, 16>::copy(pr,
                                             reinterpret_cast<uint16_t *>(&rv));
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pb, bs.x0 + k);
      cute::XE_LOAD_2D<16, 16, 32, 16>::copy(pb,
                                             reinterpret_cast<uint16_t *>(&bv));
      if constexpr (HasB2) {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pb2, b2s.x0 + k);
        cute::XE_LOAD_2D<16, 16, 32, 16>::copy(
            pb2, reinterpret_cast<uint16_t *>(&b2v));
      }
    };
    // [16 rows x 32 cols] as two 16 x 16 blocks: block b holds columns
    // 16b + lane, element i is row i. Elements [e0, e0 + 8) of the tile.
    // cv may be rv: the combine overwrites the residual tile in place.
    // bv += b2v (bf16 sum), in place: the second block output dies early.
    auto add_b2 = [&](u16x32 &bv, const u16x32 &b2v) {
#pragma unroll
      for (int e = 0; e < 32; ++e)
        bv[e] = sycl::bit_cast<uint16_t>(
            bf16(float(sycl::bit_cast<bf16>(uint16_t(bv[e]))) +
                 float(sycl::bit_cast<bf16>(uint16_t(b2v[e])))));
    };
    auto combine = [&](const u16x32 &rv, const u16x32 &bv, u16x32 &cv, int e0) {
#pragma unroll
      for (int e = e0; e < e0 + 8; ++e) {
        const float r = float(sycl::bit_cast<bf16>(uint16_t(rv[e])));
        const float b = float(sycl::bit_cast<bf16>(uint16_t(bv[e])));
        const bf16 c =
            bf16(sycl::fma(b, sycl::select_from_group(sg, gl, e % 16), r));
        const float cf = float(c);
        ss[e % 16] = sycl::fma(cf, cf, ss[e % 16]);
        cv[e] = sycl::bit_cast<uint16_t>(c);
      }
    };
    // Each 16 x 16 block is stored as two 8-row halves straight from the
    // registers (element i of a lane is row i): no repacking.
    auto store_c = [&](int i, const u16x32 &cv) {
      const int k = kof(i);
      const u16x16 c0 = cv.lo, c1 = cv.hi;
      const u16x8 h[4] = {c0.lo, c0.hi, c1.lo, c1.hi};
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pc, cs.x0 + col_base + k + 16 * (q / 2));
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(
            pc, row0 + 8 * (q % 2));
        cute::XE_STORE_2D<16, 8, 16>::copy(
            pc, reinterpret_cast<const uint16_t *>(&h[q]));
      }
    };
    auto load_w = [&](int i, int n, u32x32 &w) {
      const int k = kof(i);
      if (n + 1 < NT) {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pw2,
                                                             ws.x0 + 16 * n);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pw2, col_base + k);
        cute::XE_LOAD_2D_VNNI<16, 32, 32, 16>::copy(
            pw2, reinterpret_cast<uint32_t *>(&w));
      } else {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pw1,
                                                             ws.x0 + 16 * n);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pw1, col_base + k);
        cute::XE_LOAD_2D_VNNI<16, 32, 16>::copy(
            pw1, reinterpret_cast<uint32_t *>(&w));
      }
    };

    if constexpr (NT >= 20) {
      // At NT >= 20 the 16 * NT accumulator GRFs leave room for the two-pair
      // weight ring without holding lookahead residual/block tiles across the
      // DPAS loop. Prefetch the next K step three pairs before the boundary,
      // overlap w[0] with combine/store, and emit each 8-row pair of stores
      // back to back so both 32-byte halves of a 64-byte line coalesce.
      constexpr int kPairs = (NT + 1) / 2;
      int *pr_pf = payload(rs, 32, 16, 1);
      int *pb_pf = payload(bs, 32, 16, 1);
      int *pb2_pf = payload(b2s, 32, 16, 1);
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pr_pf, row0);
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pb_pf, row0);
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pb2_pf, row0);
      auto prefetch_rb = [&](int i) {
        const int k = kof(i);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pr_pf, rs.x0 + col_base + k);
        cute::XE_PREFETCH_2D<16, 16, 32, 32>::copy(pr_pf);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pb_pf, bs.x0 + k);
        cute::XE_PREFETCH_2D<16, 16, 32, 32>::copy(pb_pf);
        if constexpr (HasB2) {
          __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pb2_pf,
                                                               b2s.x0 + k);
          cute::XE_PREFETCH_2D<16, 16, 32, 32>::copy(pb2_pf);
        }
      };
      auto combine_half = [&](u16x32 &cv, const u16x32 &bv, int r0) {
#pragma unroll
        for (int r = r0; r < r0 + 8; ++r) {
          const float g =
              HasInjection ? sycl::select_from_group(sg, gl, r) : 1.0f;
          const float x0 = float(sycl::bit_cast<bf16>(uint16_t(cv[r])));
          const float b0 = float(sycl::bit_cast<bf16>(uint16_t(bv[r])));
          const bf16 c0 = bf16(sycl::fma(b0, g, x0));
          const float cf0 = float(c0);
          ss[r] = sycl::fma(cf0, cf0, ss[r]);
          cv[r] = sycl::bit_cast<uint16_t>(c0);
          const float x1 = float(sycl::bit_cast<bf16>(uint16_t(cv[r + 16])));
          const float b1 = float(sycl::bit_cast<bf16>(uint16_t(bv[r + 16])));
          const bf16 c1 = bf16(sycl::fma(b1, g, x1));
          const float cf1 = float(c1);
          ss[r] = sycl::fma(cf1, cf1, ss[r]);
          cv[r + 16] = sycl::bit_cast<uint16_t>(c1);
        }
      };
      for (int i = 0; i < steps; ++i) {
        u16x32 cv, bv, b2v;
        load_rb(i, cv, bv, b2v);
        u32x32 w[2];
        load_w(i, 0, w[0]);
        if constexpr (HasB2)
          add_b2(bv, b2v);
        const int k = kof(i);
        combine_half(cv, bv, 0);
        const u16x8 a00 = cv.lo.lo, a01 = cv.hi.lo;
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pc, cs.x0 + col_base + k);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pc, row0);
        cute::XE_STORE_2D<16, 8, 16>::copy(
            pc, reinterpret_cast<const uint16_t *>(&a00));
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pc, cs.x0 + col_base + k + 16);
        cute::XE_STORE_2D<16, 8, 16>::copy(
            pc, reinterpret_cast<const uint16_t *>(&a01));
        combine_half(cv, bv, 8);
        const u16x8 a10 = cv.lo.hi, a11 = cv.hi.hi;
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pc, cs.x0 + col_base + k);
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pc, row0 + 8);
        cute::XE_STORE_2D<16, 8, 16>::copy(
            pc, reinterpret_cast<const uint16_t *>(&a10));
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
            pc, cs.x0 + col_base + k + 16);
        cute::XE_STORE_2D<16, 8, 16>::copy(
            pc, reinterpret_cast<const uint16_t *>(&a11));
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
          const int n = 2 * p;
          if (p + 1 < kPairs)
            load_w(i, 2 * (p + 1), w[(p + 1) & 1]);
          if (p == kPairs - 3 && i + 1 < steps)
            prefetch_rb(i + 1);
          const u32x32 &wp = w[p & 1];
          const u32x16 w0 = wp.lo, w1 = wp.hi;
          dpas_bf16(acc[0][n], a00, w0.lo);
          dpas_bf16(acc[0][n], a01, w0.hi);
          dpas_bf16(acc[1][n], a10, w0.lo);
          dpas_bf16(acc[1][n], a11, w0.hi);
          if (n + 1 < NT) {
            dpas_bf16(acc[0][n + 1], a00, w1.lo);
            dpas_bf16(acc[0][n + 1], a01, w1.hi);
            dpas_bf16(acc[1][n + 1], a10, w1.lo);
            dpas_bf16(acc[1][n + 1], a11, w1.hi);
          }
        }
      }
    } else if (steps > 0) {
      constexpr int kPairs = (NT + 1) / 2;
      constexpr int kRing = 2;
      // Weight tiles stream through a ring of kRing pair buffers, one pair
      // ahead of their use, across the step boundary.
      u32x32 w[kRing];
      u16x32 cv, bv, b2v;
      load_rb(0, cv, bv, b2v);
      load_w(0, 0, w[0]);
      if constexpr (HasB2)
        add_b2(bv, b2v);
      combine(cv, bv, cv, 0);
      combine(cv, bv, cv, 8);
      combine(cv, bv, cv, 16);
      combine(cv, bv, cv, 24);
      // One step on tile `cur`; the next step's combine goes to `nxt`. With an
      // odd pair count the ring position alternates between steps: Q is the
      // step's parity.
      auto step = [&](int i, auto Q, u16x32 &cur, u16x32 &nxt) {
        constexpr int q = decltype(Q)::value;
        const bool more = i + 1 < steps;
        // Past the last step these loads read a valid chunk and are unused.
        u16x32 bn, b2n;
        load_rb(i + 1, nxt, bn, b2n);
        store_c(i, cur);
        const u16x16 c0 = cur.lo, c1 = cur.hi;
        const u16x8 a00 = c0.lo, a10 = c0.hi, a01 = c1.lo, a11 = c1.hi;
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
          const int n = 2 * p;
          {
            const int pn = p + kRing - 1;
            if (pn < kPairs)
              load_w(i, 2 * pn, w[(q * kPairs + pn) % kRing]);
            else
              load_w(i + 1, 2 * (pn - kPairs), w[(q * kPairs + pn) % kRing]);
          }
          const u32x32 &wp = w[(q * kPairs + p) % kRing];
          const u32x16 w0 = wp.lo, w1 = wp.hi;
          dpas_bf16(acc[0][n], a00, w0.lo);
          dpas_bf16(acc[0][n], a01, w0.hi);
          dpas_bf16(acc[1][n], a10, w0.lo);
          dpas_bf16(acc[1][n], a11, w0.hi);
          if (n + 1 < NT) {
            dpas_bf16(acc[0][n + 1], a00, w1.lo);
            dpas_bf16(acc[0][n + 1], a01, w1.hi);
            dpas_bf16(acc[1][n + 1], a10, w1.lo);
            dpas_bf16(acc[1][n + 1], a11, w1.hi);
          }
          // The next step's combine, spread over the matrix work.
          if constexpr (HasB2) {
            if (more && p == kPairs - 6)
              add_b2(bn, b2n);
          }
          if (more && p >= kPairs - 5 && p < kPairs - 1)
            combine(nxt, bn, nxt, 8 * (p - (kPairs - 5)));
        }
      };
      u16x32 cn;
      int i = 0;
      for (; i + 1 < steps; i += 2) {
        step(i, std::integral_constant<int, 0>{}, cv, cn);
        step(i + 1, std::integral_constant<int, 1>{}, cn, cv);
      }
      if (i < steps)
        step(i, std::integral_constant<int, 0>{}, cv, cn);
    }

    // Row sums of squares: lane i keeps row i of this sub-group's columns.
    float my_ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float total =
          sycl::reduce_over_group(sg, ss[r], sycl::plus<float>());
      my_ss = lane == r ? total : my_ss;
    }
    float *slm_ss = slm + ks * rg_ * 2 * kRoundTiles * 128;
    slm_ss[sg_id * kRows + lane] = my_ss;
    // This row group's slots: sub-group s of the group is slot g0 + s.
    const int g0 = rgi * ks;

    // Partial accumulators: kRoundTiles N tiles (x 2 row halves) per round;
    // tile t of the round is summed over the sub-groups by sub-group t % ks.
    const Surface ps = make_surface(partials_ + int64_t(stream) * rows_ * cols,
                                    cols, rows_, cols);
    int *pp = payload(ps, 16, 8, 1);
    const auto group = item.get_group();
#pragma unroll
    for (int r0 = 0; r0 < NT; r0 += kRoundTiles) {
#pragma unroll
      for (int g = 0; g < kRoundTiles; ++g) {
        if (r0 + g < NT) {
#pragma unroll
          for (int m = 0; m < 2; ++m)
            *reinterpret_cast<f32x8 *>(
                slm + ((sg_id * 2 * kRoundTiles + 2 * g + m) * 128 +
                       lane * 8)) = acc[m][r0 + g];
        }
      }
      sycl::group_barrier(group);
      if (r0 == 0 && j == 0) {
        float total = 0.0f;
        for (int s = 0; s < ks; ++s)
          total += slm_ss[(g0 + s) * kRows + lane];
        if (row0 + lane < rows_)
          rstd_[int64_t(row0 + lane) * hc_ + stream] =
              sycl::rsqrt(total / float(hidden_) + eps_);
      }
      for (int t = j; t < 2 * kRoundTiles; t += ks) {
        const int n = r0 + t / 2;
        const int m = t % 2;
        if (n < NT) {
          f32x8 sum = *reinterpret_cast<const f32x8 *>(
              slm + ((g0 * 2 * kRoundTiles + t) * 128 + lane * 8));
          for (int s = 1; s < ks; ++s)
            sum += *reinterpret_cast<const f32x8 *>(
                slm + (((g0 + s) * 2 * kRoundTiles + t) * 128 + lane * 8));
          u16x8 o;
#pragma unroll
          for (int e = 0; e < 8; ++e)
            o[e] = sycl::bit_cast<uint16_t>(bf16(sum[e]));
          __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pp,
                                                               row0 + 8 * m);
          __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pp,
                                                               ps.x0 + 16 * n);
          cute::XE_STORE_2D<16, 8, 16>::copy(
              pp, reinterpret_cast<const uint16_t *>(&o));
        }
      }
      sycl::group_barrier(group);
    }
#else
    (void)item;
#endif
  }

private:
  const bf16 *residual_;
  const bf16 *block_output_;
  const bf16 *block_output2_;
  const bf16 *injection_;
  const bf16 *weight_t_;
  bf16 *combined_;
  float *rstd_;
  bf16 *partials_;
  int rows_, hidden_, hc_;
  float eps_;
  int ks_, rg_;
};

struct Args {
  const at::Tensor &residual, &block_output;
  const bf16 *block_output2, *injection;
  const at::Tensor &weight_t;
  at::Tensor &combined, &rstd, &partials;
  int rows, hidden, hc;
  float eps;
  int ks, rg;
};

template <int NT, bool HasInjection, bool HasB2>
void launch(sycl::queue &q, const Args &a) {
  const int row_blocks = (a.rows + a.rg * kRows - 1) / (a.rg * kRows);
  const HcCombineDownKernel<NT, HasInjection, HasB2> kernel(
      reinterpret_cast<const bf16 *>(a.residual.data_ptr()),
      reinterpret_cast<const bf16 *>(a.block_output.data_ptr()),
      a.block_output2, a.injection,
      reinterpret_cast<const bf16 *>(a.weight_t.data_ptr()),
      reinterpret_cast<bf16 *>(a.combined.data_ptr()), a.rstd.data_ptr<float>(),
      reinterpret_cast<bf16 *>(a.partials.data_ptr()), a.rows, a.hidden, a.hc,
      a.eps, a.ks, a.rg);
  const int sgs = a.ks * a.rg;
  deepklox::nd_launch(q, sycl::range<1>(size_t(row_blocks) * a.hc * sgs * kSG),
                      sycl::range<1>(sgs * kSG), kernel);
}

template <int NT> void dispatch(sycl::queue &q, const Args &a) {
  const bool inj = a.injection != nullptr, b2 = a.block_output2 != nullptr;
  if (inj && b2)
    launch<NT, true, true>(q, a);
  else if (inj)
    launch<NT, true, false>(q, a);
  else if (b2)
    launch<NT, false, true>(q, a);
  else
    launch<NT, false, false>(q, a);
}

} // namespace

// Preconditions: bf16 contiguous residual [rows, hc * hidden], block_output
// and block_output2 (optional) [rows, hidden], injection [rows, hc] (optional)
// and weight_t [hc * hidden, cols]; hidden % 32 == 0,
// cols in {256, 272, 320, 336}; rows * hc * hidden < 2^31, rows <= 2^24
// (block-2D surface height); the block-loaded inputs start 4-byte aligned.
// k_split: K slices per row group, row_groups: 16-token groups per work-group
// (0 = auto); k_split * row_groups <= 32.
std::tuple<at::Tensor, at::Tensor, at::Tensor>
hc_combine_down(const at::Tensor &residual, const at::Tensor &block_output,
                const std::optional<at::Tensor> &injection,
                const at::Tensor &weight_t, double epsilon, int64_t hc_count,
                const std::optional<at::Tensor> &block_output2, int64_t k_split,
                int64_t row_groups) {
  TORCH_CHECK(residual.is_xpu() && is_xe3p_arch(residual.device().index()),
              "hc_combine_down: requires an Xe3P (CRI) device");
  for (const at::Tensor *t : {&residual, &block_output, &weight_t}) {
    TORCH_CHECK(t->is_xpu() && t->device() == residual.device(),
                "hc_combine_down: tensors must be on the residual's device");
    TORCH_CHECK(t->scalar_type() == at::kBFloat16 && t->is_contiguous() &&
                    t->dim() == 2,
                "hc_combine_down: expects contiguous 2-D bfloat16 tensors");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 4 == 0,
                "hc_combine_down: tensor data must be 4-byte aligned");
  }
  TORCH_CHECK(hc_count > 0 && residual.size(1) % hc_count == 0,
              "hc_combine_down: width must be a multiple of hc_count");
  const int64_t rows = residual.size(0);
  const int64_t width = residual.size(1);
  const int64_t hidden = width / hc_count;
  const int64_t cols = weight_t.size(1);
  TORCH_CHECK(hidden % 32 == 0,
              "hc_combine_down: hidden must be a multiple of 32");
  TORCH_CHECK(block_output.size(0) == rows && block_output.size(1) == hidden,
              "hc_combine_down: block_output must be [rows, hidden]");
  TORCH_CHECK(weight_t.size(0) == width &&
                  (cols == 256 || cols == 272 || cols == 320 || cols == 336),
              "hc_combine_down: weight_t must be [hc * hidden, 256, 272, 320 "
              "or 336]");
  TORCH_CHECK(rows * width < (int64_t(1) << 31) &&
                  width * cols < (int64_t(1) << 31),
              "hc_combine_down: tensor too large");
  TORCH_CHECK(rows <= (int64_t(1) << 24),
              "hc_combine_down: rows exceeds the block-2D height limit 2^24");
  TORCH_CHECK(k_split >= 0 && row_groups >= 0 && k_split <= kMaxSGs &&
                  row_groups <= kMaxSGs,
              "hc_combine_down: k_split and row_groups must be in [0, 32]");
  if (injection.has_value()) {
    TORCH_CHECK(
        injection->is_xpu() && injection->device() == residual.device() &&
            injection->scalar_type() == at::kBFloat16 &&
            injection->is_contiguous() && injection->dim() == 2 &&
            injection->size(0) == rows && injection->size(1) == hc_count,
        "hc_combine_down: injection must be contiguous bfloat16 [rows, hc]");
  }
  if (block_output2.has_value()) {
    TORCH_CHECK(
        block_output2->is_xpu() &&
            block_output2->device() == residual.device() &&
            block_output2->scalar_type() == at::kBFloat16 &&
            block_output2->is_contiguous() && block_output2->dim() == 2 &&
            block_output2->size(0) == rows &&
            block_output2->size(1) == hidden &&
            reinterpret_cast<uintptr_t>(block_output2->data_ptr()) % 4 == 0,
        "hc_combine_down: block_output2 must be contiguous 4-byte aligned "
        "bfloat16 [rows, hidden]");
  }
  // Auto: 4 row groups, and the largest of 4, 2, 1 K slices that divides the
  // stream's 32-column chunks (every sub-group then walks the same steps).
  const int nchunks = int(hidden / kK);
  int ks = int(k_split);
  if (ks == 0) {
    ks = 4;
    while (ks > 1 && nchunks % ks)
      ks /= 2;
  }
  const int rg = row_groups ? int(row_groups) : 4;
  TORCH_CHECK(ks * rg <= kMaxSGs,
              "hc_combine_down: k_split * row_groups must be at most 32");
  const at::DeviceGuard guard(residual.device());
  at::Tensor combined = at::empty_like(residual);
  at::Tensor rstd =
      at::empty({rows, hc_count}, residual.options().dtype(at::kFloat));
  at::Tensor partials = at::empty({hc_count, rows, cols}, residual.options());
  if (rows == 0)
    return {combined, rstd, partials};
  sycl::queue &q =
      c10::xpu::getCurrentXPUStream(residual.device().index()).queue();
  const Args a{residual,
               block_output,
               block_output2.has_value()
                   ? reinterpret_cast<const bf16 *>(block_output2->data_ptr())
                   : nullptr,
               injection.has_value()
                   ? reinterpret_cast<const bf16 *>(injection->data_ptr())
                   : nullptr,
               weight_t,
               combined,
               rstd,
               partials,
               int(rows),
               int(hidden),
               int(hc_count),
               float(epsilon),
               ks,
               rg};
  if (cols == 336)
    dispatch<21>(q, a);
  else if (cols == 320)
    dispatch<20>(q, a);
  else if (cols == 272)
    dispatch<17>(q, a);
  else
    dispatch<16>(q, a);
  return {combined, rstd, partials};
}
