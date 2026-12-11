/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE BF16 dense tasks: router logits, shared gate_up and shared down
// GEMMs.
#pragma once

#include "megamoe_common.hpp"

namespace megamoe_small {

// rd[sg][token][0..16) = W rows . X rows over strided K steps.
template <class T>
inline void dense_rows16(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                         const bf16 *w0, int ld, const bf16 *X, int ldx,
                         int st0, int st1, int stride) {
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const uint32_t *xr =
      reinterpret_cast<const uint32_t *>(X) + int64_t(lane) * (ldx / 2);
  const bool live = lane < a.M;
  f32x8 d0 = 0.0f, d1 = 0.0f;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * 32;
    u32x16 w;
#if defined(__SYCL_DEVICE_ONLY__)
    int *p = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(w0), 2 * ld - 1, kSG - 1, 2 * ld - 1, k0 / 2, 0,
        8, kSG, 2);
    cute::XE_LOAD_2D<32, kSG, kSG, 8, LoadCache::kCA_CA_UC>::copy(
        p, reinterpret_cast<uint32_t *>(&w));
#endif
    u32x8 b0, b1;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      b0[j] = live ? xr[k0 / 2 + j] : 0u;
      b1[j] = live ? xr[k0 / 2 + 8 + j] : 0u;
    }
    const u32x8 lo = w.lo, hi = w.hi;
    dpas_bf16(d0, lo.lo, b0);
    dpas_bf16(d1, lo.hi, b0);
    dpas_bf16(d0, hi.lo, b1);
    dpas_bf16(d1, hi.hi, b1);
  }
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    slm.rd[sg_id][lane][r] = d0[r];
    slm.rd[sg_id][lane][8 + r] = d1[r];
  }
}

// rd[sg][token][0..16) = X rows . K-major W over strided K steps.
template <class T>
inline void dense_cols16_kn(const Args &a, Slm<T> &slm,
                            const sycl::nd_item<1> &it, const bf16 *w, int ldn,
                            int n0, int k_rows, const bf16 *X, int ldx, int st0,
                            int st1, int stride) {
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  const uint32_t *xr = reinterpret_cast<const uint32_t *>(X);
  constexpr int kRowBlocks = T::kMaxTokens / 8;
  f32x8 d[kRowBlocks];
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
    d[rb] = 0.0f;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * 32;
    u32x16 b = 0u;
#if defined(__SYCL_DEVICE_ONLY__)
    int *p = __builtin_IB_subgroup_createBlock2DAddressPayload(
        reinterpret_cast<long>(w), 2 * ldn - 1, k_rows - 1, 2 * ldn - 1, n0, k0,
        kSG, 32, 1);
    cute::XE_LOAD_2D_VNNI<16, 32, kSG>::copy(p,
                                             reinterpret_cast<uint32_t *>(&b));
#endif
#pragma unroll
    for (int rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        u32x4 av;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = 8 * rb + 2 * i + lane / 8;
          av[i] =
              r < a.M
                  ? xr[(int64_t(r) * ldx + k0 + 16 * h + 2 * (lane % 8)) / 2]
                  : 0u;
        }
        dpas_bf16(d[rb], av, h ? b.hi : b.lo);
      }
  }
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      slm.rd[sg_id][8 * rb + r][lane] = d[rb][r];
}

// MXFP8-quantize rows [0, M) per 32 columns; v(r, c) returns row r, columns
// [c, c + 8). Four lanes a group, four groups a sub-group;
// K / 32 is a multiple of 4, so every lane of a started step is in range.
template <class F>
inline void quant_rows_mx8(const sycl::nd_item<1> &it, int M, int K, F v,
                           uint8_t *q, int ldq, uint8_t *s, int lds) {
  const sycl::sub_group sg = it.get_sub_group();
  const int sg_id = int(sg.get_group_linear_id());
  const int lane = int(sg.get_local_linear_id());
  const int groups = K / 32, n = M * groups;
  for (int g0 = 4 * sg_id; g0 < n; g0 += 4 * kSubgroups) {
    const int g = g0 + lane / 4;
    const int r = g / groups, c = (g % groups) * 32 + 8 * (lane % 4);
    const sycl::vec<float, 8> o = v(r, c);
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
      amax = sycl::fmax(amax, sycl::fabs(o[j]));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 1));
    amax = sycl::fmax(amax, sycl::permute_group_by_xor(sg, amax, 2));
    const uint32_t e = mx8_scale_e8m0(amax);
    const float inv = sycl::bit_cast<float>((254u - e) << 23);
    uint32_t lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      lo |= e4m3_encode(o[j] * inv) << (8 * j);
      hi |= e4m3_encode(o[j + 4] * inv) << (8 * j);
    }
    *reinterpret_cast<sycl::vec<uint32_t, 2> *>(q + int64_t(r) * ldq + c) =
        sycl::vec<uint32_t, 2>{lo, hi};
    if (lane % 4 == 0)
      s[int64_t(r) * lds + c / 32] = uint8_t(e);
  }
}

// rd[sg][token][0..16) = MXFP8 X rows . e4m3 W rows over strided K steps.
template <class T>
inline void
dense_cols16_mx8(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                 const uint8_t *w, const uint8_t *ws, int ws_n, int ws_g,
                 int n0, int K, const uint8_t *Xq, int ldq, const uint8_t *Xs,
                 int lds, int st0, int st1, int stride) {
  const sycl::sub_group sg = it.get_sub_group();
  const int sg_id = int(sg.get_group_linear_id());
  const int lane = int(sg.get_local_linear_id());
  constexpr int kRowBlocks = T::kMaxTokens / 8;
  f32x8 d[kRowBlocks];
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
    d[rb] = 0.0f;
  const int n = n0 + lane;
  const uint8_t *w_row = w + int64_t(n) * K;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * 32;
    const u32x8 b = *reinterpret_cast<const u32x8 *>(w_row + k0);
    u8x4 sb = 0;
    sb[0] = ws[int64_t(n) * ws_n + int64_t(st) * ws_g];
#pragma unroll
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      // A dword i: row 8 rb + 2 i + lane / 8, columns k0 + 4 (lane % 8).
      u32x4 av;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = 8 * rb + 2 * i + lane / 8;
        av[i] = r < a.M ? *reinterpret_cast<const uint32_t *>(
                              Xq + int64_t(r) * ldq + k0 + 4 * (lane % 8))
                        : 0u;
      }
      const int sr = 8 * rb + (lane & 7);
      u8x4 sa = 0;
      sa[0] = sr < a.M ? Xs[int64_t(sr) * lds + st] : uint8_t(127);
      bdpas_hf8(d[rb], av, b, sa, sb);
    }
  }
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      slm.rd[sg_id][8 * rb + r][lane] = d[rb][r];
}

// dst[token][cb*16..+16) = x . W[cb*16..+16)^T.
template <class T>
inline void dense_task(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                       const bf16 *W, int n_out, float *dst, int cb,
                       bool shared) {
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  constexpr int per = kSubgroups / T::kDenseBlk;
  const int blk = sg_id / per, kp = sg_id % per;
  const int n0 = (cb * T::kDenseBlk + blk) * kSG;
  if constexpr (T::kSharedMx8) {
    if (shared) {
      auto &x8 = slm.x8;
      if (!x8.ready) {
        quant_rows_mx8(
            it, a.M, a.H,
            [&](int r, int c) {
              const sycl::vec<uint32_t, 4> u =
                  *reinterpret_cast<const sycl::vec<uint32_t, 4> *>(
                      a.x + int64_t(r) * a.H + c);
              sycl::vec<float, 8> o;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                o[2 * j] = sycl::bit_cast<float>(u[j] << 16);
                o[2 * j + 1] = sycl::bit_cast<float>(u[j] & 0xFFFF0000u);
              }
              return o;
            },
            &x8.q[0][0], kMx8MaxH, &x8.s[0][0], kMx8MaxH / 32);
        sycl::group_barrier(it.get_group());
        x8.ready = 1;
      }
      const bool k_major = a.sh2_kn & 2;
      dense_cols16_mx8(a, slm, it, reinterpret_cast<const uint8_t *>(W),
                       a.sh13_s, k_major ? 1 : a.H / 32, k_major ? n_out : 1,
                       n0, a.H, &x8.q[0][0], kMx8MaxH, &x8.s[0][0],
                       kMx8MaxH / 32, kp, a.H / 32, per);
    }
  }
  if (!(T::kSharedMx8 && shared)) {
    dense_rows16(a, slm, it, W + int64_t(n0) * a.H, a.H, a.x, a.H, kp, a.H / 32,
                 per);
  }
  sycl::group_barrier(it.get_group());
  for (int i = tid; i < a.M * kSG * T::kDenseBlk; i += kThreads) {
    const int b = i / (a.M * kSG), r = i / kSG % a.M, l = i % kSG;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < per; ++s)
      v += slm.rd[b * per + s][r][l];
    dst[int64_t(r) * n_out + (cb * T::kDenseBlk + b) * kSG + l] = v;
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
}

} // namespace megamoe_small
