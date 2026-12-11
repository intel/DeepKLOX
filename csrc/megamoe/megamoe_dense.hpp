/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// MegaMOE BF16 dense tasks: router logits, shared gate_up and shared down
// GEMMs.
#pragma once

#include "megamoe_common.hpp"

namespace megamoe {

// K of one dense step: two bf16 DPAS K, one MX scale block.
constexpr int kDenseK = 32;

// rd[sg][token][0..16) = W rows . X rows over strided K steps.
template <class T>
inline void dense_rows16(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                         const bf16 *w0, int ld, const bf16 *X, int ldx,
                         int st0, int st1, int stride) {
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  const int lane = int(it.get_sub_group().get_local_linear_id());
  f32x8 d0 = 0.0f, d1 = 0.0f;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * kDenseK;
    cute::intel::storage_vector_t<uint16_t, 512> w, x;
#if defined(__SYCL_DEVICE_ONLY__)
    // 16 W rows by 32 bf16 of K, as two 8-dword blocks.
    int *p = block2d(w0, 2 * ld, kSG, 2 * ld, k0 / 2, 0, 8, kSG, 2);
    cute::XE_LOAD_2D<32, kSG, kSG, 8, LoadCache::kCA_CA_UC>::copy(
        p, reinterpret_cast<uint16_t *>(&w));
    int *px = block2d(X, 2 * ldx, a.M, 2 * ldx, k0 / 2, 0, kSG, kSG, 1);
    cute::XE_LOAD_2D_TRANSPOSE<32, kSG, kSG>::copy(
        px, reinterpret_cast<uint16_t *>(&x));
#endif
    const auto b0 = tla_b(x, 0), b1 = tla_b(x, 16);
    dpas_bf16_tla(d0, tla_a(w, 0), b0);
    dpas_bf16_tla(d1, tla_a(w, 8), b0);
    dpas_bf16_tla(d0, tla_a(w, 16), b1);
    dpas_bf16_tla(d1, tla_a(w, 24), b1);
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
  constexpr int kRowBlocks = T::kMaxTokens / 8;
  f32x8 d[kRowBlocks];
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
    d[rb] = 0.0f;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * kDenseK;
    cute::intel::storage_vector_t<uint16_t, 512> b;
    cute::intel::storage_vector_t<uint16_t, 512 * kRowBlocks> x;
#if defined(__SYCL_DEVICE_ONLY__)
    int *p = block2d(w, 2 * ldn, k_rows, 2 * ldn, n0, k0, kSG, kDenseK, 1);
    cute::XE_LOAD_2D_VNNI<16, 32, kSG>::copy(p,
                                             reinterpret_cast<uint16_t *>(&b));
    int *px = block2d(X, 2 * ldx, a.M, 2 * ldx, k0, 0, kSG, 8 * kRowBlocks, 2);
    cute::XE_LOAD_2D<16, 8 * kRowBlocks, 32, kSG>::copy(
        px, reinterpret_cast<uint16_t *>(&x));
#endif
    const auto b0 = tla_b(b, 0), b1 = tla_b(b, 16);
#pragma unroll
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      dpas_bf16_tla(d[rb], tla_a(x, 8 * rb), b0);
      dpas_bf16_tla(d[rb], tla_a(x, 8 * (kRowBlocks + rb)), b1);
    }
  }
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      slm.rd[sg_id][8 * rb + r][lane] = d[rb][r];
}

// Byte offset of x8 row r, column c in the A register image: per 8-row block
// and 32-column step, lane l holds 16 bytes (row 8 rb + e / 2, column
// 16 (e % 2) + l).
inline int slm_image_off(int r, int c) {
  return (((r / 8) * (kMx8MaxH / 32) + c / 32) * 16 + c % 16) * 16 +
         2 * (r % 8) + (c / 16) % 2;
}

// MXFP8-quantize rows [0, M) per 32 columns; v(r, c) returns row r, columns
// [c, c + 8). Four lanes a group, four groups a sub-group; the lanes past the
// last group of a step take part in the shuffles but neither read nor write.
template <int kSub, bool kSlmImage = false, class F>
inline void quant_rows_mx8(const sycl::nd_item<1> &it, int M, int K, F v,
                           uint8_t *q, int ldq, uint8_t *s, int lds) {
  const sycl::sub_group sg = it.get_sub_group();
  const int sg_id = int(sg.get_group_linear_id());
  const int lane = int(sg.get_local_linear_id());
  const int groups = K / kMxBlock, n = M * groups;
  for (int g0 = 4 * sg_id; g0 < n; g0 += 4 * kSub) {
    const int g = g0 + lane / 4;
    const bool in = g < n;
    const int r = g / groups, c = (g % groups) * 32 + 8 * (lane % 4);
    const sycl::vec<float, 8> o = in ? v(r, c) : sycl::vec<float, 8>(0.0f);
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
    if (!in)
      continue;
    if constexpr (kSlmImage) {
      uint8_t *d = q + slm_image_off(r, c);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        d[16 * j] = uint8_t((j < 4 ? lo : hi) >> (8 * (j % 4)));
    } else {
      *reinterpret_cast<sycl::vec<uint32_t, 2> *>(q + int64_t(r) * ldq + c) =
          sycl::vec<uint32_t, 2>{lo, hi};
    }
    if (lane % 4 == 0)
      s[int64_t(r) * lds + c / kMxBlock] = uint8_t(e);
  }
}

// rd[sg][token][0..16) = MXFP8 X rows . e4m3 W rows over strided K steps.
// Xq is in SLM, or global memory when kGlobalX.
template <bool kGlobalX, class T>
inline void
dense_cols16_mx8(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                 const uint8_t *w, int ld_w, const uint8_t *ws, int ws_n,
                 int ws_g, int n0, int K, const uint8_t *Xq, int ldq,
                 const uint8_t *Xs, int lds, int st0, int st1, int stride) {
  const sycl::sub_group sg = it.get_sub_group();
  const int sg_id = int(sg.get_group_linear_id());
  const int lane = int(sg.get_local_linear_id());
  constexpr int kRowBlocks = T::kMaxTokens / 8;
  f32x8 d[kRowBlocks];
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
    d[rb] = 0.0f;
  const int n = n0 + lane;
  for (int st = st0; st < st1; st += stride) {
    const int k0 = st * kDenseK;
    cute::intel::storage_vector_t<uint8_t, 256> bq;
#if defined(__SYCL_DEVICE_ONLY__)
    int *p =
        block2d(w + int64_t(n0) * ld_w, K, kSG, ld_w, k0 / 4, 0, 8, kSG, 1);
    cute::XE_LOAD_2D_TRANSPOSE<32, kSG, 8>::copy(
        p, reinterpret_cast<uint8_t *>(&bq));
#endif
    Hf8Mma::BVector b{};
#if defined(__SYCL_DEVICE_ONLY__)
#pragma unroll
    for (int i = 0; i < 32; ++i)
      b[i] = bq[i];
#endif
    u8x4 sb = 0;
    sb[0] = ws[int64_t(n) * ws_n + int64_t(st) * ws_g];
    cute::intel::storage_vector_t<uint8_t, 256 * kRowBlocks> xg;
    if constexpr (kGlobalX) {
#if defined(__SYCL_DEVICE_ONLY__)
      int *px = block2d(Xq, K, a.M, ldq, k0, 0, kDenseK, 8 * kRowBlocks, 1);
      cute::XE_LOAD_2D<8, 8 * kRowBlocks, 32>::copy(
          px, reinterpret_cast<uint8_t *>(&xg));
#endif
    }
#pragma unroll
    for (int rb = 0; rb < kRowBlocks; ++rb) {
      // A element e: row 8 rb + e / 2, column k0 + 16 (e % 2) + lane.
      Hf8Mma::AVector av{};
#if defined(__SYCL_DEVICE_ONLY__)
      if constexpr (kGlobalX) {
#pragma unroll
        for (int e = 0; e < 16; ++e)
          av[e] = xg[16 * rb + e];
      } else {
        const uint8_t *src = Xq + slm_image_off(8 * rb, k0 + lane);
        const auto v = *reinterpret_cast<const u8x16 *>(src);
#pragma unroll
        for (int e = 0; e < 16; ++e)
          av[e] = v[e];
      }
#endif
      const int sr = 8 * rb + (lane & 7);
      u8x4 sa = 0;
      sa[0] = sr < a.M ? Xs[int64_t(sr) * lds + st] : uint8_t(127);
      bdpas_hf8_tla(d[rb], av, b, sa, sb);
    }
  }
#pragma unroll
  for (int rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      slm.rd[sg_id][8 * rb + r][lane] = d[rb][r];
}

// dst[token][cb*16..+16) = x . W[cb*16..+16)^T.
template <class T, int kBlk>
inline void dense_task(const Args &a, Slm<T> &slm, const sycl::nd_item<1> &it,
                       const bf16 *W, int n_out, float *dst, int cb,
                       bool shared) {
  const int tid = int(it.get_local_linear_id());
  const int sg_id = int(it.get_sub_group().get_group_linear_id());
  constexpr int per = T::kSubgroups / kBlk;
  const int blk = sg_id / per, kp = sg_id % per;
  const int n0 = (cb * kBlk + blk) * kSG;
  if constexpr (T::kSharedMx8) {
    if (shared) {
      auto &x8 = slm.x8;
      if (!x8.ready) {
        quant_rows_mx8<T::kSubgroups, true>(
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
            &x8.q[0][0], kMx8MaxH, &x8.s[0][0], kMx8MaxH / kMxBlock);
        sycl::group_barrier(it.get_group());
        x8.ready = 1;
      }
      const bool k_major = a.sh2_kn & 2;
      dense_cols16_mx8<false>(a, slm, it, reinterpret_cast<const uint8_t *>(W),
                              a.H, a.sh13_s, k_major ? 1 : a.H / kMxBlock,
                              k_major ? n_out : 1, n0, a.H, &x8.q[0][0],
                              kMx8MaxH, &x8.s[0][0], kMx8MaxH / kMxBlock, kp,
                              a.H / kDenseK, per);
    }
  }
  if (!(T::kSharedMx8 && shared)) {
    dense_rows16(a, slm, it, W + int64_t(n0) * a.H, a.H, a.x, a.H, kp,
                 a.H / kDenseK, per);
  }
  sycl::group_barrier(it.get_group());
  for (int i = tid; i < a.M * kSG * kBlk; i += T::kThreads) {
    const int b = i / (a.M * kSG), r = i / kSG % a.M, l = i % kSG;
    float v = 0.0f;
#pragma unroll
    for (int s = 0; s < per; ++s)
      v += slm.rd[b * per + s][r][l];
    dst[int64_t(r) * n_out + (cb * kBlk + b) * kSG + l] = v;
  }
  sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
  sycl::group_barrier(it.get_group());
}

} // namespace megamoe
