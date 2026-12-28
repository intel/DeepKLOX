/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../common/utils.hpp"
#include "../cute_ext/barrier_xe.hpp"
#include "../cute_ext/copy_xe_2d_ext.hpp"
#include "../cute_ext/copy_xe_block.hpp"
#include "../cute_ext/xe_reg_util.hpp"
#include "slm.hpp"

#include <cute/arch/mma_xe.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/tensor.hpp>

#include <cmath>
#include <cstdint>
#include <limits>
#include <sycl/sycl.hpp>
#include <type_traits>

// Role primitives for the H-split BF16 prefill kernel:
//   - LD (4 SGs): gather 8 MXFP8 rows + d32x4 vector scales (hardware-default
//     KV load hint via native cute::XE_LOAD + XE_GMEM_LOAD_BLOCK512_LANE),
//     bdpas-dequant once to BF16 SLM.
//   - QK (4 SGs): H-split (16 heads x 512 D resident via native 2D copy
//     traits), chunked native cute::XE_DPAS_TT + binary-tree max reduction +
//     S handoff.
//   - PV (8 SGs): split softmax across all 8 PV SGs, P*V DPAS in C++ Acc
//     registers, direct 2D block O store (16 x 32x8 BF16) with interleaved
//     zeroing.

namespace FLASH_NAMESPACE {
namespace bf16_hsplit {

using namespace FLASH_NAMESPACE::cute_ext;

#if defined(__SYCL_DEVICE_ONLY__)
#define HSPLIT_INLINE __attribute__((always_inline)) inline
#else
#define HSPLIT_INLINE inline
#endif

// ---- LD role primitives ----------------------------------------------------

template <common::KvKind Kind> struct LdTile;

template <> struct LdTile<common::KvKind::kV41Mxfp8> {
  u32x8 r[8];
  u32x4 sc;
  uint32_t mask;
  float bias;
};

template <> struct LdTile<common::KvKind::kRaw512> {
  u32x8 r[8];
  uint32_t mask;
  float bias;
};

template <> struct LdTile<common::KvKind::kV41ExtraMxfp4> {
  u32x8 r[8];
  u32x4 sc;
  uint32_t mask;
  float bias;
  bool is_mxfp4;
};

template <> struct LdTile<common::KvKind::kFp8V32_576> {
  u32x8 r[8];
  u32x2 rope[8];
  u32x4 sc;
  uint32_t mask;
  float bias;
};

template <bool HasScales, bool BypassL2 = false, class Off, class TileT>
HSPLIT_INLINE void ld_load_tile(const uint8_t *kv, Off off, TileT &t) {
  if constexpr (HasScales) {
    const uint64_t saddr =
        reinterpret_cast<uint64_t>(kv) + uint64_t(off) + uint64_t(kD);
    cute::XE_LOAD<u32x4, u32x4, cute::XeLoadCachePolicy::kDefault>::copy(
        *reinterpret_cast<const u32x4 *>(saddr), t.sc);
  }
  XE_GMEM_LOAD_BLOCK512_LANE<0, BypassL2>::copy(kv, off, t.r[0]);
  XE_GMEM_LOAD_BLOCK512_LANE<1, BypassL2>::copy(kv, off, t.r[1]);
  XE_GMEM_LOAD_BLOCK512_LANE<2, BypassL2>::copy(kv, off, t.r[2]);
  XE_GMEM_LOAD_BLOCK512_LANE<3, BypassL2>::copy(kv, off, t.r[3]);
  XE_GMEM_LOAD_BLOCK512_LANE<4, BypassL2>::copy(kv, off, t.r[4]);
  XE_GMEM_LOAD_BLOCK512_LANE<5, BypassL2>::copy(kv, off, t.r[5]);
  XE_GMEM_LOAD_BLOCK512_LANE<6, BypassL2>::copy(kv, off, t.r[6]);
  XE_GMEM_LOAD_BLOCK512_LANE<7, BypassL2>::copy(kv, off, t.r[7]);
}

template <class Off, class RowVec>
HSPLIT_INLINE void ld_load_mxfp4_tile(const uint8_t *kv, Off data_off,
                                      Off scale_off, RowVec (&r)[8],
                                      u32x4 &sc) {
  const uint64_t saddr = reinterpret_cast<uint64_t>(kv) + uint64_t(scale_off);
  cute::XE_LOAD<u32x4, u32x4, cute::XeLoadCachePolicy::kDefault>::copy(
      *reinterpret_cast<const u32x4 *>(saddr), sc);
  XE_GMEM_LOAD_BLOCK256_LANE<0>::copy(kv, data_off, r[0]);
  XE_GMEM_LOAD_BLOCK256_LANE<1>::copy(kv, data_off, r[1]);
  XE_GMEM_LOAD_BLOCK256_LANE<2>::copy(kv, data_off, r[2]);
  XE_GMEM_LOAD_BLOCK256_LANE<3>::copy(kv, data_off, r[3]);
  XE_GMEM_LOAD_BLOCK256_LANE<4>::copy(kv, data_off, r[4]);
  XE_GMEM_LOAD_BLOCK256_LANE<5>::copy(kv, data_off, r[5]);
  XE_GMEM_LOAD_BLOCK256_LANE<6>::copy(kv, data_off, r[6]);
  XE_GMEM_LOAD_BLOCK256_LANE<7>::copy(kv, data_off, r[7]);
}

template <class Off>
HSPLIT_INLINE void ld_load_bf16_half(const uint8_t *kv, Off off,
                                     u32x8 (&r)[8]) {
  XE_GMEM_LOAD_BLOCK512_LANE<0>::copy(kv, off, r[0]);
  XE_GMEM_LOAD_BLOCK512_LANE<1>::copy(kv, off, r[1]);
  XE_GMEM_LOAD_BLOCK512_LANE<2>::copy(kv, off, r[2]);
  XE_GMEM_LOAD_BLOCK512_LANE<3>::copy(kv, off, r[3]);
  XE_GMEM_LOAD_BLOCK512_LANE<4>::copy(kv, off, r[4]);
  XE_GMEM_LOAD_BLOCK512_LANE<5>::copy(kv, off, r[5]);
  XE_GMEM_LOAD_BLOCK512_LANE<6>::copy(kv, off, r[6]);
  XE_GMEM_LOAD_BLOCK512_LANE<7>::copy(kv, off, r[7]);
}

template <class Off>
HSPLIT_INLINE void ld_load_bf16_rope(const uint8_t *kv, Off off,
                                     u32x2 (&r)[8]) {
  XE_GMEM_LOAD_BLOCK128_LANE<0>::copy(kv, off, r[0]);
  XE_GMEM_LOAD_BLOCK128_LANE<1>::copy(kv, off, r[1]);
  XE_GMEM_LOAD_BLOCK128_LANE<2>::copy(kv, off, r[2]);
  XE_GMEM_LOAD_BLOCK128_LANE<3>::copy(kv, off, r[3]);
  XE_GMEM_LOAD_BLOCK128_LANE<4>::copy(kv, off, r[4]);
  XE_GMEM_LOAD_BLOCK128_LANE<5>::copy(kv, off, r[5]);
  XE_GMEM_LOAD_BLOCK128_LANE<6>::copy(kv, off, r[6]);
  XE_GMEM_LOAD_BLOCK128_LANE<7>::copy(kv, off, r[7]);
}

template <class Off>
HSPLIT_INLINE void ld_load_tile_v32(const uint8_t *kv, Off off,
                                    LdTile<common::KvKind::kFp8V32_576> &t) {
  const uint64_t saddr =
      reinterpret_cast<uint64_t>(kv) + uint64_t(off) + uint64_t(kD);
  cute::XE_LOAD<u32x4, u32x4, cute::XeLoadCachePolicy::kDefault>::copy(
      *reinterpret_cast<const u32x4 *>(saddr), t.sc);
  XE_GMEM_LOAD_BLOCK512_LANE<0>::copy(kv, off, t.r[0]);
  XE_GMEM_LOAD_BLOCK512_LANE<1>::copy(kv, off, t.r[1]);
  XE_GMEM_LOAD_BLOCK512_LANE<2>::copy(kv, off, t.r[2]);
  XE_GMEM_LOAD_BLOCK512_LANE<3>::copy(kv, off, t.r[3]);
  XE_GMEM_LOAD_BLOCK512_LANE<4>::copy(kv, off, t.r[4]);
  XE_GMEM_LOAD_BLOCK512_LANE<5>::copy(kv, off, t.r[5]);
  XE_GMEM_LOAD_BLOCK512_LANE<6>::copy(kv, off, t.r[6]);
  XE_GMEM_LOAD_BLOCK512_LANE<7>::copy(kv, off, t.r[7]);
  ld_load_bf16_rope(kv + 528, off, t.rope);
}

// Transpose 8-key scale bytes from [dword e][lane = key] to [chunk c][8 keys],
// zeroing invalid key scales.
HSPLIT_INLINE u32x2 ld_scales_by_chunk(const u32x4 &sc, uint32_t mask) {
  u32x4 src;
  for (int e = 0; e < 4; ++e)
    src[e] = sc[e] & mask;
  u32x2 out{};
  XE_TRANSPOSE_U8_8x16::copy(src, out);
  return out;
}

// Native cute::XE_BDPAS_TT conversion of chunks C and C+1 under per-key mask.
template <int C>
HSPLIT_INLINE void
ld_bdpas_chunk2(const u32x8 &r0, const u32x8 &r1, const u32x8 &r2,
                const u32x8 &r3, const u32x8 &r4, const u32x8 &r5,
                const u32x8 &r6, const u32x8 &r7, const u32x2 &sct,
                const Fp8DequantSelectors &sel, uint32_t mask, uint32_t dst) {
  MmaVDeq::AVector pka{}, pkb{};
  XE_PACK_MASKED_ROWS_2x4GRF<C * 32>::copy(r0, r1, r2, r3, r4, r5, r6, r7, mask,
                                           pka, pkb);
  MmaVDeq::DVector cva0{}, cva1{}, cvb0{}, cvb1{};
  MmaVDeq::fma(cva0, pka, sel.lo, sct, sel.unit_scale, uint16_t(C * 8), 0);
  MmaVDeq::fma(cva1, pka, sel.hi, sct, sel.unit_scale, uint16_t(C * 8), 0);
  MmaVDeq::fma(cvb0, pkb, sel.lo, sct, sel.unit_scale, uint16_t((C + 1) * 8),
               0);
  MmaVDeq::fma(cvb1, pkb, sel.hi, sct, sel.unit_scale, uint16_t((C + 1) * 8),
               0);
#if defined(__SYCL_DEVICE_ONLY__)
  const auto cva = __builtin_shufflevector(cva0, cva1, 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
  const auto cvb = __builtin_shufflevector(cvb0, cvb1, 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
  XE_SLM_STORE_BLOCK<512, C * 2048>::copy(cva, dst);
  XE_SLM_STORE_BLOCK<512, (C + 1) * 2048>::copy(cvb, dst);
#else
  (void)cva0;
  (void)cva1;
  (void)cvb0;
  (void)cvb1;
  (void)dst;
#endif
}

template <int C = 0, int CEnd = 16, bool PinDst = true>
HSPLIT_INLINE void ld_bdpas_all(const u32x8 (&r)[8], const u32x2 &sct,
                                const Fp8DequantSelectors &sel, uint32_t mask,
                                uint32_t dst) {
  const uint32_t dst_p = PinDst ? pin_slm_addr(dst) : dst;
  ld_bdpas_chunk2<C>(r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], sct, sel,
                     mask, dst_p);
  if constexpr (C + 2 < CEnd)
    ld_bdpas_all<C + 2, CEnd, false>(r, sct, sel, mask, dst_p);
}

// Native cute::XE_BDPAS_TT MXFP4 conversion of paired chunks (C, C+4) under
// per-key mask.
template <int C, class RowVec>
HSPLIT_INLINE void ld_bdpas_mxfp4_pair(const RowVec (&r)[8], const u32x2 &sct,
                                       const Mxfp4DequantSelectors &sel4,
                                       uint32_t mask, uint32_t dst) {
#if defined(__SYCL_DEVICE_ONLY__)
  MmaVDeq4::AVector pka{};
  XE_PACK_MASKED_MXFP4_PAIR<C * 16>::copy(r[0], r[1], r[2], r[3], r[4], r[5],
                                          r[6], r[7], mask, pka);
  MmaVDeq4::DVector cva0{}, cva1{}, cvb0{}, cvb1{};
  MmaVDeq4::fma(cva0, pka, sel4.q[0], sct, sel4.unit_scale, uint16_t(C * 8), 0);
  MmaVDeq4::fma(cva1, pka, sel4.q[1], sct, sel4.unit_scale, uint16_t(C * 8), 0);
  MmaVDeq4::fma(cvb0, pka, sel4.q[2], sct, sel4.unit_scale, uint16_t(C * 8), 0);
  MmaVDeq4::fma(cvb1, pka, sel4.q[3], sct, sel4.unit_scale, uint16_t(C * 8), 0);
  const auto cva = __builtin_shufflevector(cva0, cva1, 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
  const auto cvb = __builtin_shufflevector(cvb0, cvb1, 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
  XE_SLM_STORE_BLOCK<512, C * 2048>::copy(cva, dst);
  XE_SLM_STORE_BLOCK<512, (C + 4) * 2048>::copy(cvb, dst);
#else
  (void)r;
  (void)sct;
  (void)sel4;
  (void)mask;
  (void)dst;
#endif
}

template <class RowVec>
HSPLIT_INLINE void ld_bdpas_mxfp4_all(const RowVec (&r)[8], const u32x2 &sct,
                                      const Mxfp4DequantSelectors &sel4,
                                      uint32_t mask, uint32_t dst) {
  const uint32_t dst_p = pin_slm_addr(dst);
  ld_bdpas_mxfp4_pair<0>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<1>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<2>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<3>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<8>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<9>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<10>(r, sct, sel4, mask, dst_p);
  ld_bdpas_mxfp4_pair<11>(r, sct, sel4, mask, dst_p);
}

// Pack and store 8 BF16 row slices (NumChunks x 32 BF16, paired 2 chunks at a
// time) directly into BF16 SLM with zero intermediate GRF shuffles.
template <int BaseC, int LocalC = 0, int NumChunks = 8, class RowVec>
HSPLIT_INLINE void ld_bf16_half_to_slm(const RowVec (&r)[8], uint32_t mask,
                                       uint32_t dst) {
  static_assert(NumChunks % 2 == 0, "NumChunks must be even");
  XE_PACK_MASKED_BF16_2CHUNKS_TO_SLM<
      LocalC * 64, (LocalC + 1) * 64, (BaseC + LocalC) * 2048,
      (BaseC + LocalC + 1) * 2048>::copy(r[0], r[1], r[2], r[3], r[4], r[5],
                                         r[6], r[7], mask, dst);
  if constexpr (LocalC + 2 < NumChunks)
    ld_bf16_half_to_slm<BaseC, LocalC + 2, NumChunks>(r, mask, dst);
}

// ---- QK role primitives ----------------------------------------------------

template <uint32_t Chunks = kChunks> struct QkThread {
  u32x8 q[Chunks * 2u]; // [16-D slice][8 D-pairs][lane = head]
  f32x8 s[4];           // [4 key blocks][8 keys][lane = head]
};

template <uint32_t Chunks = kChunks>
HSPLIT_INLINE void q_load(QkThread<Chunks> &t, uint64_t base) {
  using Op = cute::XE_LOAD_2D_TRANSPOSE<32, 16, 16>;
  using Traits = cute::Copy_Traits<Op, cute::Int<1>, cute::Int<0>, uint32_t,
                                   cute::Stride<cute::Int<0>, cute::Int<0>>>;
  constexpr int kU32Width = int(Chunks * 16u);
  auto gQ = cute::make_tensor(
      cute::make_gmem_ptr(reinterpret_cast<const uint32_t *>(base)),
      cute::make_shape(16, kU32Width),
      cute::make_stride(kU32Width, cute::Int<1>{}));
  Traits tr(gQ);
  tr.template update_payload<32>(cute::make_coord(0, 0));
  cute::for_each(cute::make_int_sequence<int(Chunks)>{}, [&](auto m_c) {
    constexpr int m = decltype(m_c)::value;
    u32x16 v{};
    XE_LOAD_2D_TRANSPOSE_EXT<32, 16, 16, cute::XeLoadCachePolicy::kDefault,
                             m * 16, 0>::copy(tr.payload,
                                              reinterpret_cast<uint32_t *>(&v));
    CUTE_UNROLL
    for (int e = 0; e < 8; ++e) {
      t.q[2 * m][e] = v[e];
      t.q[2 * m + 1][e] = v[8 + e];
    }
  });
}

using Bf16x16 = cute::intel::vector_t<cute::bfloat16_t, 16>;

template <int C>
HSPLIT_INLINE void qk_block(f32x8 &acc, const u32x8 &q0, const u32x8 &q1,
                            const Bf16x16 &k) {
  auto &d_vec = *reinterpret_cast<MmaPV::DVector *>(&acc);
#if defined(__SYCL_DEVICE_ONLY__)
  const MmaPV::AVector ka =
      __builtin_shufflevector(k, k, 0, 1, 2, 3, 4, 5, 6, 7);
  const MmaPV::AVector kb =
      __builtin_shufflevector(k, k, 8, 9, 10, 11, 12, 13, 14, 15);
  if constexpr (C == 0) {
    MmaPV::fma(d_vec, ka, q0);
    MmaPV::fma(d_vec, kb, q1, d_vec);
  } else {
    MmaPV::fma(d_vec, ka, q0, d_vec);
    MmaPV::fma(d_vec, kb, q1, d_vec);
  }
#else
  (void)q0;
  (void)q1;
  (void)d_vec;
  (void)k;
#endif
}

template <int C, uint32_t Chunks = kChunks>
HSPLIT_INLINE void qk_chunk(QkThread<Chunks> &t, uint32_t kbase,
                            const Bf16x16 &k0, const Bf16x16 &k1,
                            const Bf16x16 &k2, const Bf16x16 &k3) {
  Bf16x16 n0{}, n1{}, n2{}, n3{};
  if constexpr (C + 1 < int(Chunks)) {
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048>::copy(kbase, n0);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 512>::copy(kbase, n1);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 1024>::copy(kbase, n2);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 1536>::copy(kbase, n3);
  }
  fence_sw();
  qk_block<C>(t.s[0], t.q[2 * C], t.q[2 * C + 1], k0);
  qk_block<C>(t.s[1], t.q[2 * C], t.q[2 * C + 1], k1);
  qk_block<C>(t.s[2], t.q[2 * C], t.q[2 * C + 1], k2);
  qk_block<C>(t.s[3], t.q[2 * C], t.q[2 * C + 1], k3);
  if constexpr (C + 1 < int(Chunks))
    qk_chunk<C + 1, Chunks>(t, kbase, n0, n1, n2, n3);
}

// V3.2 QK over 18 chunks: 4 FP8 scale groups of 4 chunks (128 D each) scaled
// in FP32 via XE_SCALE_ACC_ROW_F32x8, followed by 2 unscaled BF16 RoPE chunks.
template <int C = 0, bool PreloadScale = false>
HSPLIT_INLINE void qk_chunk_v32(QkThread<kChunks576> &t, f32x8 (&tmp)[4],
                                uint32_t kbase_p, uint32_t kscale_p,
                                const Bf16x16 &k0, const Bf16x16 &k1,
                                const Bf16x16 &k2, const Bf16x16 &k3) {
  Bf16x16 n0{}, n1{}, n2{}, n3{};
  if constexpr (C + 1 < int(kChunks576)) {
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048>::copy(kbase_p, n0);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 512>::copy(kbase_p, n1);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 1024>::copy(kbase_p, n2);
    XE_SLM_LOAD_BLOCK<512, (C + 1) * 2048 + 1536>::copy(kbase_p, n3);
  }
  fence_sw();
  if constexpr (C < 16) {
    constexpr int kLocal = C & 3;
    constexpr int G = C >> 2;
    u32x4 sc{};
    if constexpr (kLocal == 3 && PreloadScale)
      XE_SLM_LOAD_BLOCK<256, G * 256>::copy(kscale_p, sc);
    qk_block<kLocal>(tmp[0], t.q[2 * C], t.q[2 * C + 1], k0);
    qk_block<kLocal>(tmp[1], t.q[2 * C], t.q[2 * C + 1], k1);
    qk_block<kLocal>(tmp[2], t.q[2 * C], t.q[2 * C + 1], k2);
    qk_block<kLocal>(tmp[3], t.q[2 * C], t.q[2 * C + 1], k3);
    if constexpr (kLocal == 3) {
      if constexpr (!PreloadScale)
        XE_SLM_LOAD_BLOCK<256, G * 256>::copy(kscale_p, sc);
      XE_SCALE_ACC_ROW_F32x8<G == 0, 0>::apply(t.s[0], tmp[0], sc);
      XE_SCALE_ACC_ROW_F32x8<G == 0, 1>::apply(t.s[1], tmp[1], sc);
      XE_SCALE_ACC_ROW_F32x8<G == 0, 2>::apply(t.s[2], tmp[2], sc);
      XE_SCALE_ACC_ROW_F32x8<G == 0, 3>::apply(t.s[3], tmp[3], sc);
    }
  } else {
    qk_block<1>(t.s[0], t.q[2 * C], t.q[2 * C + 1], k0);
    qk_block<1>(t.s[1], t.q[2 * C], t.q[2 * C + 1], k1);
    qk_block<1>(t.s[2], t.q[2 * C], t.q[2 * C + 1], k2);
    qk_block<1>(t.s[3], t.q[2 * C], t.q[2 * C + 1], k3);
  }
  if constexpr (C + 1 < int(kChunks576))
    qk_chunk_v32<C + 1, PreloadScale>(t, tmp, kbase_p, kscale_p, n0, n1, n2,
                                      n3);
}

// Compute 32-key binary-tree max first, then publish S and softmax metadata.
HSPLIT_INLINE void qk_handoff(const f32x8 *s, float &ref, float &tmax,
                              float sm2, float tau, bool first, uint32_t pbase,
                              uint32_t j) {
  float m[32];
  for (int kb = 0; kb < 4; ++kb)
    for (int e = 0; e < 8; ++e)
      m[kb * 8 + e] = s[kb][e];
  for (int n = 32; n > 1; n /= 2)
    for (int i = 0; i < n / 2; ++i)
      m[i] = sycl::fmax(m[2 * i], m[2 * i + 1]);
  const float tm = m[0] * sm2;
  tmax = sycl::fmax(tmax, tm);
  const bool up = tm > ref;
  const float nref = up ? (tm + tau) : ref;
  const float fac = up ? sycl::native::exp2(ref - nref) : 1.0f;
  const uint32_t moved = (up && !first) ? 1u : 0u;
  ref = nref;
  for (int kb = 0; kb < 4; ++kb)
    XE_SLM_STORE_BLOCK<512>::copy(s[kb], pbase + kSOff + j * 2048u +
                                             uint32_t(kb) * 512u);
  XE_SLM_STORE_BLOCK<64>::copy(nref, pbase + kRefOff + j * 64u);
  XE_SLM_STORE_BLOCK<64>::copy(fac, pbase + kFacOff + j * 64u);
  XE_SLM_STORE_BLOCK<64>::copy(moved, pbase + kFacOff + 256u + j * 64u);
  XE_SLM_STORE_BLOCK<64>::copy(tmax, pbase + kMaxOff + j * 64u);
}

// ---- PV role primitives ----------------------------------------------------

HSPLIT_INLINE void pv_softmax(float &l, float sm2, bool last, uint32_t pbase,
                              uint32_t i, uint32_t lane) {
  const uint32_t j = i >> 1;
  const uint32_t kh = i & 1u;
  const uint32_t sbase = pbase + kSOff + j * 2048u + kh * 1024u;
  f32x8 sa, sb;
  XE_SLM_LOAD_BLOCK<512, 0>::copy(sbase, sa);
  XE_SLM_LOAD_BLOCK<512, 512>::copy(sbase, sb);
  float nref, fac;
  XE_SLM_LOAD_BLOCK<64>::copy(pbase + kRefOff + j * 64u, nref);
  XE_SLM_LOAD_BLOCK<64>::copy(pbase + kFacOff + j * 64u, fac);
  float p[16];
  float a0 = 0.0f;
  float a1 = 0.0f;
  for (int e = 0; e < 8; ++e) {
    p[e] = sycl::native::exp2(sa[e] * sm2 - nref);
    a0 += p[e];
    p[8 + e] = sycl::native::exp2(sb[e] * sm2 - nref);
    a1 += p[8 + e];
  }
  l = l * fac + (a0 + a1);
  u32x8 pk;
  XE_PACK_F32x16_TO_BF16_VNNI::copy(p, pk);
  XE_SLM_STORE_SCATTERED<32>::copy(pk,
                                   pbase + kh * 2048u + (16u * j + lane) * 32u);
  if (last)
    XE_SLM_STORE_BLOCK<64>::copy(l, pbase + kInvOff + i * 64u);
}

// V3.2 PV softmax: computes unscaled row sums `l`, then writes 4 scale-group
// copies of P (each multiplied in FP32 by the group's per-key scale before
// packing to BF16) using compact Heads-sized copy strides.
template <uint32_t Heads, bool PreloadScales = false>
HSPLIT_INLINE void pv_softmax_v32(float &l, float sm2, bool last,
                                  uint32_t pbase, uint32_t pmeta,
                                  uint32_t ksc_base, uint32_t i, uint32_t lane,
                                  sycl::sub_group sub) {
  constexpr uint32_t kPCopyB = Heads * 64u;
  constexpr uint32_t kPKhB = kPCopyB / 2u;
  const uint32_t j = i >> 1;
  const uint32_t kh = i & 1u;
  const uint32_t sbase = pmeta + kSOff + j * 2048u + kh * 1024u;
  f32x8 sa, sb;
  XE_SLM_LOAD_BLOCK<512, 0>::copy(sbase, sa);
  XE_SLM_LOAD_BLOCK<512, 512>::copy(sbase, sb);
  float nref, fac;
  XE_SLM_LOAD_BLOCK<64>::copy(pmeta + kRefOff + j * 64u, nref);
  XE_SLM_LOAD_BLOCK<64>::copy(pmeta + kFacOff + j * 64u, fac);
  float sc0[4], sc1[4];
  const auto load_scales = [&](uint32_t g) {
    XE_SLM_LOAD_BLOCK<64>::copy(ksc_base + g * 256u + kh * 128u, sc0[g]);
    XE_SLM_LOAD_BLOCK<64>::copy(ksc_base + g * 256u + kh * 128u + 64u, sc1[g]);
  };
  if constexpr (PreloadScales) {
    CUTE_UNROLL
    for (uint32_t g = 0u; g < 4u; ++g)
      load_scales(g);
  }
  float p[16];
  float a0 = 0.0f;
  float a1 = 0.0f;
  for (int e = 0; e < 8; ++e) {
    p[e] = sycl::native::exp2(sa[e] * sm2 - nref);
    a0 += p[e];
    p[8 + e] = sycl::native::exp2(sb[e] * sm2 - nref);
    a1 += p[8 + e];
  }
  l = l * fac + (a0 + a1);
  if (last)
    XE_SLM_STORE_BLOCK<64>::copy(l, pmeta + kInvOff + i * 64u);
  CUTE_UNROLL
  for (uint32_t g = 0u; g < 4u; ++g) {
    if constexpr (!PreloadScales)
      load_scales(g);
    float ps[16];
    CUTE_UNROLL
    for (int e = 0; e < 8; ++e) {
      ps[e] = p[e] * sycl::select_from_group(sub, sc0[g], uint32_t(e));
      ps[8 + e] = p[8 + e] * sycl::select_from_group(sub, sc1[g], uint32_t(e));
    }
    u32x8 pk;
    XE_PACK_F32x16_TO_BF16_VNNI::copy(ps, pk);
    XE_SLM_STORE_SCATTERED<32>::copy(pk, pbase + g * kPCopyB + kh * kPKhB +
                                             (16u * j + lane) * 32u);
  }
}

template <int Off0, int Off1>
HSPLIT_INLINE void vt_load(uint32_t base, u32x16 &vt) {
  u32x8 ka{}, kb{};
  XE_SLM_LOAD_BLOCK<512, Off0>::copy(base, ka);
  XE_SLM_LOAD_BLOCK<512, Off1>::copy(base, kb);
  XE_INTERLEAVE_BF16_VNNI::copy(ka, kb, vt);
}

struct PvThread {
  u32x16 vt[2][2];
  Bf16x16 pk[2][4];
  f32x8 o[32];
};

using StoreO2D =
    cute::XE_STORE_2D<16, 8, 32, cute::XeStoreCachePolicy::kUC_WB_UC>;
using StoreO2DTraits =
    cute::Copy_Traits<StoreO2D, cute::Int<1>, cute::Int<0>, cutlass::bfloat16_t,
                      cute::Stride<cute::Int<0>, cute::Int<0>>>;

HSPLIT_INLINE void pv_zero(PvThread &t) {
  CUTE_UNROLL
  for (int n = 0; n < 32; ++n)
    zero_f32_grf8(t.o[n]);
}

template <int N>
HSPLIT_INLINE void pv_block(f32x8 &acc, const u32x16 &v0, const u32x16 &v1,
                            const Bf16x16 &p0, const Bf16x16 &p1) {
  constexpr int kBByteOff = (N & 1) * 32;
  constexpr int kHalf = (N >> 2) & 1;
  auto &d_vec = *reinterpret_cast<MmaPV::DVector *>(&acc);
#if defined(__SYCL_DEVICE_ONLY__)
  MmaPV::AVector pa0, pa1;
  if constexpr (kHalf == 0) {
    pa0 = __builtin_shufflevector(p0, p0, 0, 1, 2, 3, 4, 5, 6, 7);
    pa1 = __builtin_shufflevector(p1, p1, 0, 1, 2, 3, 4, 5, 6, 7);
  } else {
    pa0 = __builtin_shufflevector(p0, p0, 8, 9, 10, 11, 12, 13, 14, 15);
    pa1 = __builtin_shufflevector(p1, p1, 8, 9, 10, 11, 12, 13, 14, 15);
  }
  MmaPV::fma<kBByteOff>(d_vec, pa0, v0, d_vec);
  MmaPV::fma<kBByteOff>(d_vec, pa1, v1, d_vec);
#else
  (void)d_vec;
  (void)v0;
  (void)v1;
  (void)p0;
  (void)p1;
#endif
}

// Half-D PV DPAS (HalfD=0 -> d[0..31], HalfD=1 -> d[32..63]) so second-half
// V^T SLM loads overlap with the first 32 PV DPAS instructions.
template <int HalfD, int Hg = 0> HSPLIT_INLINE void pv_all_half(PvThread &t) {
  constexpr int o0 = Hg * 4 + HalfD * 2;
  pv_block<o0 + 0>(t.o[o0 + 0], t.vt[0][HalfD], t.vt[1][HalfD],
                   t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  pv_block<o0 + 1>(t.o[o0 + 1], t.vt[0][HalfD], t.vt[1][HalfD],
                   t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  if constexpr (Hg + 1 < 8)
    pv_all_half<HalfD, Hg + 1>(t);
}

// Single head-group (Hg = 0..7) PV DPAS (4 O tiles = 8 native XE_DPAS_TT).
template <int Hg> HSPLIT_INLINE void pv_hg(PvThread &t) {
  pv_block<Hg * 4 + 0>(t.o[Hg * 4 + 0], t.vt[0][0], t.vt[1][0],
                       t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  pv_block<Hg * 4 + 1>(t.o[Hg * 4 + 1], t.vt[0][0], t.vt[1][0],
                       t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  pv_block<Hg * 4 + 2>(t.o[Hg * 4 + 2], t.vt[0][1], t.vt[1][1],
                       t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  pv_block<Hg * 4 + 3>(t.o[Hg * 4 + 3], t.vt[0][1], t.vt[1][1],
                       t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
}

template <int N = 0>
HSPLIT_INLINE void pv_rescale(PvThread &t, const u32x8 &fb) {
  XE_MUL_ROW_SCALE_F32x8<N / 4>::apply(t.o[N], fb);
  if constexpr (N + 1 < 32)
    pv_rescale<N + 1>(t, fb);
}

// Direct 2D block O store for head-group Hg using embedded (XImm, YImm)
// offsets.
template <int Hg, bool Bypass = false>
HSPLIT_INLINE void pv_finish_b2d_one(PvThread &t, const f32x4 &inv,
                                     const StoreO2DTraits &o_tr) {
  constexpr auto policy =
      Bypass ? cute::XeStoreCachePolicy::kUC_UC_UC : StoreO2D::StoreCachePolicy;
  XE_MUL_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 0], inv);
  XE_MUL_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 1], inv);
  Bf16x16 tl{};
  XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[Hg * 4 + 0], t.o[Hg * 4 + 1], tl);
  XE_STORE_2D_EXT<16, 8, 32, policy, 0, Hg * 8>::copy(
      o_tr.payload, reinterpret_cast<const cutlass::bfloat16_t *>(&tl));

  XE_MUL_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 2], inv);
  XE_MUL_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 3], inv);
  Bf16x16 tr{};
  XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[Hg * 4 + 2], t.o[Hg * 4 + 3], tr);
  XE_STORE_2D_EXT<16, 8, 32, policy, 32, Hg * 8>::copy(
      o_tr.payload, reinterpret_cast<const cutlass::bfloat16_t *>(&tr));
}

template <uint32_t Heads = kHeads>
HSPLIT_INLINE StoreO2DTraits make_o_store_traits(uint64_t tok_obase,
                                                 uint32_t col_x) {
  auto gO = cute::make_tensor(
      cute::make_gmem_ptr(reinterpret_cast<cutlass::bfloat16_t *>(tok_obase)),
      cute::make_shape(int(Heads), int(kD)),
      cute::make_stride(int(kD), cute::Int<1>{}));
  StoreO2DTraits tr(gO);
  tr.template update_payload<16>(cute::make_coord(0, int(col_x)));
  return tr;
}

HSPLIT_INLINE void pv_finish_b2d(PvThread &t, const f32x4 &inv,
                                 uint64_t tok_obase, uint32_t col_x) {
  const StoreO2DTraits o_tr = make_o_store_traits(tok_obase, col_x);
  pv_finish_b2d_one<0>(t, inv, o_tr);
  pv_finish_b2d_one<1>(t, inv, o_tr);
  pv_finish_b2d_one<2>(t, inv, o_tr);
  pv_finish_b2d_one<3>(t, inv, o_tr);
  pv_finish_b2d_one<4>(t, inv, o_tr);
  pv_finish_b2d_one<5>(t, inv, o_tr);
  pv_finish_b2d_one<6>(t, inv, o_tr);
  pv_finish_b2d_one<7>(t, inv, o_tr);
}

// 1-group software-pipelined last-tile PV + O epilogue: runs DPAS(Hg+1) before
// scaling/converting/storing Hg, hiding both DPAS->mul RAW latency and 7/8 of
// the 2D block O stores behind the final tile's PV DPAS stream.
template <int Hg, bool Bypass>
HSPLIT_INLINE void pv_all_and_finish_b2d_step(PvThread &t, const f32x4 &inv,
                                              const StoreO2DTraits &o_tr) {
  pv_hg<Hg + 1>(t);
  pv_finish_b2d_one<Hg, Bypass>(t, inv, o_tr);
  if constexpr (Hg + 1 < 7)
    pv_all_and_finish_b2d_step<Hg + 1, Bypass>(t, inv, o_tr);
}

template <bool Bypass>
HSPLIT_INLINE void pv_all_and_finish_b2d(PvThread &t, const f32x4 &inv,
                                         uint64_t tok_obase, uint32_t col_x) {
  const StoreO2DTraits o_tr = make_o_store_traits(tok_obase, col_x);
  pv_hg<0>(t);
  pv_all_and_finish_b2d_step<0, Bypass>(t, inv, o_tr);
  pv_finish_b2d_one<7, Bypass>(t, inv, o_tr);
}

template <int N = 0>
HSPLIT_INLINE void pv_publish(const PvThread &t, uint32_t addr) {
  const uint32_t addr_p = (N == 0) ? pin_slm_addr(addr) : addr;
  XE_SLM_STORE_BLOCK<512, N * 512>::copy(t.o[N], addr_p);
  if constexpr (N + 1 < 32)
    pv_publish<N + 1>(t, addr_p);
}

template <int Hg = 0>
HSPLIT_INLINE void pv_merge(PvThread &t, uint32_t addr, const f32x4 &f0,
                            const f32x4 &f1) {
  const uint32_t addr_p = (Hg == 0) ? pin_slm_addr(addr) : addr;
  f32x8 mg0{}, mg1{}, mg2{}, mg3{};
  XE_SLM_LOAD_BLOCK<512, (Hg * 4 + 0) * 512>::copy(addr_p, mg0);
  XE_SLM_LOAD_BLOCK<512, (Hg * 4 + 1) * 512>::copy(addr_p, mg1);
  XE_SLM_LOAD_BLOCK<512, (Hg * 4 + 2) * 512>::copy(addr_p, mg2);
  XE_SLM_LOAD_BLOCK<512, (Hg * 4 + 3) * 512>::copy(addr_p, mg3);
  XE_MERGE_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 0], mg0, f0, f1);
  XE_MERGE_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 1], mg1, f0, f1);
  XE_MERGE_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 2], mg2, f0, f1);
  XE_MERGE_ROW_SCALE_F32x8<Hg>::apply(t.o[Hg * 4 + 3], mg3, f0, f1);
  if constexpr (Hg + 1 < 8)
    pv_merge<Hg + 1>(t, addr_p, f0, f1);
}

// ---- Narrow-head (Heads in {16, 32}) PV primitives -------------------------
// Each PV SG owns kDStrips = 64 / Heads consecutive 64-D strips across all
// kHGroups = Heads / 8 head groups -> always 32 O tiles (256 GRFs) and 64 DPAS.

template <int Hg, int OBase, int HalfD>
HSPLIT_INLINE void pv_hg_narrow_half(PvThread &t) {
  pv_block<Hg * 4 + HalfD * 2 + 0>(t.o[OBase + Hg * 4 + HalfD * 2 + 0],
                                   t.vt[0][HalfD], t.vt[1][HalfD],
                                   t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
  pv_block<Hg * 4 + HalfD * 2 + 1>(t.o[OBase + Hg * 4 + HalfD * 2 + 1],
                                   t.vt[0][HalfD], t.vt[1][HalfD],
                                   t.pk[0][Hg >> 1], t.pk[1][Hg >> 1]);
}

template <uint32_t Heads, int DStrip, int HalfD>
HSPLIT_INLINE void pv_strip_narrow_half(PvThread &t) {
  constexpr int kHGroups = int(Heads / 8u);
  constexpr int kOBase = DStrip * kHGroups * 4;
  cute::for_each(cute::make_int_sequence<kHGroups>{}, [&](auto hg_c) {
    constexpr int hg = decltype(hg_c)::value;
    pv_hg_narrow_half<hg, kOBase, HalfD>(t);
  });
}

template <uint32_t Heads>
HSPLIT_INLINE void pv_rescale_narrow(PvThread &t, const u32x8 &fb) {
  constexpr int kDStrips = int(64u / Heads);
  constexpr int kHGroups = int(Heads / 8u);
  cute::for_each(cute::make_int_sequence<kDStrips>{}, [&](auto ds_c) {
    constexpr int ds = decltype(ds_c)::value;
    cute::for_each(cute::make_int_sequence<kHGroups>{}, [&](auto hg_c) {
      constexpr int hg = decltype(hg_c)::value;
      constexpr int o_base = (ds * kHGroups + hg) * 4;
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 0], fb);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 1], fb);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 2], fb);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 3], fb);
    });
  });
}

template <uint32_t Heads>
HSPLIT_INLINE void pv_finish_b2d_narrow(PvThread &t, const f32x4 &inv,
                                        uint64_t tok_obase, uint32_t pv_id) {
  constexpr int kDStrips = int(64u / Heads);
  constexpr int kHGroups = int(Heads / 8u);
  const uint32_t col_x0 = pv_id * uint32_t(kDStrips) * 64u;
  const StoreO2DTraits o_tr = make_o_store_traits<Heads>(tok_obase, col_x0);
  cute::for_each(cute::make_int_sequence<kDStrips>{}, [&](auto ds_c) {
    constexpr int ds = decltype(ds_c)::value;
    cute::for_each(cute::make_int_sequence<kHGroups>{}, [&](auto hg_c) {
      constexpr int hg = decltype(hg_c)::value;
      constexpr int o_base = (ds * kHGroups + hg) * 4;
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 0], inv);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 1], inv);
      Bf16x16 tl{};
      XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[o_base + 0], t.o[o_base + 1], tl);
      XE_STORE_2D_EXT<
          16, 8, 32, cute::XeStoreCachePolicy::kUC_WB_UC, ds * 64,
          hg * 8>::copy(o_tr.payload,
                        reinterpret_cast<const cutlass::bfloat16_t *>(&tl));

      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 2], inv);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 3], inv);
      Bf16x16 tr{};
      XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[o_base + 2], t.o[o_base + 3], tr);
      XE_STORE_2D_EXT<
          16, 8, 32, cute::XeStoreCachePolicy::kUC_WB_UC, ds * 64 + 32,
          hg * 8>::copy(o_tr.payload,
                        reinterpret_cast<const cutlass::bfloat16_t *>(&tr));
    });
  });
}

// Store normalized partial O tiles with explicit FP32 -> BF16 narrowing
// (matching main's Split-KV BF16 o_accum contract) directly into Split-K2's
// [hb, chunk:16, head:16, col:32] layout via contiguous 512 B block stores.
template <uint32_t Heads>
HSPLIT_INLINE void pv_finish_splitk_narrow(PvThread &t, const f32x4 &inv,
                                           uint64_t opart_slot,
                                           uint32_t pv_id) {
  constexpr int kDStrips = int(64u / Heads);
  constexpr int kHGroups = int(Heads / 8u);
  cute::for_each(cute::make_int_sequence<kDStrips>{}, [&](auto ds_c) {
    constexpr int ds = decltype(ds_c)::value;
    const uint32_t chunk0 = (pv_id * uint32_t(kDStrips) + uint32_t(ds)) * 2u;
    cute::for_each(cute::make_int_sequence<kHGroups>{}, [&](auto hg_c) {
      constexpr int hg = decltype(hg_c)::value;
      constexpr int hb = hg >> 1;
      constexpr int h_half = hg & 1;
      constexpr int o_base = (ds * kHGroups + hg) * 4;
      const uint64_t dst0 =
          opart_slot + (uint64_t(hb) * 8192ull + uint64_t(chunk0) * 512ull +
                        uint64_t(h_half * 8) * 32ull) *
                           2ull;

      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 0], inv);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 1], inv);
      Bf16x16 tl{};
      XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[o_base + 0], t.o[o_base + 1], tl);
      XE_GMEM_STORE_BLOCK<512, false>::copy(tl, dst0);

      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 2], inv);
      XE_MUL_ROW_SCALE_F32x8<hg>::apply(t.o[o_base + 3], inv);
      Bf16x16 tr{};
      XE_PACK_2xF32x8_TO_BF16_8x32::copy(t.o[o_base + 2], t.o[o_base + 3], tr);
      XE_GMEM_STORE_BLOCK<512, false>::copy(tr, dst0 + 1024ull);
    });
  });
}

} // namespace bf16_hsplit
} // namespace FLASH_NAMESPACE
