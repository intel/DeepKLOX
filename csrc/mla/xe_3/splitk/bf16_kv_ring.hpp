/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../common/collective_roles.hpp"

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>

// BF16-KV-ring SLM layout, fused MXFP8 -> BF16 dequant vISA micro-kernels, and
// KvPolicy used exclusively by splitk/ (bf16_splitk).

namespace FLASH_NAMESPACE {
namespace splitk {

using namespace common;
using namespace FLASH_NAMESPACE::cute_ext;

// Native BF16 KV 96 KiB per-half SLM layout (dequant-once KV -> BF16 ring).
inline constexpr uint32_t kSlmBf16KVHalfChunks = 2u * kChunks; // 32
inline constexpr uint32_t kSlmBf16KVHalfChunkBytes =
    kTile * (kScaleGroup / 2u) * kBf16Bytes; // 1024 B
inline constexpr uint32_t kSlmBf16KVSlotBytes =
    kSlmBf16KVHalfChunks * kSlmBf16KVHalfChunkBytes; // 32,768 B

inline constexpr uint32_t kSlmBf16KV0 = 0;
inline constexpr uint32_t kSlmBf16Mask0 =
    kSlmBf16KV0 + kRingSlots * kSlmBf16KVSlotBytes;
inline constexpr uint32_t kSlmBf16S0 =
    kSlmBf16Mask0 + kRingSlots * kSlmMaskSlotBytes;
inline constexpr uint32_t kSlmBf16P0 =
    kSlmBf16S0 + kSlmSSgStride * kHeadBlocks + kSlmSGuardBytes;
inline constexpr uint32_t kSlmBf16F0 = kSlmBf16P0 + kRingSlots * kSlmPSlotBytes;
inline constexpr uint32_t kSlmBf16N = kSlmBf16F0 + kRingSlots * kHeadF32Bytes;
inline constexpr uint32_t kSlmBf16FFlag0 = kSlmBf16N + kHeadF32Bytes;
inline constexpr uint32_t kSlmBf16EpiPriv =
    slm_align_up(kSlmBf16Mask0, kSlmAlign512);

static_assert(kSlmBf16EpiPriv >= kPvSgs * kSlmPoF32PvStride);
static_assert(kSlmBf16EpiPriv + kPvSgs * kSlmEpiStride <= kSlmBf16P0);
static_assert(kSlmBf16FFlag0 + kRingSlots * kSlmFFlagSlotBytes <= kSlmPSUM);

struct Bf16SplitKSlmTensors {
  uint8_t *half_ptr;

private:
  CUTLASS_DEVICE auto head_f32(uint32_t off) const {
    return cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<float *>(half_ptr + off)),
        cute::make_layout(
            cute::make_shape(cute::Int<kHeadBlocks>{},
                             cute::Int<kSubgroupSize>{}),
            cute::make_stride(cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
  }

public:
  // BF16 KV ring: [slot:2, hc:32, key:32, elem:16] of bfloat16_t
  CUTLASS_DEVICE auto kv_bf16() const {
    return cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cute::bfloat16_t *>(half_ptr + kSlmBf16KV0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{},
                             cute::Int<kSlmBf16KVHalfChunks>{},
                             cute::Int<kTile>{}, cute::Int<kScaleGroup / 2u>{}),
            cute::make_stride(
                cute::Int<kSlmBf16KVSlotBytes / kBf16Bytes>{},
                cute::Int<kSlmBf16KVHalfChunkBytes / kBf16Bytes>{},
                cute::Int<kScaleGroup / kBf16Bytes>{}, cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto mask() const {
    return cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<uint32_t *>(half_ptr + kSlmBf16Mask0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{}),
            cute::make_stride(cute::Int<kSlmMaskSlotBytes / kU32Bytes>{},
                              cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto fflag() const {
    return cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<uint32_t *>(half_ptr + kSlmBf16FFlag0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{}),
            cute::make_stride(cute::Int<kSlmFFlagSlotBytes / kU32Bytes>{},
                              cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto s_tile() const {
    return cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<float *>(half_ptr + kSlmBf16S0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kHeadBlocks>{}, cute::Int<kRingSlots>{},
                             cute::Int<kSubgroupSize * kTile>{}),
            cute::make_stride(cute::Int<kSlmSSgStride / kF32Bytes>{},
                              cute::Int<kSlmSSlotBytes / kF32Bytes>{},
                              cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto p_tile() const {
    return cute::make_tensor(
        cute::make_smem_ptr(
            reinterpret_cast<cute::bfloat16_t *>(half_ptr + kSlmBf16P0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{},
                             cute::Int<kSubgroupSize * kTile>{}),
            cute::make_stride(cute::Int<kSlmPSlotBytes / kBf16Bytes>{},
                              cute::Int<kSlmPSgStride / kBf16Bytes>{},
                              cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto f_rescale() const {
    return cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<float *>(half_ptr + kSlmBf16F0)),
        cute::make_layout(
            cute::make_shape(cute::Int<kRingSlots>{}, cute::Int<kHeadBlocks>{},
                             cute::Int<kSubgroupSize>{}),
            cute::make_stride(cute::Int<kHeadF32Bytes / kF32Bytes>{},
                              cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto n_norm(bool is_split) const {
    return head_f32(is_split ? kSlmNSplit : kSlmBf16N);
  }
  CUTLASS_DEVICE auto pmref() const { return head_f32(kSlmPMREF); }
  CUTLASS_DEVICE auto psum() const { return head_f32(kSlmPSUM); }
  CUTLASS_DEVICE auto pmax() const { return head_f32(kSlmPMAX); }

  CUTLASS_DEVICE auto po_split_f32() const {
    return cute::make_tensor(
        cute::make_smem_ptr(reinterpret_cast<float *>(half_ptr)),
        cute::make_layout(
            cute::make_shape(cute::Int<kPvSgs>{}, cute::Int<2>{},
                             cute::Int<2>{},
                             cute::Int<kSubgroupSize * kScaleGroup>{}),
            cute::make_stride(
                cute::Int<kSlmPoF32PvStride / kF32Bytes>{},
                cute::Int<(2u * kSlmPoF32ChunkBytes) / kF32Bytes>{},
                cute::Int<kSlmPoF32ChunkBytes / kF32Bytes>{}, cute::Int<1>{})));
  }

  CUTLASS_DEVICE auto epi_priv_split() const {
    return cute::make_tensor(
        cute::make_smem_ptr(half_ptr + kSlmBf16EpiPriv),
        cute::make_layout(
            cute::make_shape(cute::Int<kPvSgs>{},
                             cute::Int<kSlmEpiDataBytes>{}),
            cute::make_stride(cute::Int<kSlmEpiStride>{}, cute::Int<1>{})));
  }
};

namespace detail {

// Software-pipelined native CuTe (cute::XE_BDPAS_TT) dequantization of 8
// gathered MXFP8 KV rows into the 32 KiB BF16 half-chunk SLM ring
// (`[hc:32][key:32][16 D bf16]`). Computes chunk pair 0 before calling
// `before_stores()` (so SLOT_FREE waits overlap with scale transpose + initial
// bdpas), then overlaps each chunk pair's bdpas with the previous pair's 4 SLM
// stores to hide BDPAS->store RAW latency.
template <typename BeforeStoresFn>
CUTLASS_DEVICE void
dequant_kv8_bf16_to_slm(const u32x8 &r0, const u32x8 &r1, const u32x8 &r2,
                        const u32x8 &r3, const u32x8 &r4, const u32x8 &r5,
                        const u32x8 &r6, const u32x8 &r7, const u32x4 &sc,
                        uint32_t row_mask, const Fp8DequantSelectors &sel,
                        uint32_t kv_slm_base, BeforeStoresFn &&before_stores) {
  u32x4 sc_masked{};
  CUTE_UNROLL
  for (int e = 0; e < 4; ++e) {
    sc_masked[e] = sc[e] & row_mask;
  }
  u32x2 sct{};
  XE_TRANSPOSE_U8_8x16::copy(sc_masked, sct);
  // Finish packing both scale GRFs before scheduling the first BDPAS.
  fence_sw();

  auto deq_pair = [&](auto c_tag, MmaVDeq::DVector &d0, MmaVDeq::DVector &d1,
                      MmaVDeq::DVector &d2, MmaVDeq::DVector &d3) {
    constexpr int C = decltype(c_tag)::value;
    MmaVDeq::AVector pka{}, pkb{};
    XE_PACK_MASKED_ROWS_2x4GRF<C * 32>::copy(r0, r1, r2, r3, r4, r5, r6, r7,
                                             row_mask, pka, pkb);
    MmaVDeq::fma(d0, pka, sel.lo, sct, sel.unit_scale, uint16_t(C * 8), 0);
    MmaVDeq::fma(d1, pka, sel.hi, sct, sel.unit_scale, uint16_t(C * 8), 0);
    MmaVDeq::fma(d2, pkb, sel.lo, sct, sel.unit_scale, uint16_t((C + 1) * 8),
                 0);
    MmaVDeq::fma(d3, pkb, sel.hi, sct, sel.unit_scale, uint16_t((C + 1) * 8),
                 0);
  };

  auto store_pair = [&](auto c_tag, const MmaVDeq::DVector &d0,
                        const MmaVDeq::DVector &d1, const MmaVDeq::DVector &d2,
                        const MmaVDeq::DVector &d3) {
    constexpr int C = decltype(c_tag)::value;
    XE_SLM_STORE_BLOCK<256, (2 * C + 0) * 1024>::copy(d0, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 1) * 1024>::copy(d1, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 2) * 1024>::copy(d2, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 3) * 1024>::copy(d3, kv_slm_base);
  };

  MmaVDeq::DVector cur0{}, cur1{}, cur2{}, cur3{};
  MmaVDeq::DVector nxt0{}, nxt1{}, nxt2{}, nxt3{};
  deq_pair(cute::Int<0>{}, cur0, cur1, cur2, cur3);
  before_stores();
  cute::for_each(cute::make_int_sequence<7>{}, [&](auto g_c) {
    constexpr int g = decltype(g_c)::value;
    constexpr int C_prev = 2 * g;
    constexpr int C_next = 2 * (g + 1);
    if constexpr ((g & 1) == 0) {
      deq_pair(cute::Int<C_next>{}, nxt0, nxt1, nxt2, nxt3);
      store_pair(cute::Int<C_prev>{}, cur0, cur1, cur2, cur3);
    } else {
      deq_pair(cute::Int<C_next>{}, cur0, cur1, cur2, cur3);
      store_pair(cute::Int<C_prev>{}, nxt0, nxt1, nxt2, nxt3);
    }
  });
  store_pair(cute::Int<14>{}, nxt0, nxt1, nxt2, nxt3);
}

// Software-pipelined native CuTe (cute::XE_BDPAS_TT) dequantization of 8
// gathered MXFP4 KV rows into the 32 KiB BF16 half-chunk SLM ring.
template <typename BeforeStoresFn>
CUTLASS_DEVICE void dequant_mxfp4_kv8_bf16_to_slm(
    const u32x4 (&r4)[8], const u32x4 &sc, uint32_t row_mask,
    const Mxfp4DequantSelectors &sel4, uint32_t kv_slm_base,
    BeforeStoresFn &&before_stores) {
  u32x4 sc_masked{};
  CUTE_UNROLL
  for (int e = 0; e < 4; ++e) {
    sc_masked[e] = sc[e] & row_mask;
  }
  u32x2 sct{};
  XE_TRANSPOSE_U8_8x16::copy(sc_masked, sct);

  auto deq_pair = [&](auto c_tag, MmaVDeq4::DVector &d0, MmaVDeq4::DVector &d1,
                      MmaVDeq4::DVector &d2, MmaVDeq4::DVector &d3) {
    constexpr int C = decltype(c_tag)::value;
#if defined(__SYCL_DEVICE_ONLY__)
    MmaVDeq4::AVector pka{};
    XE_PACK_MASKED_MXFP4_PAIR<C * 16>::copy(r4[0], r4[1], r4[2], r4[3], r4[4],
                                            r4[5], r4[6], r4[7], row_mask, pka);
    MmaVDeq4::fma(d0, pka, sel4.q[0], sct, sel4.unit_scale, uint16_t(C * 8), 0);
    MmaVDeq4::fma(d1, pka, sel4.q[1], sct, sel4.unit_scale, uint16_t(C * 8), 0);
    MmaVDeq4::fma(d2, pka, sel4.q[2], sct, sel4.unit_scale, uint16_t(C * 8), 0);
    MmaVDeq4::fma(d3, pka, sel4.q[3], sct, sel4.unit_scale, uint16_t(C * 8), 0);
#else
    (void)C;
    (void)r4;
    (void)row_mask;
    (void)sct;
    (void)sel4;
    d0 = d1 = d2 = d3 = MmaVDeq4::DVector{};
#endif
  };

  auto store_pair = [&](auto c_tag, const MmaVDeq4::DVector &d0,
                        const MmaVDeq4::DVector &d1,
                        const MmaVDeq4::DVector &d2,
                        const MmaVDeq4::DVector &d3) {
    constexpr int C = decltype(c_tag)::value;
    XE_SLM_STORE_BLOCK<256, (2 * C + 0) * 1024>::copy(d0, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 1) * 1024>::copy(d1, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * (C + 4) + 0) * 1024>::copy(d2, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * (C + 4) + 1) * 1024>::copy(d3, kv_slm_base);
  };

  constexpr int kOrder[8] = {0, 1, 2, 3, 8, 9, 10, 11};
  MmaVDeq4::DVector cur0{}, cur1{}, cur2{}, cur3{};
  MmaVDeq4::DVector nxt0{}, nxt1{}, nxt2{}, nxt3{};
  deq_pair(cute::Int<0>{}, cur0, cur1, cur2, cur3);
  before_stores();
  cute::for_each(cute::make_int_sequence<7>{}, [&](auto g_c) {
    constexpr int g = decltype(g_c)::value;
    constexpr int C_prev = kOrder[g];
    constexpr int C_next = kOrder[g + 1];
    if constexpr ((g & 1) == 0) {
      deq_pair(cute::Int<C_next>{}, nxt0, nxt1, nxt2, nxt3);
      store_pair(cute::Int<C_prev>{}, cur0, cur1, cur2, cur3);
    } else {
      deq_pair(cute::Int<C_next>{}, cur0, cur1, cur2, cur3);
      store_pair(cute::Int<C_prev>{}, nxt0, nxt1, nxt2, nxt3);
    }
  });
  store_pair(cute::Int<11>{}, nxt0, nxt1, nxt2, nxt3);
}

// Mask and stage 8 gathered BF16 KV rows (8 x 1024 B) directly into the 32 KiB
// BF16 half-chunk SLM ring.
template <typename BeforeStoresFn>
CUTLASS_DEVICE void
stage_bf16_kv8_to_slm(const u32x8 (&lo)[8], const u32x8 (&hi)[8],
                      uint32_t row_mask, uint32_t kv_slm_base,
                      BeforeStoresFn &&before_stores) {
  u32x4 c0{}, c1{};
  XE_PACK_MASKED_ROWS_2x4GRF<0>::copy(lo[0], lo[1], lo[2], lo[3], lo[4], lo[5],
                                      lo[6], lo[7], row_mask, c0, c1);
  before_stores();
  XE_SLM_STORE_BLOCK<256, 0>::copy(c0, kv_slm_base);
  XE_SLM_STORE_BLOCK<256, 1024>::copy(c1, kv_slm_base);
  cute::for_each(cute::make_int_sequence<7>{}, [&](auto g_c) {
    constexpr int C = decltype(g_c)::value + 1;
    u32x4 d0{}, d1{};
    XE_PACK_MASKED_ROWS_2x4GRF<C * 64>::copy(lo[0], lo[1], lo[2], lo[3], lo[4],
                                             lo[5], lo[6], lo[7], row_mask, d0,
                                             d1);
    XE_SLM_STORE_BLOCK<256, (2 * C + 0) * 1024>::copy(d0, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 1) * 1024>::copy(d1, kv_slm_base);
  });
  cute::for_each(cute::make_int_sequence<8>{}, [&](auto g_c) {
    constexpr int L = decltype(g_c)::value;
    constexpr int C = 8 + L;
    u32x4 d0{}, d1{};
    XE_PACK_MASKED_ROWS_2x4GRF<L * 64>::copy(hi[0], hi[1], hi[2], hi[3], hi[4],
                                             hi[5], hi[6], hi[7], row_mask, d0,
                                             d1);
    XE_SLM_STORE_BLOCK<256, (2 * C + 0) * 1024>::copy(d0, kv_slm_base);
    XE_SLM_STORE_BLOCK<256, (2 * C + 1) * 1024>::copy(d1, kv_slm_base);
  });
}

} // namespace detail

// KvPolicy implementation for bf16_splitk (dequant-once KV -> BF16 SLM ring).
struct Bf16KvPolicy {
  using SlmView = Bf16SplitKSlmTensors;

  CUTLASS_DEVICE static void init_ld_kv_addrs(const SlmView &slm,
                                              uint32_t smx_id, uint32_t lane,
                                              PingPong<uint32_t> &kv_wr,
                                              PingPong<uint32_t> &sc_wr,
                                              Fp8DequantSelectors &kv_sel) {
    auto sKV = slm.kv_bf16();
    kv_wr = {pin_grf<true>(smem_addr(sKV(0, 0, int(smx_id << 3), cute::_))),
             pin_grf<true>(smem_addr(sKV(1, 0, int(smx_id << 3), cute::_)))};
    sc_wr = {0u, 0u};
    kv_sel = make_fp8_selectors(lane);
    kv_sel.unit_scale = pin_grf<true>(kv_sel.unit_scale);
  }

  template <typename BeforeStoresFn>
  CUTLASS_DEVICE static void stage_kv_to_slm_with_sync(
      uint32_t kv_base, uint32_t lane, const Fp8DequantSelectors &kv_sel,
      KvTileFragment &kv_buf, BeforeStoresFn &&before_stores) {
    const uint32_t row_mask =
        (lane < 8u && ((kv_buf.valid_mask8 >> lane) & 1u) != 0u) ? ~0u : 0u;
    detail::dequant_kv8_bf16_to_slm(
        kv_buf.raw[0], kv_buf.raw[1], kv_buf.raw[2], kv_buf.raw[3],
        kv_buf.raw[4], kv_buf.raw[5], kv_buf.raw[6], kv_buf.raw[7], kv_buf.sc,
        row_mask, kv_sel, kv_base,
        static_cast<BeforeStoresFn &&>(before_stores));
  }

  CUTLASS_DEVICE static void stage_kv_to_slm(const SlmView &slm, int slot,
                                             uint32_t smx_id, uint32_t lane,
                                             const Fp8DequantSelectors &kv_sel,
                                             KvTileFragment &kv_buf,
                                             uint32_t inv_mask) {
    (void)inv_mask;
    auto sKV = slm.kv_bf16();
    const uint32_t kv_base = smem_addr(sKV(slot, 0, int(smx_id << 3), cute::_));
    stage_kv_to_slm_with_sync(kv_base, lane, kv_sel, kv_buf, [] {});
  }

  CUTLASS_DEVICE static void init_pv_v_addrs(const SlmView &slm, uint32_t pv_id,
                                             uint32_t lane,
                                             PingPong<uint32_t> &vaddr,
                                             PingPong<uint32_t> &vsc_off) {
    auto sKV = slm.kv_bf16();
    vaddr = {smem_addr(sKV(0, int(pv_id << 2), 0, cute::_)) + (lane << 5),
             smem_addr(sKV(1, int(pv_id << 2), 0, cute::_)) + (lane << 5)};
    vsc_off = {0u, 0u};
  }

  CUTLASS_DEVICE static void init_qk_kv_addrs(const SlmView &slm,
                                              PingPong<uint32_t> &kv_base,
                                              PingPong<uint32_t> &ksc_base) {
    auto sKV = slm.kv_bf16();
    kv_base = {pin_grf<true>(smem_addr(sKV(0, 0, 0, cute::_))),
               pin_grf<true>(smem_addr(sKV(1, 0, 0, cute::_)))};
    ksc_base = {0u, 0u};
  }

  template <bool IntraCore32, typename PvTokensT, typename PvAddrsT>
  CUTLASS_DEVICE static void
  load_v_and_p(int slot, uint32_t t_local, uint32_t pv_sig_end, bool is_hi,
               const PvTokensT &bar, const PvAddrsT &pa,
               const MmaVDeq::AVector sel_v[4], MmaPV::AVector vt0[8],
               MmaPV::AVector vt1[8], uint32_t &fflag_reg,
               MmaPV::BVector p_lo[4], MmaPV::BVector p_hi[4]) {
    (void)sel_v;
    u32x8 v00, v01, v10, v11, v20, v21, v30, v31;
    XE_SLM_LOAD_SCATTERED_X8_SYNC::copy(pa.vaddr(slot), v00, v01, v10, v11, v20,
                                        v21, v30, v31);

    if (__builtin_expect(t_local < pv_sig_end, 1)) {
      bar.signal_slot_free(slot);
    }

    XE_DEINTERLEAVE_BF16_VNNI::copy(v00, vt0[0], vt0[1]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v01, vt1[0], vt1[1]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v10, vt0[2], vt0[3]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v11, vt1[2], vt1[3]);

    bar.wait_pf(slot, is_hi);

    XE_SLM_LOAD_BLOCK<16>::copy(pa.ff_addr(slot), fflag_reg);
    XE_SLM_LOAD_BLOCK_STRIDED_X8<kSlmPSgStride>::copy(
        pa.p_base(slot), p_lo[0], p_hi[0], p_lo[1], p_hi[1], p_lo[2], p_hi[2],
        p_lo[3], p_hi[3]);

    XE_DEINTERLEAVE_BF16_VNNI::copy(v20, vt0[4], vt0[5]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v21, vt1[4], vt1[5]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v30, vt0[6], vt0[7]);
    XE_DEINTERLEAVE_BF16_VNNI::copy(v31, vt1[6], vt1[7]);
  }
};

// -----------------------------------------------------------------------------
// 6. SplitKLdSmxMainloop: shared speculative IDX + KV ring + online SMX
// -----------------------------------------------------------------------------
enum class SplitKKvMode : uint8_t {
  kFp8 = 0,
  kV41ExtraMxfp4 = 1,
  kBf16_512 = 2,
};

template <SplitKKvMode Mode> struct SplitKKvBuf;

template <> struct SplitKKvBuf<SplitKKvMode::kFp8> {
  KvTileFragment fp8;
};

template <> struct SplitKKvBuf<SplitKKvMode::kV41ExtraMxfp4> {
  KvTileFragment fp8;
  u32x4 raw4[8];
  bool is_mxfp4;
};

template <> struct SplitKKvBuf<SplitKKvMode::kBf16_512> {
  u32x8 raw_lo[8];
  u32x8 raw_hi[8];
  uint32_t valid_mask8;
};

template <bool WideKv, SplitKKvMode Mode = SplitKKvMode::kFp8>
struct SplitKLdSmxMainloop {
  static constexpr bool IntraCore32 = true;
  using KvPolicy = Bf16KvPolicy;
  using SlmView = Bf16SplitKSlmTensors;
  using Pipe = CollectivePipeline<IntraCore32>;
  using KvLoader = CollectiveKvLoader<WideKv, KvPolicy>;
  using KvBuf = SplitKKvBuf<Mode>;

  struct PinnedState {
    typename Pipe::LdSmxTokens bar;
    PingPong<uint32_t> m_off;
    PingPong<uint32_t> s_off;
    PingPong<uint32_t> p_off;
    PingPong<uint32_t> f_off;
    PingPong<uint32_t> ff_off;
    PingPong<uint32_t> kv_wr;
    PingPong<uint32_t> msk_wr;
    PingPong<uint32_t> sc_wr;
    Fp8DequantSelectors kv_sel;
    Mxfp4DequantSelectors kv_sel4;
    float sm_s_g;
    float tau_g;
    float neg_sm_g;
    float lows_g;

    CUTLASS_DEVICE static PinnedState make(const SlmView &slm, uint32_t smx_id,
                                           uint32_t lane, float sm_s,
                                           float k_smx_tau, float k_low_s,
                                           bool is_hi) {
      PinnedState st{};
      st.bar = Pipe::LdSmxTokens::make(is_hi);
      auto sMask = slm.mask();
      auto sS = slm.s_tile();
      auto sP = slm.p_tile();
      auto sF = slm.f_rescale();
      auto sFF = slm.fflag();
      st.m_off = {pin_grf<true>(smem_addr(&sMask(0, 0))),
                  pin_grf<true>(smem_addr(&sMask(1, 0)))};
      st.s_off = {pin_grf<true>(smem_addr(sS(int(smx_id), 0, cute::_))),
                  pin_grf<true>(smem_addr(sS(int(smx_id), 1, cute::_)))};
      st.p_off = {pin_grf<true>(smem_addr(sP(0, int(smx_id), cute::_))),
                  pin_grf<true>(smem_addr(sP(1, int(smx_id), cute::_)))};
      st.f_off = {pin_grf<true>(smem_addr(sF(0, int(smx_id), cute::_))),
                  pin_grf<true>(smem_addr(sF(1, int(smx_id), cute::_)))};
      st.ff_off = {pin_grf<true>(smem_addr(&sFF(0, int(smx_id)))),
                   pin_grf<true>(smem_addr(&sFF(1, int(smx_id))))};
      if constexpr (Mode == SplitKKvMode::kBf16_512) {
        auto sKV = slm.kv_bf16();
        st.kv_wr = {
            pin_grf<true>(smem_addr(sKV(0, 0, int(smx_id << 3), cute::_))),
            pin_grf<true>(smem_addr(sKV(1, 0, int(smx_id << 3), cute::_)))};
        st.sc_wr = {0u, 0u};
      } else {
        KvPolicy::init_ld_kv_addrs(slm, smx_id, lane, st.kv_wr, st.sc_wr,
                                   st.kv_sel);
      }
      if constexpr (Mode == SplitKKvMode::kV41ExtraMxfp4) {
        st.kv_sel4 = make_mxfp4_selectors(lane);
        st.kv_sel4.unit_scale = st.kv_sel.unit_scale;
      }
      st.msk_wr = {pin_grf<true>(smem_addr(&sMask(0, int(smx_id)))),
                   pin_grf<true>(smem_addr(&sMask(1, int(smx_id))))};
      st.sm_s_g = pin_grf<true>(sm_s);
      st.tau_g = pin_grf<true>(k_smx_tau / sm_s);
      st.neg_sm_g = pin_grf<true>(-sm_s);
      st.lows_g = pin_grf<true>(k_low_s);
      return st;
    }
  };

  CUTLASS_DEVICE static void gather_first(const KvLoader &loader,
                                          uint32_t t_idx, uint32_t main_blocks,
                                          uint32_t raw_idx8, uint32_t lane,
                                          KvBuf &buf) {
    if constexpr (Mode == SplitKKvMode::kFp8) {
      loader.gather_kv8(t_idx, main_blocks, raw_idx8, lane, buf.fp8);
    } else if constexpr (Mode == SplitKKvMode::kV41ExtraMxfp4) {
      const bool is_ex = (t_idx >= main_blocks);
      buf.is_mxfp4 = is_ex;
      if (!is_ex) {
        loader.gather_kv8(t_idx, main_blocks, raw_idx8, lane, buf.fp8);
      } else {
        auto sg =
            sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
        const bool valid = (raw_idx8 < loader.extra_s_kv) && (lane < 8u);
        buf.fp8.valid_mask8 = sg_ballot_8(sg, valid);
        const uint32_t safe_idx = valid ? raw_idx8 : 0u;
        const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.extra_kv);
        const uint32_t ps = loader.extra_page_shift;
        const uint32_t pm = loader.extra_page_mask;
        uint64_t pg_off = 0ull;
        uint64_t sl = uint64_t(safe_idx & pm);
        if constexpr (WideKv) {
          pg_off =
              uint64_t(safe_idx >> ps) * uint64_t(loader.stride_extra_kv_block);
        } else {
          pg_off = uint64_t((safe_idx >> ps) *
                            uint32_t(loader.stride_extra_kv_block));
        }
        const uint64_t data_addr =
            cur_kv + (valid ? (pg_off + sl * uint64_t(kMxfp4DataBytes)) : 0ull);
        const uint64_t scale_addr =
            cur_kv +
            (valid ? (pg_off + uint64_t(pm + 1u) * uint64_t(kMxfp4DataBytes) +
                      sl * 16ull)
                   : 0ull);
        common::detail::gmem_load_mxfp4_kv8_and_scales(
            data_addr, scale_addr, buf.raw4[0], buf.raw4[1], buf.raw4[2],
            buf.raw4[3], buf.raw4[4], buf.raw4[5], buf.raw4[6], buf.raw4[7],
            buf.fp8.sc);
      }
    } else {
      auto sg =
          sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
      const bool valid = (raw_idx8 < loader.s_kv) && (lane < 8u);
      buf.valid_mask8 = sg_ballot_8(sg, valid);
      const uint32_t safe_idx = valid ? raw_idx8 : 0u;
      const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.kv);
      uint64_t row_addr = 0ull;
      if constexpr (WideKv) {
        row_addr =
            cur_kv +
            uint64_t(safe_idx >> loader.page_shift) *
                uint64_t(loader.stride_kv_block) +
            uint64_t(safe_idx & loader.page_mask) * uint64_t(kBf16RowBytes);
      } else {
        row_addr =
            cur_kv + uint64_t((safe_idx >> loader.page_shift) *
                                  uint32_t(loader.stride_kv_block) +
                              (safe_idx & loader.page_mask) * kBf16RowBytes);
      }
      common::detail::gmem_load_bf16_kv8(
          row_addr, buf.raw_lo[0], buf.raw_lo[1], buf.raw_lo[2], buf.raw_lo[3],
          buf.raw_lo[4], buf.raw_lo[5], buf.raw_lo[6], buf.raw_lo[7],
          buf.raw_hi[0], buf.raw_hi[1], buf.raw_hi[2], buf.raw_hi[3],
          buf.raw_hi[4], buf.raw_hi[5], buf.raw_hi[6], buf.raw_hi[7]);
    }
  }

  // Shared topk_length / extra_topk_length load overlapped with speculative
  // first-tile IDX load.
  CUTLASS_DEVICE static void load_lengths_and_spec_idx0(
      const int32_t *topk_length, const int32_t *extra_topk_length,
      uint32_t topk, uint32_t extra_topk, uint32_t len_idx, bool can_spec0,
      const int32_t *spec_idx_ptr, uint32_t &main_len, uint32_t &ex_len,
      uint32_t &spec_idx0) {
    main_len = topk;
    ex_len = extra_topk;
    if (topk_length != nullptr) {
      const int32_t tl = topk_length[len_idx];
      main_len = (tl <= 0) ? 0u
                           : (static_cast<uint32_t>(tl) < topk
                                  ? static_cast<uint32_t>(tl)
                                  : topk);
    }
    spec_idx0 = 0xFFFFFFFFu;
    if (can_spec0) {
      XE_GMEM_LOAD_BLOCK<32>::copy(gmem_addr(spec_idx_ptr), spec_idx0);
    }
    if (extra_topk > 0u && extra_topk_length != nullptr) {
      const int32_t xtl = extra_topk_length[len_idx];
      ex_len = (xtl <= 0) ? 0u
                          : (static_cast<uint32_t>(xtl) < extra_topk
                                 ? static_cast<uint32_t>(xtl)
                                 : extra_topk);
    }
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    main_len = sycl::group_broadcast(sg, main_len, 0);
    ex_len = sycl::group_broadcast(sg, ex_len, 0);
  }

  CUTLASS_DEVICE static void
  run_tiles(const SlmView &slm, const KvLoader &loader, const PinnedState &st,
            uint32_t smx_id, uint32_t lane, uint32_t t_begin, uint32_t n_tiles,
            uint32_t main_blocks, uint32_t main_len, uint32_t ex_len,
            const int32_t *idx_main_row, const int32_t *idx_ex_row,
            bool has_extra, bool is_hi, KvBuf &kv_buf, uint32_t idx_cur,
            float &m_ref, float &m_true, float &l_sum) {
    auto run_smx_tile = [&](int slot, uint32_t t_smx) {
      st.bar.wait_s(slot, is_hi);
      uint32_t mask_reg = 0u;
      XE_SLM_LOAD_BLOCK<16>::copy(st.m_off(slot), mask_reg);
      f32x8 s_blk0, s_blk1, s_blk2, s_blk3;
      XE_SLM_LOAD_BLOCK_X4<0>::copy(st.s_off(slot), s_blk0, s_blk1, s_blk2,
                                    s_blk3);
      if (t_smx >= 2u) {
        st.bar.wait_pf_free(slot, is_hi);
      }
      common::detail::smx_tile_compute(
          s_blk0, s_blk1, s_blk2, s_blk3, mask_reg, m_ref, m_true, l_sum,
          st.sm_s_g, st.tau_g, st.neg_sm_g, st.lows_g, st.p_off(slot),
          st.f_off(slot), st.ff_off(slot));
      st.bar.signal_pf_ready(slot);
    };

    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
#pragma nounroll
    for (uint32_t step = 0u; step < n_tiles; ++step) {
      if (step >= 2u) {
        const uint32_t t_smx = step - 2u;
        run_smx_tile(int(t_smx & 1u), t_smx);
      }

      const int slot = int(step & 1u);
      auto wait_and_write_mask = [&](uint32_t vm8) {
        const uint32_t inv_mask = vm8 ^ 0xFFu;
        if (step >= 2u) {
          st.bar.wait_slot_free(slot, is_hi);
        }
        XE_SLM_STORE_BLOCK<4>::copy(inv_mask, st.msk_wr(slot));
      };

      if constexpr (Mode == SplitKKvMode::kFp8) {
        KvPolicy::stage_kv_to_slm_with_sync(
            st.kv_wr(slot), lane, st.kv_sel, kv_buf.fp8,
            [&]() { wait_and_write_mask(kv_buf.fp8.valid_mask8); });
      } else if constexpr (Mode == SplitKKvMode::kV41ExtraMxfp4) {
        if (kv_buf.is_mxfp4) {
          const uint32_t row_mask =
              (lane < 8u && ((kv_buf.fp8.valid_mask8 >> lane) & 1u) != 0u) ? ~0u
                                                                           : 0u;
          detail::dequant_mxfp4_kv8_bf16_to_slm(
              kv_buf.raw4, kv_buf.fp8.sc, row_mask, st.kv_sel4, st.kv_wr(slot),
              [&]() { wait_and_write_mask(kv_buf.fp8.valid_mask8); });
        } else {
          KvPolicy::stage_kv_to_slm_with_sync(
              st.kv_wr(slot), lane, st.kv_sel, kv_buf.fp8,
              [&]() { wait_and_write_mask(kv_buf.fp8.valid_mask8); });
        }
      } else {
        const uint32_t row_mask =
            (lane < 8u && ((kv_buf.valid_mask8 >> lane) & 1u) != 0u) ? ~0u : 0u;
        detail::stage_bf16_kv8_to_slm(
            kv_buf.raw_lo, kv_buf.raw_hi, row_mask, st.kv_wr(slot),
            [&]() { wait_and_write_mask(kv_buf.valid_mask8); });
      }

      if (__builtin_expect(step + 1u < n_tiles, 1)) {
        const uint32_t next_t = t_begin + step + 1u;
        if constexpr (Mode == SplitKKvMode::kFp8) {
          const bool is_ex = (next_t >= main_blocks) && has_extra;
          const uint32_t cur_skv = is_ex ? loader.extra_s_kv : loader.s_kv;
          const uint64_t cur_kv =
              reinterpret_cast<uint64_t>(is_ex ? loader.extra_kv : loader.kv);
          const int64_t cur_stride =
              is_ex ? loader.stride_extra_kv_block : loader.stride_kv_block;
          const uint32_t cur_ps =
              is_ex ? loader.extra_page_shift : loader.page_shift;
          const uint32_t cur_pm =
              is_ex ? loader.extra_page_mask : loader.page_mask;
          const bool valid = (idx_cur < cur_skv) && (lane < 8u);
          const uint32_t next_vm = sg_ballot_8(sg, valid);
          const uint32_t safe_idx = valid ? idx_cur : 0u;
          uint64_t row_addr = 0ull;
          if constexpr (WideKv) {
            row_addr = cur_kv +
                       uint64_t(safe_idx >> cur_ps) * uint64_t(cur_stride) +
                       uint64_t(safe_idx & cur_pm) * uint64_t(loader.row_bytes);
          } else {
            row_addr =
                cur_kv + uint64_t((safe_idx >> cur_ps) * uint32_t(cur_stride) +
                                  (safe_idx & cur_pm) * loader.row_bytes);
          }
          (void)common::detail::gmem_load_kv8_fence_and_signal_kv(
              row_addr, st.bar.kvq(slot).hdr, st.bar.kvp(slot).hdr,
              kv_buf.fp8.raw[0], kv_buf.fp8.raw[1], kv_buf.fp8.raw[2],
              kv_buf.fp8.raw[3], kv_buf.fp8.raw[4], kv_buf.fp8.raw[5],
              kv_buf.fp8.raw[6], kv_buf.fp8.raw[7], kv_buf.fp8.sc,
              loader.has_scales());
          kv_buf.fp8.valid_mask8 = next_vm;
        } else if constexpr (Mode == SplitKKvMode::kV41ExtraMxfp4) {
          const bool is_ex = (next_t >= main_blocks) && has_extra;
          kv_buf.is_mxfp4 = is_ex;
          if (is_ex) {
            const bool valid = (idx_cur < loader.extra_s_kv) && (lane < 8u);
            const uint32_t next_vm = sg_ballot_8(sg, valid);
            const uint32_t safe_idx = valid ? idx_cur : 0u;
            const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.extra_kv);
            const uint32_t ps = loader.extra_page_shift;
            const uint32_t pm = loader.extra_page_mask;
            uint64_t pg_off = 0ull;
            const uint64_t sl = uint64_t(safe_idx & pm);
            if constexpr (WideKv) {
              pg_off = uint64_t(safe_idx >> ps) *
                       uint64_t(loader.stride_extra_kv_block);
            } else {
              pg_off = uint64_t((safe_idx >> ps) *
                                uint32_t(loader.stride_extra_kv_block));
            }
            const uint64_t data_addr =
                cur_kv +
                (valid ? (pg_off + sl * uint64_t(kMxfp4DataBytes)) : 0ull);
            const uint64_t scale_addr =
                cur_kv +
                (valid
                     ? (pg_off + uint64_t(pm + 1u) * uint64_t(kMxfp4DataBytes) +
                        sl * 16ull)
                     : 0ull);
            common::detail::gmem_load_mxfp4_kv8_fence_and_signal_kv(
                data_addr, scale_addr, st.bar.kvq(slot).hdr,
                st.bar.kvp(slot).hdr, kv_buf.raw4[0], kv_buf.raw4[1],
                kv_buf.raw4[2], kv_buf.raw4[3], kv_buf.raw4[4], kv_buf.raw4[5],
                kv_buf.raw4[6], kv_buf.raw4[7], kv_buf.fp8.sc);
            kv_buf.fp8.valid_mask8 = next_vm;
          } else {
            const bool valid = (idx_cur < loader.s_kv) && (lane < 8u);
            const uint32_t next_vm = sg_ballot_8(sg, valid);
            const uint32_t safe_idx = valid ? idx_cur : 0u;
            const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.kv);
            uint64_t row_addr = 0ull;
            if constexpr (WideKv) {
              row_addr =
                  cur_kv +
                  uint64_t(safe_idx >> loader.page_shift) *
                      uint64_t(loader.stride_kv_block) +
                  uint64_t(safe_idx & loader.page_mask) * uint64_t(kRowBytes);
            } else {
              row_addr =
                  cur_kv + uint64_t((safe_idx >> loader.page_shift) *
                                        uint32_t(loader.stride_kv_block) +
                                    (safe_idx & loader.page_mask) * kRowBytes);
            }
            (void)common::detail::gmem_load_kv8_fence_and_signal_kv(
                row_addr, st.bar.kvq(slot).hdr, st.bar.kvp(slot).hdr,
                kv_buf.fp8.raw[0], kv_buf.fp8.raw[1], kv_buf.fp8.raw[2],
                kv_buf.fp8.raw[3], kv_buf.fp8.raw[4], kv_buf.fp8.raw[5],
                kv_buf.fp8.raw[6], kv_buf.fp8.raw[7], kv_buf.fp8.sc, 1u);
            kv_buf.fp8.valid_mask8 = next_vm;
          }
        } else {
          fence_slm();
          st.bar.signal_kv_ready(slot);
          const bool valid = (idx_cur < loader.s_kv) && (lane < 8u);
          const uint32_t next_vm = sg_ballot_8(sg, valid);
          const uint32_t safe_idx = valid ? idx_cur : 0u;
          const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.kv);
          uint64_t row_addr = 0ull;
          if constexpr (WideKv) {
            row_addr =
                cur_kv +
                uint64_t(safe_idx >> loader.page_shift) *
                    uint64_t(loader.stride_kv_block) +
                uint64_t(safe_idx & loader.page_mask) * uint64_t(kBf16RowBytes);
          } else {
            row_addr = cur_kv +
                       uint64_t((safe_idx >> loader.page_shift) *
                                    uint32_t(loader.stride_kv_block) +
                                (safe_idx & loader.page_mask) * kBf16RowBytes);
          }
          common::detail::gmem_load_bf16_kv8(
              row_addr, kv_buf.raw_lo[0], kv_buf.raw_lo[1], kv_buf.raw_lo[2],
              kv_buf.raw_lo[3], kv_buf.raw_lo[4], kv_buf.raw_lo[5],
              kv_buf.raw_lo[6], kv_buf.raw_lo[7], kv_buf.raw_hi[0],
              kv_buf.raw_hi[1], kv_buf.raw_hi[2], kv_buf.raw_hi[3],
              kv_buf.raw_hi[4], kv_buf.raw_hi[5], kv_buf.raw_hi[6],
              kv_buf.raw_hi[7]);
          kv_buf.valid_mask8 = next_vm;
        }
        if (step + 2u < n_tiles) {
          idx_cur = KvLoader::load_idx8(t_begin + step + 2u, main_blocks,
                                        main_len, ex_len, idx_main_row,
                                        idx_ex_row, smx_id, lane);
        }
      } else {
        fence_slm();
        st.bar.signal_kv_ready(slot);
      }
    }

    const uint32_t drain_start = (n_tiles >= 2u) ? (n_tiles - 2u) : 0u;
#pragma nounroll
    for (uint32_t t_smx = drain_start; t_smx < n_tiles; ++t_smx) {
      run_smx_tile(int(t_smx & 1u), t_smx);
    }
  }
};

} // namespace splitk
} // namespace FLASH_NAMESPACE
