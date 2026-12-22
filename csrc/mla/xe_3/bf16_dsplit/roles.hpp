/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../common/collective_roles.hpp"
#include "kv_repack.hpp"
#include "slm.hpp"

#include <cute/tensor.hpp>
#include <limits>
#include <sycl/sycl.hpp>

// D-Split FP8-SLM BF16 Prefill Collectives (4 LD+SMX / 4 D-split QK / 8 PV,
// 2 WGs/core, sr0-rotated across execution units, 14 barriers/half):
//   - ZERO new inline asm: uses 100% native public SYCL-TLA cute::XE_BDPAS_TT
//     for in-register K & V dequant, cute::XE_DPAS_TT for BF16 QK & PV, and
//     reuses D-split common 16 KiB FP8 KV gather/repack + SMX micro-kernels.

namespace FLASH_NAMESPACE {
namespace bf16_dsplit {

using namespace common;
using namespace FLASH_NAMESPACE::cute_ext;

// -----------------------------------------------------------------------------
// 1. Bf16Pipeline: 14 named barriers/half (1..14 / 17..30; 16 = MergePass0)
// -----------------------------------------------------------------------------
template <bool IntraCore32> struct Bf16Pipeline {
  using Base = CollectivePipeline<IntraCore32>;
  template <uint32_t Id0, uint32_t Id1, uint32_t Prod, uint32_t Cons>
  using DualBar =
      cute_ext::XeNamedBarrierStage<Id0, Id1, Prod, Cons, IntraCore32>;

  // Barrier IDs per half (14 barriers: 1..14 / 17..30):
  //   1/2  : KV_READY_QK  (LD+SMX 4 -> QK 4)
  //   3/4  : PF_READY     (LD+SMX 4 -> PV 8)
  //   5/6  : SLOT_FREE_PV (PV 8 -> LD+SMX 4; MUST be 5/6 for V4_SF_WAIT_16)
  //   7/8  : PF_FREE      (PV 8 -> LD+SMX 4)
  //   9/10 : KV_READY_PV  (LD+SMX 4 -> PV 8)
  //   11   : S_READY      (QK 4 -> LD+SMX 4; 1-slot S_partial)
  //   12   : S_FREE       (LD+SMX 4 -> QK 4; 1-slot S_partial)
  //   13   : N_READY      (LD+SMX 4 -> PV 8)
  //   14   : SEG_DONE     (PV 8 -> LD+SMX 4; QK overlaps next Q load freely)
  //   16   : MERGE_PASS0  (all 32 SGs in IntraCore32)
  using KvQk = typename Base::KvQk;
  using PfReady = typename Base::PfReady;
  using SlotFreePv = typename Base::SlotFree;
  using PfFree = DualBar<7, 8, 8, 4>;
  using KvPv = DualBar<9, 10, 4, 8>;

  using BarSReadyP =
      XeNamedBarrier<11, XeBarrierRole::Producer, 4, 4, IntraCore32>;
  using BarSReadyC =
      XeNamedBarrier<11, XeBarrierRole::Consumer, 4, 4, IntraCore32>;
  using BarSFreeP =
      XeNamedBarrier<12, XeBarrierRole::Producer, 4, 4, IntraCore32>;
  using BarSFreeC =
      XeNamedBarrier<12, XeBarrierRole::Consumer, 4, 4, IntraCore32>;
  using BarNReadyP = typename Base::BarNReadyProd;
  using BarNReadyC = typename Base::BarNReadyCons;
  using BarSegDoneP =
      XeNamedBarrier<14, XeBarrierRole::Producer, 8, 4, IntraCore32>;
  using BarSegDoneC =
      XeNamedBarrier<14, XeBarrierRole::Consumer, 8, 4, IntraCore32>;
  using BarMergePass0Done = typename Base::BarMergePass0Done;

  struct PvTokens {
    PingPong<XeBarrierToken> kvp, pfr, sfp, pff;
    CUTLASS_DEVICE static PvTokens make(bool is_hi) {
      return {KvPv::make_consumer(is_hi), PfReady::make_consumer(is_hi),
              SlotFreePv::make_producer(is_hi), PfFree::make_producer(is_hi)};
    }
    CUTLASS_DEVICE void wait_kv(int slot, bool is_hi) const {
      KvPv::wait(kvp, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_pf(int slot, bool is_hi) const {
      PfReady::wait(pfr, slot, is_hi);
    }
    CUTLASS_DEVICE void signal_slot_free(int slot) const {
      SlotFreePv::arrive(sfp, slot);
    }
    CUTLASS_DEVICE void signal_pf_free(int slot) const {
      PfFree::arrive(pff, slot);
    }
  };

  struct QkTokens {
    PingPong<XeBarrierToken> kvq;
    XeBarrierToken sr, sfc;
    CUTLASS_DEVICE static QkTokens make(bool is_hi) {
      return {KvQk::make_consumer(is_hi), BarSReadyP::make_token(is_hi),
              BarSFreeC::make_token(is_hi)};
    }
    CUTLASS_DEVICE void wait_kv(int slot, bool is_hi) const {
      KvQk::wait(kvq, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_s_free(bool is_hi) const {
      if constexpr (IntraCore32) {
        sfc.arrive_and_wait_dynamic();
      } else {
        sfc.arrive();
        BarSFreeC::wait(is_hi);
      }
    }
    CUTLASS_DEVICE void signal_s_ready() const { sr.arrive(); }
  };

  struct LdSmxTokens {
    PingPong<XeBarrierToken> kvq, kvp, pfr, pff, sf;
    XeBarrierToken src, sfp;
    CUTLASS_DEVICE static LdSmxTokens make(bool is_hi) {
      return {KvQk::make_producer(is_hi),       KvPv::make_producer(is_hi),
              PfReady::make_producer(is_hi),    PfFree::make_consumer(is_hi),
              SlotFreePv::make_consumer(is_hi), BarSReadyC::make_token(is_hi),
              BarSFreeP::make_token(is_hi)};
    }
    CUTLASS_DEVICE void wait_s_ready(bool is_hi) const {
      if constexpr (IntraCore32) {
        src.arrive_and_wait_dynamic();
      } else {
        src.arrive();
        BarSReadyC::wait(is_hi);
      }
    }
    CUTLASS_DEVICE void signal_s_free() const { sfp.arrive(); }
    CUTLASS_DEVICE void wait_pf_free(int slot, bool is_hi) const {
      PfFree::wait(pff, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_slot_free(int slot, bool is_hi) const {
      SlotFreePv::wait(sf, slot, is_hi);
    }
    CUTLASS_DEVICE void signal_kv_ready(int slot) const {
      kvq(slot).fence_slm_and_arrive();
      kvp(slot).arrive();
    }
    CUTLASS_DEVICE void signal_pf_ready(int slot) const { pfr(slot).arrive(); }
  };
};

// FP8-SLM KV policy used exclusively by bf16_dsplit/.
struct DSplitFp8KvPolicy {
  using SlmView = DSplitSlmTensors;

  __attribute__((noinline)) static void
  zero_invalid_scales_cold(uint32_t old_vm, uint32_t sc_addr) {
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    const uint32_t vm_u = sycl::group_broadcast(sg, old_vm, 0);
    const uint32_t km0 =
        ((vm_u & 1u) ? 0xFFu : 0u) | ((vm_u & 2u) ? 0xFF00u : 0u) |
        ((vm_u & 4u) ? 0xFF0000u : 0u) | ((vm_u & 8u) ? 0xFF000000u : 0u);
    const uint32_t km1 =
        ((vm_u & 16u) ? 0xFFu : 0u) | ((vm_u & 32u) ? 0xFF00u : 0u) |
        ((vm_u & 64u) ? 0xFF0000u : 0u) | ((vm_u & 128u) ? 0xFF000000u : 0u);
    auto sc_u32 =
        reinterpret_cast<sycl::decorated_local_ptr<uint32_t>::pointer>(
            uintptr_t(sc_addr));
    sc_u32[0] &= km0;
    sc_u32[1] &= km1;
  }

  __attribute__((noinline)) static void
  zero_invalid_rows_cold(uint32_t old_vm, uint32_t kv_base, uint32_t sc_addr) {
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t vm_u = sycl::group_broadcast(sg, old_vm, 0);
    if (lane < 8u && (vm_u & (1u << lane)) == 0u) {
      const u32x8 z{};
      const uint32_t row_off = kv_base + (lane << 5);
#pragma nounroll
      for (uint32_t c = 0; c < kChunks; ++c) {
        *reinterpret_cast<typename sycl::decorated_local_ptr<u32x8>::pointer>(
            uintptr_t(row_off + (c << 10))) = z;
      }
    }
    zero_invalid_scales_cold(old_vm, sc_addr);
  }

  CUTLASS_DEVICE static void init_pv_v_addrs(const DSplitSlmTensors &slm,
                                             uint32_t pv_id, uint32_t lane,
                                             PingPong<uint32_t> &vaddr,
                                             PingPong<uint32_t> &vsc_off) {
    auto sKV = slm.kv_fp8();
    auto sKSc = slm.ksc();
    vaddr = {smem_addr(sKV(0, int(pv_id << 1), 0, cute::_)) + (lane << 5),
             smem_addr(sKV(1, int(pv_id << 1), 0, cute::_)) + (lane << 5)};
    vsc_off = {smem_addr(&sKSc(0, int(pv_id << 1), 0)),
               smem_addr(&sKSc(1, int(pv_id << 1), 0))};
  }

  template <bool IntraCore32, typename PvTokensT, typename PvAddrsT>
  CUTLASS_DEVICE static void
  load_v_and_p(int slot, uint32_t t_local, uint32_t pv_sig_end, bool is_hi,
               const PvTokensT &bar, const PvAddrsT &pa,
               const MmaVDeq::AVector sel_v[4], MmaPV::AVector vt0[8],
               MmaPV::AVector vt1[8], uint32_t &fflag_reg,
               MmaPV::BVector p_lo[4], MmaPV::BVector p_hi[4]) {
    uint32_t vsc = 0u;
    XE_SLM_LOAD_BLOCK<64>::copy(pa.vsc_off(slot), vsc);
    MmaVDeq::BVector vraw00, vraw01, vraw10, vraw11;
    XE_SLM_LOAD_SCATTERED_X4_SYNC::copy(pa.vaddr(slot), vraw00, vraw01, vraw10,
                                        vraw11);

    if (__builtin_expect(t_local < pv_sig_end, 1)) {
      bar.signal_slot_free(slot);
    }

    CUTE_UNROLL
    for (int db = 0; db < 4; ++db) {
      MmaVDeq::fma(vt0[db], sel_v[db], vraw00, cute::XeBdpasNullScale{}, vsc, 0,
                   0);
      MmaVDeq::fma(vt1[db], sel_v[db], vraw01, cute::XeBdpasNullScale{}, vsc, 0,
                   16);
    }

    bar.wait_pf(slot, is_hi);

    XE_SLM_LOAD_BLOCK<16>::copy(pa.ff_addr(slot), fflag_reg);
    XE_SLM_LOAD_BLOCK_STRIDED_X8<kSlmPSgStride>::copy(
        pa.p_base(slot), p_lo[0], p_hi[0], p_lo[1], p_hi[1], p_lo[2], p_hi[2],
        p_lo[3], p_hi[3]);

    CUTE_UNROLL
    for (int db = 0; db < 4; ++db) {
      MmaVDeq::fma(vt0[4 + db], sel_v[db], vraw10, cute::XeBdpasNullScale{},
                   vsc, 0, 32);
      MmaVDeq::fma(vt1[4 + db], sel_v[db], vraw11, cute::XeBdpasNullScale{},
                   vsc, 0, 48);
    }
  }

  // Raw MXFP4-in-SLM PV load: 2 scattered 512 B loads (half of FP8!) + 16
  // native MmaVDeq4 (bdpas.e2m1.e2m1) with sfb_off = 0 (keys 0..15) and 16
  // (keys 16..31), reading Group 0 at +0..+15 and Group 1 at +32..+47.
  template <typename PvTokensT, typename PvAddrsT>
  CUTLASS_DEVICE static void
  load_v_and_p_mxfp4(int slot, uint32_t t_local, uint32_t pv_sig_end,
                     bool is_hi, const PvTokensT &bar, const PvAddrsT &pa,
                     uint32_t vaddr4_slot, const MmaVDeq4::AVector sel_v4[8],
                     MmaPV::AVector vt0[8], MmaPV::AVector vt1[8],
                     uint32_t &fflag_reg, MmaPV::BVector p_lo[4],
                     MmaPV::BVector p_hi[4]) {
    uint32_t vsc = 0u;
    XE_SLM_LOAD_BLOCK<64>::copy(pa.vsc_off(slot), vsc);
    MmaVDeq4::BVector vraw0{}, vraw1{};
    XE_SLM_LOAD_SCATTERED_X2_SYNC::copy(vaddr4_slot, vraw0, vraw1);

    if (__builtin_expect(t_local < pv_sig_end, 1)) {
      bar.signal_slot_free(slot);
    }

#if defined(__SYCL_DEVICE_ONLY__)
    CUTE_UNROLL
    for (int db = 0; db < 4; ++db) {
      MmaVDeq4::fma(vt0[db], sel_v4[db], vraw0, cute::XeBdpasNullScale{}, vsc,
                    0, 0);
      MmaVDeq4::fma(vt1[db], sel_v4[db], vraw1, cute::XeBdpasNullScale{}, vsc,
                    0, 16);
    }
#else
    (void)sel_v4;
    (void)vraw0;
    (void)vraw1;
    (void)vsc;
#endif

    bar.wait_pf(slot, is_hi);

    XE_SLM_LOAD_BLOCK<16>::copy(pa.ff_addr(slot), fflag_reg);
    XE_SLM_LOAD_BLOCK_STRIDED_X8<kSlmPSgStride>::copy(
        pa.p_base(slot), p_lo[0], p_hi[0], p_lo[1], p_hi[1], p_lo[2], p_hi[2],
        p_lo[3], p_hi[3]);

#if defined(__SYCL_DEVICE_ONLY__)
    CUTE_UNROLL
    for (int db = 4; db < 8; ++db) {
      MmaVDeq4::fma(vt0[db], sel_v4[db], vraw0, cute::XeBdpasNullScale{}, vsc,
                    0, 0);
      MmaVDeq4::fma(vt1[db], sel_v4[db], vraw1, cute::XeBdpasNullScale{}, vsc,
                    0, 16);
    }
#endif
  }
};

template <
    cute::XeLoadCachePolicy CachePolicy = cute::XeLoadCachePolicy::kCA_CA_UC,
    class Engine, class Layout>
CUTLASS_DEVICE void prefetch_2d_q(const cute::Tensor<Engine, Layout> &gQ,
                                  uint32_t x_d32, uint32_t y_head) {
  using Op = cute::XE_PREFETCH_2D<32, 32, 16>;
  using Traits = cute::Copy_Traits<Op, cute::Int<1>, cute::Int<0>, uint32_t,
                                   cute::Stride<cute::Int<0>, cute::Int<0>>>;
  Traits tr(gQ);
  tr.template update_payload<32>(cute::make_coord(int(y_head), int(x_d32)));
  XE_PREFETCH_2D_EXT<32, 32, 16, CachePolicy>::copy(tr.payload);
}

using common::pack_f32x8_pair_to_bf16;

template <bool BypassL2>
CUTLASS_DEVICE void
run_intracore32_pass(sycl::nd_item<1> it, const DSplitSlmTensors &slm0,
                     const DSplitSlmTensors &slm1, uint32_t orig_sg,
                     uint32_t tok, uint32_t s_q, uint32_t hb_pair,
                     cutlass::bfloat16_t *out_ptr, float *lse_ptr,
                     float *max_ptr, const float *attn_sink) {
  sycl::group_barrier(it.get_group());

  const uint32_t my_pv = orig_sg >> 2;
  const uint32_t my_hb_local = (orig_sg >> 1) & 1u;
  const uint32_t my_hb = (hb_pair << 1) + my_hb_local;
  const uint32_t my_cp = orig_sg & 1u;
  const float kInf = std::numeric_limits<float>::infinity();

  const auto mw =
      CollectiveMergeEpilogue::load_and_combine_stats(slm0, slm1, my_hb);
  const float lse_mrg =
      (mw.m_sum > 0.0f) ? ((mw.m_log2 + sycl::native::log2(mw.m_sum)) * LOG_E_2)
                        : kInf;

  if (my_pv == 0u && my_cp == 0u) {
    if (lse_ptr != nullptr) {
      auto gLse = make_gmem_head_meta_tensor(lse_ptr, s_q);
      XE_GMEM_STORE_BLOCK<64, BypassL2>::copy(lse_mrg,
                                              gLse(tok, int(my_hb), cute::_));
    }
    if (max_ptr != nullptr) {
      auto gMax = make_gmem_head_meta_tensor(max_ptr, s_q);
      XE_GMEM_STORE_BLOCK<64, BypassL2>::copy(mw.m_max,
                                              gMax(tok, int(my_hb), cute::_));
    }
  }

  float inv_den = 0.0f;
  if (attn_sink != nullptr) {
    float snk = 0.0f;
    if (mw.m_sum > 0.0f) {
      XE_GMEM_LOAD_BLOCK<64>::copy(
          make_gmem_sink_tensor(attn_sink)(int(my_hb), cute::_), snk);
    }
    inv_den = compute_merge_inv_den<true>(mw.m_log2, mw.m_sum, snk);
  } else {
    inv_den = compute_merge_inv_den<false>(mw.m_log2, mw.m_sum, 0.0f);
  }
  const float w0 = mw.e0 * inv_den;
  const float w1 = mw.e1 * inv_den;

  auto gO = make_gmem_qo_tensor(out_ptr, s_q);
  auto gO_tok = gO(tok, cute::_, cute::_);
  const int o_x = int((my_pv << 6) + (my_cp << 5));
  const int o_y = int(my_hb << 4);
  const XeStore2DO<BypassL2> o_store(gO_tok, o_x, o_y);

  CollectiveMergeEpilogue::blend_four_quarters(
      slm0, slm1, my_pv, my_hb_local, my_cp, w0, w1,
      [&](const f32x8 &b_q0, const f32x8 &b_q1, const f32x8 &b_q2,
          const f32x8 &b_q3) {
        const cute::intel::ushort16 out_lo =
            pack_f32x8_pair_to_bf16(b_q0, b_q1);
        const cute::intel::ushort16 out_hi =
            pack_f32x8_pair_to_bf16(b_q2, b_q3);
        o_store.template store_16x32<0, 0>(out_lo, out_hi);
      });

  if (hb_pair == 0u) {
    CollectivePipeline<true>::BarMergePass0Done::arrive_and_wait(false);
  }
}

using Bf16PvCollective = CollectivePvMma<DSplitFp8KvPolicy>;

// -----------------------------------------------------------------------------
// 2. Bf16QkCollective: 4 D-split QK SGs (128 D/SG, 4 KiB FP8 K -> 32 bdpas ->
//    128 register-resident BF16 DPAS -> S_partial[hb=0..3][d_id])
// -----------------------------------------------------------------------------
template <bool IntraCore32> struct Bf16QkCollective {
  using Pipe = Bf16Pipeline<IntraCore32>;

  struct QkAddrs {
    PingPong<uint32_t> kv_base;
    PingPong<uint32_t> ksc_base;
    uint32_t s_hb[4];

    CUTLASS_DEVICE static QkAddrs make(const DSplitSlmTensors &slm,
                                       uint32_t d_id) {
      QkAddrs r{};
      auto sKV = slm.kv_fp8();
      auto sKSc = slm.ksc();
      auto sS = slm.s_partial();
      r.kv_base = {
          pin_grf<true>(smem_addr(sKV(0, int(d_id << 2), 0, cute::_))),
          pin_grf<true>(smem_addr(sKV(1, int(d_id << 2), 0, cute::_)))};
      r.ksc_base = {pin_grf<true>(smem_addr(&sKSc(0, int(d_id << 2), 0))),
                    pin_grf<true>(smem_addr(&sKSc(1, int(d_id << 2), 0)))};
      CUTE_UNROLL
      for (int hb = 0; hb < 4; ++hb) {
        r.s_hb[hb] = pin_grf<true>(smem_addr(sS(hb, int(d_id), cute::_)));
      }
      return r;
    }
  };

  // Load 64H x 128D of BF16 Q resident in 256 GRFs (4 hb x 4 chunks of 32 D).
  // Uses L1C_L2UC streaming since Q has 0% cross-token reuse; builds the 2D
  // surface descriptor once for all 4 head blocks.
  template <class Engine, class Layout>
  CUTLASS_DEVICE static void
  load_q_dsplit_resident(const cute::Tensor<Engine, Layout> &gQ_tok,
                         uint32_t d_id, u32x16 q_bf[4][4]) {
    const Xe2DBlockPayload q_hdr =
        make_xe2d_q_payload(gQ_tok, d_id << 6, 0u); // d_id * 128 bf16 = 64 u32
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto hb_c) {
      constexpr int hb = decltype(hb_c)::value;
      constexpr int y_imm = hb << 4;
      XE_LOAD_2D_Q<0, cute::XeLoadCachePolicy::kCA_UC_UC, y_imm>::copy(
          q_hdr, q_bf[hb][0]);
      XE_LOAD_2D_Q<16, cute::XeLoadCachePolicy::kCA_UC_UC, y_imm>::copy(
          q_hdr, q_bf[hb][1]);
      XE_LOAD_2D_Q<32, cute::XeLoadCachePolicy::kCA_UC_UC, y_imm>::copy(
          q_hdr, q_bf[hb][2]);
      XE_LOAD_2D_Q<48, cute::XeLoadCachePolicy::kCA_UC_UC, y_imm>::copy(
          q_hdr, q_bf[hb][3]);
    });
  }

  template <int Slot>
  CUTLASS_DEVICE static void
  run_tile(uint32_t t_local, bool is_hi, const typename Pipe::QkTokens &bar,
           const QkAddrs &qa, const u32x16 q_bf[4][4], const u32x8 &sel_lo,
           const u32x8 &sel_hi, uint32_t one_ub) {
    bar.wait_kv(Slot, is_hi);

    // Pipeline 4 KiB FP8 K + 128 B KSc loads with 32 in-register bdpas:
    // load chunks 0..1 first, launch chunks 2..3 loads while dequantizing
    // chunk 0, then finish chunks 1..3 -> eliminates the all-8-load sync stall!
    uint32_t ksc01 = 0u, ksc23 = 0u;
    using KRawPage = cute::intel::uchar32; // 8 GRFs = 512 B = 16 keys x 32 D
    KRawPage k_raw[4][2];
    XE_SLM_LOAD_BLOCK<64>::copy(qa.ksc_base(Slot), ksc01);
    XE_SLM_LOAD_BLOCK_X4<0, true>::copy(qa.kv_base(Slot), k_raw[0][0],
                                        k_raw[0][1], k_raw[1][0], k_raw[1][1]);

    MmaPV::AVector k_bf_lo[4][4];
    MmaPV::AVector k_bf_hi[4][4];
    auto deq_chunk = [&](auto c_c, uint32_t ksc_cur) {
      constexpr int c = decltype(c_c)::value;
      constexpr uint16_t ksc_base_off = uint16_t((c & 1) * 32);
      cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        constexpr int page = kb >> 1;
        constexpr int half = kb & 1;
        constexpr uint16_t ksc_off = ksc_base_off + uint16_t(kb * 8);
        const auto a_fp8 =
            slice_k_half<half, 16, MmaVDeq::AVector>(k_raw[c][page]);
        MmaVDeq::fma(k_bf_lo[c][kb], a_fp8, sel_lo, ksc_cur, one_ub, ksc_off,
                     0);
        MmaVDeq::fma(k_bf_hi[c][kb], a_fp8, sel_hi, ksc_cur, one_ub, ksc_off,
                     0);
      });
    };

    deq_chunk(cute::Int<0>{}, ksc01);
    XE_SLM_LOAD_BLOCK<64>::copy(qa.ksc_base(Slot) + 64u, ksc23);
    XE_SLM_LOAD_BLOCK_X4<2048, true>::copy(
        qa.kv_base(Slot), k_raw[2][0], k_raw[2][1], k_raw[3][0], k_raw[3][1]);
    deq_chunk(cute::Int<1>{}, ksc01);
    deq_chunk(cute::Int<2>{}, ksc23);
    deq_chunk(cute::Int<3>{}, ksc23);

    // 128 pure register-resident BF16 QK DPAS (zero SLM loads during DPAS!).
    // Ping-pong st[2][4] eliminates sync.allrd stalls between S_partial stores
    // of hb and DPAS of hb+1; inner loop over c=0..3 produces 8-deep {Fwd}!
    MmaPV::DVector st[2][4];
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto hb_c) {
      constexpr int hb = decltype(hb_c)::value;
      constexpr int b = hb & 1;
      cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto c_c) {
          constexpr int c = decltype(c_c)::value;
          if constexpr (c == 0) {
            MmaPV::fma<0>(st[b][kb], k_bf_lo[c][kb], q_bf[hb][c]);
          } else {
            MmaPV::fma<0>(st[b][kb], k_bf_lo[c][kb], q_bf[hb][c], st[b][kb]);
          }
          MmaPV::fma<32>(st[b][kb], k_bf_hi[c][kb], q_bf[hb][c], st[b][kb]);
        });
      });

      if constexpr (hb == 0) {
        if (__builtin_expect(t_local > 0u, 1)) {
          bar.wait_s_free(is_hi);
        }
      }
      if constexpr (hb < 3) {
        XE_SLM_STORE_BLOCK<512, 0>::copy(st[b][0], qa.s_hb[hb]);
        XE_SLM_STORE_BLOCK<512, 512>::copy(st[b][1], qa.s_hb[hb]);
        XE_SLM_STORE_BLOCK<512, 1024>::copy(st[b][2], qa.s_hb[hb]);
        XE_SLM_STORE_BLOCK<512, 1536>::copy(st[b][3], qa.s_hb[hb]);
      } else {
        XE_SLM_STORE_BLOCK_X4_FENCE::copy(st[b][0], st[b][1], st[b][2],
                                          st[b][3], qa.s_hb[hb]);
      }
    });

    bar.signal_s_ready();
  }

  // Raw MXFP4-in-SLM QK tile: 4 x 512 B SLM loads (half of FP8!) + 32 native
  // MmaVDeq4 (bdpas.e2m1.e2m1) with sfa_off = kb * 8 (Group 0 at +0..+7,
  template <class Engine, class Layout>
  CUTLASS_DEVICE static void
  run_segment_mxfp4(const cute::Tensor<Engine, Layout> &gQ_tok, uint32_t d_id,
                    uint32_t lane, uint32_t n_tiles, uint32_t main_blocks,
                    bool is_hi, const typename Pipe::QkTokens &bar,
                    const QkAddrs &qa) {
    u32x16 q_bf[4][4];
    load_q_dsplit_resident(gQ_tok, d_id, q_bf);
    const uint32_t main_end = (main_blocks < n_tiles) ? main_blocks : n_tiles;
    auto qk_gemm_and_store = [&](const MmaPV::AVector(&k_bf_lo)[4][4],
                                 const MmaPV::AVector(&k_bf_hi)[4][4],
                                 uint32_t t_local) {
      MmaPV::DVector st[2][4];
      cute::for_each(cute::make_int_sequence<4>{}, [&](auto hb_c) {
        constexpr int hb = decltype(hb_c)::value;
        constexpr int b = hb & 1;
        cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
          constexpr int kb = decltype(kb_c)::value;
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto c_c) {
            constexpr int c = decltype(c_c)::value;
            if constexpr (c == 0) {
              MmaPV::fma<0>(st[b][kb], k_bf_lo[c][kb], q_bf[hb][c]);
            } else {
              MmaPV::fma<0>(st[b][kb], k_bf_lo[c][kb], q_bf[hb][c], st[b][kb]);
            }
            MmaPV::fma<32>(st[b][kb], k_bf_hi[c][kb], q_bf[hb][c], st[b][kb]);
          });
        });
        if constexpr (hb == 0) {
          if (__builtin_expect(t_local > 0u, 1)) {
            bar.wait_s_free(is_hi);
          }
        }
        if constexpr (hb < 3) {
          XE_SLM_STORE_BLOCK<512, 0>::copy(st[b][0], qa.s_hb[hb]);
          XE_SLM_STORE_BLOCK<512, 512>::copy(st[b][1], qa.s_hb[hb]);
          XE_SLM_STORE_BLOCK<512, 1024>::copy(st[b][2], qa.s_hb[hb]);
          XE_SLM_STORE_BLOCK<512, 1536>::copy(st[b][3], qa.s_hb[hb]);
        } else {
          XE_SLM_STORE_BLOCK_X4_FENCE::copy(st[b][0], st[b][1], st[b][2],
                                            st[b][3], qa.s_hb[hb]);
        }
      });
      bar.signal_s_ready();
    };
    if (main_end > 0u) {
      const auto kv_sel = make_fp8_selectors(lane);
      const uint32_t one_ub = pin_grf<true>(kv_sel.unit_scale);
      const u32x8 sel_lo = kv_sel.lo;
      const u32x8 sel_hi = kv_sel.hi;
#pragma nounroll
      for (uint32_t t_local = 0u; t_local < main_end; ++t_local) {
        const int slot = int(t_local & 1u);
        bar.wait_kv(slot, is_hi);
        uint32_t ksc01 = 0u, ksc23 = 0u;
        using KRawPage = cute::intel::uchar32;
        KRawPage k_raw[4][2];
        const uint32_t ksc_b = qa.ksc_base(slot);
        const uint32_t kv_b = qa.kv_base(slot);
        XE_SLM_LOAD_BLOCK<64>::copy(ksc_b, ksc01);
        XE_SLM_LOAD_BLOCK_X4<0, true>::copy(kv_b, k_raw[0][0], k_raw[0][1],
                                            k_raw[1][0], k_raw[1][1]);
        MmaPV::AVector k_bf_lo[4][4];
        MmaPV::AVector k_bf_hi[4][4];
        auto deq_chunk = [&](auto c_c, uint32_t ksc_cur) {
          constexpr int c = decltype(c_c)::value;
          constexpr uint16_t ksc_base_off = uint16_t((c & 1) * 32);
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
            constexpr int kb = decltype(kb_c)::value;
            constexpr int page = kb >> 1;
            constexpr int half = kb & 1;
            constexpr uint16_t ksc_off = ksc_base_off + uint16_t(kb * 8);
            const auto a_fp8 =
                slice_k_half<half, 16, MmaVDeq::AVector>(k_raw[c][page]);
            MmaVDeq::fma(k_bf_lo[c][kb], a_fp8, sel_lo, ksc_cur, one_ub,
                         ksc_off, 0);
            MmaVDeq::fma(k_bf_hi[c][kb], a_fp8, sel_hi, ksc_cur, one_ub,
                         ksc_off, 0);
          });
        };
        deq_chunk(cute::Int<0>{}, ksc01);
        XE_SLM_LOAD_BLOCK<64>::copy(ksc_b + 64u, ksc23);
        XE_SLM_LOAD_BLOCK_X4<2048, true>::copy(kv_b, k_raw[2][0], k_raw[2][1],
                                               k_raw[3][0], k_raw[3][1]);
        deq_chunk(cute::Int<1>{}, ksc01);
        deq_chunk(cute::Int<2>{}, ksc23);
        deq_chunk(cute::Int<3>{}, ksc23);
        qk_gemm_and_store(k_bf_lo, k_bf_hi, t_local);
      }
    }
    if (main_end < n_tiles) {
      Mxfp4DequantSelectors sel4 = make_mxfp4_selectors(lane);
      sel4.unit_scale = pin_grf<true>(sel4.unit_scale);
      const uint32_t d_delta = d_id << 11;
      const uint32_t kv4_0 = qa.kv_base.s0 - d_delta;
      const uint32_t kv4_1 = qa.kv_base.s1 - d_delta;
#pragma nounroll
      for (uint32_t t_local = main_end; t_local < n_tiles; ++t_local) {
        const int slot = int(t_local & 1u);
        bar.wait_kv(slot, is_hi);
        uint32_t ksc01 = 0u, ksc23 = 0u;
        using KRawPage = cute::intel::uchar32;
        KRawPage k_raw[2][2];
        const uint32_t ksc_b = qa.ksc_base(slot);
        const uint32_t kv4_addr = slot ? kv4_1 : kv4_0;
        XE_SLM_LOAD_BLOCK<64>::copy(ksc_b, ksc01);
        XE_SLM_LOAD_BLOCK<64>::copy(ksc_b + 64u, ksc23);
        XE_SLM_LOAD_BLOCK_X2<0, true>::copy(kv4_addr, k_raw[0][0], k_raw[0][1]);
        XE_SLM_LOAD_BLOCK_X2<1024, true>::copy(kv4_addr, k_raw[1][0],
                                               k_raw[1][1]);
        MmaPV::AVector k_bf_lo[4][4];
        MmaPV::AVector k_bf_hi[4][4];
#if defined(__SYCL_DEVICE_ONLY__)
        auto deq_pair = [&](auto p_c, uint32_t ksc_cur) {
          constexpr int p = decltype(p_c)::value;
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
            constexpr int kb = decltype(kb_c)::value;
            constexpr int page = kb >> 1;
            constexpr int half = kb & 1;
            constexpr uint16_t ksc_off = uint16_t(kb * 8);
            const auto a_fp4 =
                slice_k_half<half, 16, MmaVDeq4::AVector>(k_raw[p][page]);
            MmaVDeq4::fma(k_bf_lo[2 * p][kb], a_fp4, sel4.q[0], ksc_cur,
                          sel4.unit_scale, ksc_off, 0);
            MmaVDeq4::fma(k_bf_hi[2 * p][kb], a_fp4, sel4.q[1], ksc_cur,
                          sel4.unit_scale, ksc_off, 0);
            MmaVDeq4::fma(k_bf_lo[2 * p + 1][kb], a_fp4, sel4.q[2], ksc_cur,
                          sel4.unit_scale, ksc_off, 0);
            MmaVDeq4::fma(k_bf_hi[2 * p + 1][kb], a_fp4, sel4.q[3], ksc_cur,
                          sel4.unit_scale, ksc_off, 0);
          });
        };
        deq_pair(cute::Int<0>{}, ksc01);
        deq_pair(cute::Int<1>{}, ksc23);
#else
        (void)sel4;
        (void)ksc01;
        (void)ksc23;
        (void)kv4_addr;
#endif
        qk_gemm_and_store(k_bf_lo, k_bf_hi, t_local);
      }
    }
  }

  template <class Engine, class Layout>
  CUTLASS_DEVICE static void
  run_segment(const cute::Tensor<Engine, Layout> &gQ_tok, uint32_t d_id,
              uint32_t n_tiles, bool is_hi, const typename Pipe::QkTokens &bar,
              const QkAddrs &qa, const u32x8 &sel_lo, const u32x8 &sel_hi,
              uint32_t one_ub) {
    u32x16 q_bf[4][4];
    load_q_dsplit_resident(gQ_tok, d_id, q_bf);
#pragma nounroll
    for (uint32_t t_local = 0u; t_local < n_tiles; t_local += 2u) {
      run_tile<0>(t_local, is_hi, bar, qa, q_bf, sel_lo, sel_hi, one_ub);
      if (t_local + 1u < n_tiles) {
        run_tile<1>(t_local + 1u, is_hi, bar, qa, q_bf, sel_lo, sel_hi, one_ub);
      }
    }
  }
};

// -----------------------------------------------------------------------------
// 4. Bf16LdSmxCollective: 4 LD+SMX SGs (16 KiB raw FP8 KV, ZERO bdpas! +
//    FP32 S_partial reduction + proven smx_tile_compute!)
// -----------------------------------------------------------------------------
template <bool WideKv, bool IntraCore32, bool ExtraMxfp4 = false>
struct Bf16LdSmxCollective {
  using Pipe = Bf16Pipeline<IntraCore32>;
  using Loader = CollectiveKvLoader<WideKv, DSplitFp8KvPolicy>;

  Loader loader;

  struct IdxCursor {
    uint32_t t;
    uint32_t main_blocks;
    uint32_t ex_len;
    const int32_t *idx_ex_row;
    uint64_t ex_ptr0;
    uint32_t pos0;
    uint32_t len;
    const int32_t *base;
    uint64_t ptr;
    bool in_ex;

    CUTLASS_DEVICE void init(uint32_t t_start, uint32_t mb, uint32_t mlen,
                             uint32_t elen, const int32_t *m_row,
                             const int32_t *e_row, uint32_t smx_id,
                             bool has_extra) {
      t = t_start;
      main_blocks = mb;
      ex_len = elen;
      idx_ex_row = e_row;
      ex_ptr0 = gmem_addr(e_row + (smx_id << 3));
      in_ex = has_extra && (t_start >= mb);
      const uint32_t rel = in_ex ? (t_start - mb) : t_start;
      pos0 = (rel << 5) + (smx_id << 3);
      len = in_ex ? elen : mlen;
      base = in_ex ? e_row : m_row;
      ptr = gmem_addr(base + pos0);
    }

    CUTLASS_DEVICE uint32_t next_same_region(uint32_t lane) {
      uint32_t v = 0xFFFFFFFFu;
      if (__builtin_expect(pos0 + 8u <= len, 1)) {
        XE_GMEM_LOAD_BLOCK<32>::copy(ptr, v);
      } else {
        v = Loader::load_idx8_tail(base, pos0, len, lane);
      }
      ++t;
      ptr += 128ull;
      pos0 += 32u;
      return v;
    }

    CUTLASS_DEVICE uint32_t next(uint32_t smx_id, uint32_t lane,
                                 bool has_extra) {
      const uint32_t v = next_same_region(lane);
      const bool sw = has_extra && !in_ex && (t == main_blocks);
      in_ex = in_ex || sw;
      pos0 = sw ? (smx_id << 3) : pos0;
      len = sw ? ex_len : len;
      base = sw ? idx_ex_row : base;
      ptr = sw ? ex_ptr0 : ptr;
      return v;
    }
  };

  CUTLASS_DEVICE uint32_t compute_mxfp4_addrs(uint32_t raw_idx8, uint32_t lane,
                                              uint64_t &data_addr,
                                              uint64_t &scale_addr) const {
    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    const bool valid = (raw_idx8 < loader.extra_s_kv) && (lane < 8u);
    const uint32_t vm = sg_ballot_8(sg, valid);
    const uint32_t safe_idx = valid ? raw_idx8 : 0u;
    const uint64_t cur_kv = reinterpret_cast<uint64_t>(loader.extra_kv);
    const uint32_t ps = loader.extra_page_shift;
    const uint32_t pm = loader.extra_page_mask;
    uint64_t pg_off = 0ull;
    const uint64_t sl = uint64_t(safe_idx & pm);
    if constexpr (WideKv) {
      pg_off =
          uint64_t(safe_idx >> ps) * uint64_t(loader.stride_extra_kv_block);
    } else {
      pg_off =
          uint64_t((safe_idx >> ps) * uint32_t(loader.stride_extra_kv_block));
    }
    data_addr = cur_kv + pg_off + sl * uint64_t(kMxfp4DataBytes);
    scale_addr = cur_kv + pg_off +
                 uint64_t(pm + 1u) * uint64_t(kMxfp4DataBytes) + sl * 16ull;
    return vm;
  }

  CUTLASS_DEVICE void gather_mxfp4_only(uint32_t raw_idx8, uint32_t lane,
                                        KvTileFragment &out,
                                        u32x4 (&mxfp4_raw)[8]) const {
    uint64_t data_addr = 0ull;
    uint64_t scale_addr = 0ull;
    out.valid_mask8 =
        compute_mxfp4_addrs(raw_idx8, lane, data_addr, scale_addr);
    common::detail::gmem_load_mxfp4_kv8_and_scales(
        data_addr, scale_addr, mxfp4_raw[0], mxfp4_raw[1], mxfp4_raw[2],
        mxfp4_raw[3], mxfp4_raw[4], mxfp4_raw[5], mxfp4_raw[6], mxfp4_raw[7],
        out.sc);
  }

  CUTLASS_DEVICE void gather_tile_auto(uint32_t t_idx, uint32_t main_blocks,
                                       uint32_t raw_idx8, uint32_t lane,
                                       KvTileFragment &out,
                                       u32x4 (&mxfp4_raw)[8],
                                       bool &is_mxfp4) const {
    if constexpr (ExtraMxfp4) {
      if (t_idx >= main_blocks) {
        gather_mxfp4_only(raw_idx8, lane, out, mxfp4_raw);
        is_mxfp4 = true;
        return;
      }
    } else {
      (void)mxfp4_raw;
    }
    is_mxfp4 = false;
    loader.gather_kv8(t_idx, main_blocks, raw_idx8, lane, out);
  }

  struct LdSmxAddrs {
    PingPong<uint32_t> kv_wr, sc_wr, msk_wr, m_rd, p_off, f_off, ff_off;
    uint32_t s_d0, s_d1, s_d2, s_d3;

    CUTLASS_DEVICE static LdSmxAddrs make(const DSplitSlmTensors &slm,
                                          uint32_t smx_id, uint32_t lane) {
      auto sKV = slm.kv_fp8();
      auto sKSc = slm.ksc();
      auto sMask = slm.mask();
      auto sS = slm.s_partial();
      auto sP = slm.p_tile();
      auto sF = slm.f_rescale();
      auto sFF = slm.fflag();
      LdSmxAddrs r{};
      r.kv_wr = {
          pin_grf<true>(smem_addr(sKV(0, 0, int(smx_id << 3), cute::_))),
          pin_grf<true>(smem_addr(sKV(1, 0, int(smx_id << 3), cute::_)))};
      r.sc_wr = {smem_addr(&sKSc(0, 0, int(smx_id << 3))) + (lane << 5),
                 smem_addr(&sKSc(1, 0, int(smx_id << 3))) + (lane << 5)};
      r.msk_wr = {pin_grf<true>(smem_addr(&sMask(0, int(smx_id)))),
                  pin_grf<true>(smem_addr(&sMask(1, int(smx_id))))};
      r.m_rd = {pin_grf<true>(smem_addr(&sMask(0, 0))),
                pin_grf<true>(smem_addr(&sMask(1, 0)))};
      r.p_off = {pin_grf<true>(smem_addr(sP(0, int(smx_id), cute::_))),
                 pin_grf<true>(smem_addr(sP(1, int(smx_id), cute::_)))};
      r.f_off = {pin_grf<true>(smem_addr(sF(0, int(smx_id), cute::_))),
                 pin_grf<true>(smem_addr(sF(1, int(smx_id), cute::_)))};
      r.ff_off = {pin_grf<true>(smem_addr(&sFF(0, int(smx_id)))),
                  pin_grf<true>(smem_addr(&sFF(1, int(smx_id))))};
      r.s_d0 = pin_grf<true>(smem_addr(sS(int(smx_id), 0, cute::_)));
      r.s_d1 = pin_grf<true>(smem_addr(sS(int(smx_id), 1, cute::_)));
      r.s_d2 = pin_grf<true>(smem_addr(sS(int(smx_id), 2, cute::_)));
      r.s_d3 = pin_grf<true>(smem_addr(sS(int(smx_id), 3, cute::_)));
      return r;
    }
  };

  CUTLASS_DEVICE void
  run_segment(const LdSmxAddrs &la, uint32_t smx_id, uint32_t lane, bool is_hi,
              uint32_t t0, uint32_t n_tiles, uint32_t main_blocks,
              uint32_t ex_len, float sm_s, float tau_over_sm, float neg_sm,
              float neg_big, const typename Pipe::LdSmxTokens &bar,
              KvTileFragment &kv_buf, u32x4 (&mxfp4_raw)[8], bool buf_is_mxfp4,
              IdxCursor &idx_cursor, uint32_t idx_cur, float &m_ref,
              float &m_true, float &l_sum) const {
    if (n_tiles == 0u)
      return;
    const auto &kv_wr = la.kv_wr;
    const auto &sc_wr = la.sc_wr;
    const auto &msk_wr = la.msk_wr;
    const auto &m_rd = la.m_rd;
    const auto &p_off = la.p_off;
    const auto &f_off = la.f_off;
    const auto &ff_off = la.ff_off;
    const uint32_t s_d0 = la.s_d0;
    const uint32_t s_d1 = la.s_d1;
    const uint32_t s_d2 = la.s_d2;
    const uint32_t s_d3 = la.s_d3;

    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();

    auto stage_raw_fp8 = [&](int slot, const KvTileFragment &buf,
                             bool is_mxfp4) {
      const uint32_t inv_mask = buf.valid_mask8 ^ 0xFFu;
      if constexpr (ExtraMxfp4) {
        if (is_mxfp4) {
          detail::repack_mxfp4_raw_and_ksc<false>(mxfp4_raw, buf.sc,
                                                  kv_wr(slot), sc_wr(slot),
                                                  msk_wr(slot), inv_mask, 0u);
        } else {
          XE_SLM_STORE_BLOCK<4>::copy(inv_mask, msk_wr(slot));
          detail::repack_kv8_and_ksc_to_slm(
              buf.raw[0], buf.raw[1], buf.raw[2], buf.raw[3], buf.raw[4],
              buf.raw[5], buf.raw[6], buf.raw[7], buf.sc, kv_wr(slot),
              sc_wr(slot) + 0u, sc_wr(slot) + 4u);
        }
      } else {
        (void)is_mxfp4;
        XE_SLM_STORE_BLOCK<4>::copy(inv_mask, msk_wr(slot));
        detail::repack_kv8_and_ksc_to_slm(
            buf.raw[0], buf.raw[1], buf.raw[2], buf.raw[3], buf.raw[4],
            buf.raw[5], buf.raw[6], buf.raw[7], buf.sc, kv_wr(slot),
            sc_wr(slot) + 0u, sc_wr(slot) + 4u);
      }
      if (__builtin_expect(sycl::group_broadcast(sg, inv_mask, 0) != 0u, 0)) {
        if constexpr (ExtraMxfp4) {
          if (is_mxfp4) {
            DSplitFp8KvPolicy::zero_invalid_scales_cold(buf.valid_mask8,
                                                        sc_wr(slot));
          } else {
            DSplitFp8KvPolicy::zero_invalid_rows_cold(buf.valid_mask8,
                                                      kv_wr(slot), sc_wr(slot));
          }
        } else {
          DSplitFp8KvPolicy::zero_invalid_rows_cold(buf.valid_mask8,
                                                    kv_wr(slot), sc_wr(slot));
        }
      }
      bar.signal_kv_ready(slot);
    };

    const bool has_extra = ExtraMxfp4 || (ex_len > 0u);
    auto load_next_idx = [&]() -> uint32_t {
      return idx_cursor.next(smx_id, lane, has_extra);
    };

    const uint32_t init_cnt = (n_tiles > 3u) ? 3u : n_tiles;
#pragma nounroll
    for (uint32_t init_t = 0u; init_t < init_cnt; ++init_t) {
      if (init_t > 0u) {
        gather_tile_auto(t0 + init_t, main_blocks, idx_cur, lane, kv_buf,
                         mxfp4_raw, buf_is_mxfp4);
        if (__builtin_expect(init_t + 1u < n_tiles, 1)) {
          idx_cur = load_next_idx();
        } else {
          idx_cur = 0xFFFFFFFFu;
        }
      }
      if (init_t < 2u) {
        stage_raw_fp8(int(init_t), kv_buf, buf_is_mxfp4);
      }
    }

    uint32_t g_t = t0 + 3u;
    const bool g_init_ex = (g_t >= main_blocks) && has_extra;
    uint32_t g_skv = g_init_ex ? loader.extra_s_kv : loader.s_kv;
    uint64_t g_kv =
        reinterpret_cast<uint64_t>(g_init_ex ? loader.extra_kv : loader.kv);
    int64_t g_stride =
        g_init_ex ? loader.stride_extra_kv_block : loader.stride_kv_block;
    uint32_t g_ps = g_init_ex ? loader.extra_page_shift : loader.page_shift;
    uint32_t g_pm = g_init_ex ? loader.extra_page_mask : loader.page_mask;

    const uint32_t idx_end_iter = (n_tiles > 4u) ? (n_tiles - 4u) : 0u;
    uint32_t g_sw_iter = (!ExtraMxfp4 && has_extra && g_t < main_blocks)
                             ? (main_blocks - g_t - 1u)
                             : 0xFFFFFFFFu;

    auto run_smx_step = [&](uint32_t t_smx, int slot) {
      bar.wait_s_ready(is_hi);
      uint32_t mask_reg = 0u;
      XE_SLM_LOAD_BLOCK<16>::copy(m_rd(slot), mask_reg);
      f32x8 s0{}, s1{}, s2{}, s3{};
      XE_SLM_REDUCE_ADD4_F32x128::copy(s_d0, s_d1, s_d2, s_d3, s0, s1, s2, s3);

      if (__builtin_expect(t_smx + 1u < n_tiles, 1)) {
        bar.signal_s_free();
      }
      if (__builtin_expect(t_smx >= 2u, 1)) {
        bar.wait_pf_free(slot, is_hi);
      }
      common::detail::smx_tile_compute(
          s0, s1, s2, s3, mask_reg, m_ref, m_true, l_sum, sm_s, tau_over_sm,
          neg_sm, neg_big, p_off(slot), f_off(slot), ff_off(slot));
      bar.signal_pf_ready(slot);
    };

    if constexpr (ExtraMxfp4 && !WideKv) {
      const uint32_t fp8_stage_end =
          (main_blocks > 2u)
              ? (((main_blocks - 2u) < n_tiles) ? (main_blocks - 2u) : n_tiles)
              : 0u;
      const uint32_t phase1_end =
          (n_tiles > 2u && fp8_stage_end < (n_tiles - 2u))
              ? fp8_stage_end
              : ((n_tiles > 2u) ? (n_tiles - 2u) : 0u);

#pragma nounroll
      for (uint32_t t_smx = 0u; t_smx < phase1_end; ++t_smx) {
        const int slot = int(t_smx & 1u);
        run_smx_step(t_smx, slot);
        const uint32_t old_vm = kv_buf.valid_mask8;
        const uint32_t inv_mask = old_vm ^ 0xFFu;
        const uint64_t row_addr =
            detail::repack_kv8_ksc_fence_and_prep_next<IntraCore32>(
                kv_buf.raw[0], kv_buf.raw[1], kv_buf.raw[2], kv_buf.raw[3],
                kv_buf.raw[4], kv_buf.raw[5], kv_buf.raw[6], kv_buf.raw[7],
                kv_buf.sc, kv_wr(slot), sc_wr(slot), msk_wr(slot), inv_mask,
                bar.sf(slot).hdr, idx_cur, g_skv, g_stride, g_kv, g_ps, g_pm,
                loader.row_bytes);
        if (__builtin_expect(sycl::group_broadcast(sg, inv_mask, 0) != 0u, 0)) {
          DSplitFp8KvPolicy::zero_invalid_rows_cold(old_vm, kv_wr(slot),
                                                    sc_wr(slot));
        }
        if (__builtin_expect(t_smx + 3u < main_blocks, 1)) {
          kv_buf.valid_mask8 =
              common::detail::gmem_load_kv8_fence_and_signal_kv(
                  row_addr, bar.kvq(slot).hdr, bar.kvp(slot).hdr, kv_buf.raw[0],
                  kv_buf.raw[1], kv_buf.raw[2], kv_buf.raw[3], kv_buf.raw[4],
                  kv_buf.raw[5], kv_buf.raw[6], kv_buf.raw[7], kv_buf.sc,
                  loader.has_scales());
          idx_cur = (t_smx < idx_end_iter) ? load_next_idx() : 0xFFFFFFFFu;
        } else {
          bar.signal_kv_ready(slot);
        }
      }

      if (phase1_end > 0u && phase1_end + 2u < n_tiles) {
        gather_mxfp4_only(idx_cur, lane, kv_buf, mxfp4_raw);
        idx_cur = (phase1_end + 3u < n_tiles)
                      ? idx_cursor.next_same_region(lane)
                      : 0xFFFFFFFFu;
      }

#pragma nounroll
      for (uint32_t t_smx = phase1_end; t_smx < n_tiles; ++t_smx) {
        const int slot = int(t_smx & 1u);
        run_smx_step(t_smx, slot);
        if (__builtin_expect(t_smx + 2u < n_tiles, 1)) {
          const uint32_t old_vm = kv_buf.valid_mask8;
          const uint32_t inv_mask = old_vm ^ 0xFFu;
          detail::repack_mxfp4_raw_and_ksc<true>(
              mxfp4_raw, kv_buf.sc, kv_wr(slot), sc_wr(slot), msk_wr(slot),
              inv_mask, bar.sf(slot).hdr);
          if (__builtin_expect(sycl::group_broadcast(sg, inv_mask, 0) != 0u,
                               0)) {
            DSplitFp8KvPolicy::zero_invalid_scales_cold(old_vm, sc_wr(slot));
          }
          uint64_t data_addr = 0ull;
          uint64_t scale_addr = 0ull;
          const uint32_t next_vm =
              compute_mxfp4_addrs(idx_cur, lane, data_addr, scale_addr);
          common::detail::gmem_load_mxfp4_kv8_fence_and_signal_kv(
              data_addr, scale_addr, bar.kvq(slot).hdr, bar.kvp(slot).hdr,
              mxfp4_raw[0], mxfp4_raw[1], mxfp4_raw[2], mxfp4_raw[3],
              mxfp4_raw[4], mxfp4_raw[5], mxfp4_raw[6], mxfp4_raw[7],
              kv_buf.sc);
          kv_buf.valid_mask8 = next_vm;
          idx_cur = (t_smx < idx_end_iter) ? idx_cursor.next_same_region(lane)
                                           : 0xFFFFFFFFu;
        }
      }
      return;
    }

    if constexpr (!WideKv && !ExtraMxfp4) {
      auto calc_fast_end = [&](uint32_t cur_t) -> uint32_t {
        uint32_t lim = idx_end_iter;
        if (g_sw_iter < lim)
          lim = g_sw_iter;
        if (has_extra && !idx_cursor.in_ex) {
          const uint32_t isw = cur_t + ((main_blocks > idx_cursor.t)
                                            ? (main_blocks - idx_cursor.t - 1u)
                                            : 0u);
          if (isw < lim)
            lim = isw;
        }
        const uint32_t full_cnt =
            (idx_cursor.pos0 + 8u <= idx_cursor.len)
                ? (((idx_cursor.len - idx_cursor.pos0 - 8u) >> 5) + 1u)
                : 0u;
        const uint32_t len_lim = cur_t + full_cnt;
        if (len_lim < lim)
          lim = len_lim;
        return lim;
      };
      uint32_t idx_fast_end = calc_fast_end(0u);
#pragma nounroll
      for (uint32_t t_smx = 0u; t_smx < n_tiles; ++t_smx) {
        const int slot = int(t_smx & 1u);
        run_smx_step(t_smx, slot);

        if (__builtin_expect(t_smx + 2u < n_tiles, 1)) {
          const uint32_t old_vm = kv_buf.valid_mask8;
          const uint32_t inv_mask = old_vm ^ 0xFFu;
          const uint64_t row_addr =
              detail::repack_kv8_ksc_fence_and_prep_next<IntraCore32>(
                  kv_buf.raw[0], kv_buf.raw[1], kv_buf.raw[2], kv_buf.raw[3],
                  kv_buf.raw[4], kv_buf.raw[5], kv_buf.raw[6], kv_buf.raw[7],
                  kv_buf.sc, kv_wr(slot), sc_wr(slot), msk_wr(slot), inv_mask,
                  bar.sf(slot).hdr, idx_cur, g_skv, g_stride, g_kv, g_ps, g_pm,
                  loader.row_bytes);
          if (__builtin_expect(sycl::group_broadcast(sg, inv_mask, 0) != 0u,
                               0)) {
            DSplitFp8KvPolicy::zero_invalid_rows_cold(old_vm, kv_wr(slot),
                                                      sc_wr(slot));
          }
          kv_buf.valid_mask8 =
              common::detail::gmem_load_kv8_fence_and_signal_kv(
                  row_addr, bar.kvq(slot).hdr, bar.kvp(slot).hdr, kv_buf.raw[0],
                  kv_buf.raw[1], kv_buf.raw[2], kv_buf.raw[3], kv_buf.raw[4],
                  kv_buf.raw[5], kv_buf.raw[6], kv_buf.raw[7], kv_buf.sc,
                  loader.has_scales());
          if (__builtin_expect(t_smx < idx_fast_end, 1)) {
            XE_GMEM_LOAD_BLOCK<32>::copy(idx_cursor.ptr, idx_cur);
            idx_cursor.ptr += 128ull;
            idx_cursor.pos0 += 32u;
            ++idx_cursor.t;
          } else {
            if (t_smx == g_sw_iter) {
              g_skv = loader.extra_s_kv;
              g_kv = reinterpret_cast<uint64_t>(loader.extra_kv);
              g_stride = loader.stride_extra_kv_block;
              g_ps = loader.extra_page_shift;
              g_pm = loader.extra_page_mask;
              g_sw_iter = 0xFFFFFFFFu;
            }
            idx_cur = (t_smx < idx_end_iter) ? load_next_idx() : 0xFFFFFFFFu;
            idx_fast_end = calc_fast_end(t_smx + 1u);
          }
        }
      }
      return;
    }

#pragma nounroll
    for (uint32_t t_smx = 0u; t_smx < n_tiles; ++t_smx) {
      const int slot = int(t_smx & 1u);
      run_smx_step(t_smx, slot);

      if (__builtin_expect(t_smx + 2u < n_tiles, 1)) {
        bar.wait_slot_free(slot, is_hi);
        stage_raw_fp8(slot, kv_buf, buf_is_mxfp4);
        if (t_smx + 3u < n_tiles) {
          const uint32_t t_next = t0 + t_smx + 3u;
          gather_tile_auto(t_next, main_blocks, idx_cur, lane, kv_buf,
                           mxfp4_raw, buf_is_mxfp4);
          if (t_smx + 4u < n_tiles) {
            idx_cur = load_next_idx();
          }
        }
      }
    }
  }
};

} // namespace bf16_dsplit
} // namespace FLASH_NAMESPACE
