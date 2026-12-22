/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../cute_ext/pipeline_xe.hpp"
#include "slm.hpp"
#include "utils.hpp"
#include "xe3p_atoms.hpp"

#include <cute/tensor.hpp>
#include <limits>
#include <sycl/sycl.hpp>

// Shared CuTe-style warp-specialized collectives reused by bf16_dsplit and
// splitk:
//   - CollectivePipeline<IntraCore32>                 : named-barrier topology
//   - CollectiveKvLoader<WideKv, KvPolicy>            : MXFP8 gather + SLM ring
//   - CollectivePvMma<KvPolicy>                       : V load/deq + MmaPV +
//   stg
//   - CollectiveMergeEpilogue<KvPolicy>               : 2-pass FP32 (m,sum) mrg

namespace FLASH_NAMESPACE {
namespace common {

// -----------------------------------------------------------------------------
// Typed Global CuTe Tensor Constructors (64-bit outer strides for SO-1/SO-2)
// -----------------------------------------------------------------------------
template <typename Bf16Ptr>
CUTLASS_DEVICE auto make_gmem_qo_tensor(Bf16Ptr base, uint32_t s_q) {
  return cute::make_tensor(
      cute::make_gmem_ptr(base),
      cute::make_layout(
          cute::make_shape(int64_t(s_q), cute::Int<kHeads>{}, cute::Int<kD>{}),
          cute::make_stride(cute::C<int64_t(kHeads) * int64_t(kD)>{},
                            cute::Int<kD>{}, cute::Int<1>{})));
}

CUTLASS_DEVICE auto make_gmem_head_meta_tensor(float *base, uint32_t rows) {
  return cute::make_tensor(
      cute::make_gmem_ptr(base),
      cute::make_layout(
          cute::make_shape(int64_t(rows), cute::Int<kHeadBlocks>{},
                           cute::Int<kSubgroupSize>{}),
          cute::make_stride(cute::C<int64_t(kHeads)>{},
                            cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
}

CUTLASS_DEVICE auto make_gmem_sink_tensor(const float *base) {
  return cute::make_tensor(
      cute::make_gmem_ptr(base),
      cute::make_layout(
          cute::make_shape(cute::Int<kHeadBlocks>{},
                           cute::Int<kSubgroupSize>{}),
          cute::make_stride(cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
}

// Alias the upstream-candidate register-pinned 2-stage pair from cute_ext.
template <typename T> using PingPong = cute_ext::XePingPong<T>;

// -----------------------------------------------------------------------------
// 1. CollectivePipeline: sparse-MLA named-barrier topology built on
//    cute_ext::XeNamedBarrierStage
// -----------------------------------------------------------------------------
template <bool IntraCore32> struct CollectivePipeline {
  using KvQk = cute_ext::XeNamedBarrierStage<1, 2, 4, 4, IntraCore32>;
  using KvPv = cute_ext::XeNamedBarrierStage<15, 8, 4, 8, IntraCore32>;
  using PfReady = cute_ext::XeNamedBarrierStage<3, 4, 4, 8, IntraCore32>;
  using SlotFree = cute_ext::XeNamedBarrierStage<5, 6, 8, 4, IntraCore32>;
  using PfFree = cute_ext::XeNamedBarrierStage<9, 10, 8, 4, IntraCore32>;
  using SReady = cute_ext::XeNamedBarrierStage<11, 12, 4, 4, IntraCore32>;

  using BarNReadyProd =
      XeNamedBarrier<13, XeBarrierRole::Producer, 4, 8, IntraCore32>;
  using BarNReadyCons =
      XeNamedBarrier<13, XeBarrierRole::Consumer, 4, 8, IntraCore32>;
  using BarMergePass0Done =
      XeNamedBarrier<16, XeBarrierRole::ProducerConsumer, 32, 32, false>;

  struct PvTokens {
    PingPong<XeBarrierToken> kvp, pfr, sf, pff;

    CUTLASS_DEVICE static PvTokens make(bool is_hi) {
      return {KvPv::make_consumer(is_hi), PfReady::make_consumer(is_hi),
              SlotFree::make_producer(is_hi), PfFree::make_producer(is_hi)};
    }
    CUTLASS_DEVICE void wait_kv(int slot, bool is_hi) const {
      KvPv::wait(kvp, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_pf(int slot, bool is_hi) const {
      PfReady::wait(pfr, slot, is_hi);
    }
    CUTLASS_DEVICE void signal_slot_free(int slot) const {
      SlotFree::arrive(sf, slot);
    }
    CUTLASS_DEVICE void signal_pf_free(int slot) const {
      PfFree::arrive(pff, slot);
    }
  };

  struct LdSmxTokens {
    PingPong<XeBarrierToken> s_ready, pfr, pff, sf, kvq, kvp;

    CUTLASS_DEVICE static LdSmxTokens make(bool is_hi) {
      return {SReady::make_consumer(is_hi), PfReady::make_producer(is_hi),
              PfFree::make_consumer(is_hi), SlotFree::make_consumer(is_hi),
              KvQk::make_producer(is_hi),   KvPv::make_producer(is_hi)};
    }
    CUTLASS_DEVICE void wait_s(int slot, bool is_hi) const {
      SReady::wait(s_ready, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_pf_free(int slot, bool is_hi) const {
      PfFree::wait(pff, slot, is_hi);
    }
    CUTLASS_DEVICE void wait_slot_free(int slot, bool is_hi) const {
      SlotFree::wait(sf, slot, is_hi);
    }
    CUTLASS_DEVICE void signal_kv_ready(int slot) const {
      KvQk::arrive(kvq, slot);
      KvPv::arrive(kvp, slot);
    }
    CUTLASS_DEVICE void signal_pf_ready(int slot) const {
      PfReady::arrive(pfr, slot);
    }
  };

  struct QkTokens {
    PingPong<XeBarrierToken> kvq, sr;

    CUTLASS_DEVICE static QkTokens make(bool is_hi) {
      return {KvQk::make_consumer(is_hi), SReady::make_producer(is_hi)};
    }
    CUTLASS_DEVICE void wait_kv(int slot, bool is_hi) const {
      KvQk::wait(kvq, slot, is_hi);
    }
    CUTLASS_DEVICE void signal_s_ready(int slot) const {
      SReady::arrive(sr, slot);
    }
  };
};

// -----------------------------------------------------------------------------
// 2. CollectiveKvLoader: shared MXFP8 KV gather + SLM ring staging
// -----------------------------------------------------------------------------
struct KvTileFragment {
  u32x8 raw[8];
  u32x4 sc;
  uint32_t valid_mask8;
};

template <bool WideKv, typename KvPolicy> struct CollectiveKvLoader {
  using SlmView = typename KvPolicy::SlmView;

  const uint8_t *kv;
  const uint8_t *extra_kv;
  uint32_t s_kv;
  uint32_t extra_s_kv;
  int64_t stride_kv_block;
  int64_t stride_extra_kv_block;
  uint32_t page_shift;
  uint32_t page_mask;
  uint32_t extra_page_shift;
  uint32_t extra_page_mask;
  uint32_t row_bytes;

  CUTLASS_DEVICE uint32_t has_scales() const {
    return (row_bytes == kRowBytes) ? 1u : 0u;
  }

  CUTLASS_DEVICE static uint32_t load_idx8_tail(const int32_t *base,
                                                uint32_t pos0, uint32_t len,
                                                uint32_t lane) {
    if (pos0 >= len)
      return 0xFFFFFFFFu;
    const uint32_t pos = pos0 + lane;
    const bool ok = (lane < 8u) && (pos < len);
    const int32_t v = base[ok ? pos : pos0];
    return (ok && v >= 0) ? uint32_t(v) : 0xFFFFFFFFu;
  }

  CUTLASS_DEVICE static uint32_t load_idx8(uint32_t t_idx, uint32_t main_blocks,
                                           uint32_t main_len, uint32_t ex_len,
                                           const int32_t *idx_main_row,
                                           const int32_t *idx_ex_row,
                                           uint32_t smx_id, uint32_t lane) {
    const bool is_ex = (t_idx >= main_blocks);
    const uint32_t blk_pos = (is_ex ? (t_idx - main_blocks) : t_idx) << 5;
    const uint32_t pos0 = blk_pos + (smx_id << 3);
    const uint32_t len = is_ex ? ex_len : main_len;
    const int32_t *base = is_ex ? idx_ex_row : idx_main_row;
    if (__builtin_expect(pos0 + 8u <= len, 1)) {
      uint32_t v = 0xFFFFFFFFu;
      XE_GMEM_LOAD_BLOCK<32>::copy(reinterpret_cast<uint64_t>(base + pos0), v);
      return v;
    }
    return load_idx8_tail(base, pos0, len, lane);
  }

  CUTLASS_DEVICE void gather_kv8(uint32_t t_idx, uint32_t main_blocks,
                                 uint32_t raw_idx8, uint32_t lane,
                                 KvTileFragment &out) const {
    const bool is_ex = (t_idx >= main_blocks);
    const uint64_t cur_kv = reinterpret_cast<uint64_t>(is_ex ? extra_kv : kv);
    const uint32_t cur_skv = is_ex ? extra_s_kv : s_kv;
    const int64_t cur_stride = is_ex ? stride_extra_kv_block : stride_kv_block;
    const uint32_t cur_ps = is_ex ? extra_page_shift : page_shift;
    const uint32_t cur_pm = is_ex ? extra_page_mask : page_mask;

    auto sg =
        sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
    const bool valid = (raw_idx8 < cur_skv) && (lane < 8u);
    out.valid_mask8 = sg_ballot_8(sg, valid);
    const uint32_t safe_idx = valid ? raw_idx8 : 0u;
    uint64_t row_addr = 0ull;
    if constexpr (WideKv) {
      row_addr = cur_kv + uint64_t(safe_idx >> cur_ps) * uint64_t(cur_stride) +
                 uint64_t(safe_idx & cur_pm) * uint64_t(row_bytes);
    } else {
      // launch() selects WideKv unless the cache spans less than 4 GiB.
      row_addr = cur_kv + uint64_t((safe_idx >> cur_ps) * uint32_t(cur_stride) +
                                   (safe_idx & cur_pm) * row_bytes);
    }

    detail::gmem_load_kv8_and_scales(
        row_addr, out.raw[0], out.raw[1], out.raw[2], out.raw[3], out.raw[4],
        out.raw[5], out.raw[6], out.raw[7], out.sc, has_scales());
  }
};

// -----------------------------------------------------------------------------
// 3. CollectivePvMma: shared PV tile compute + rescale + 2-pass FP32 SLM stage
// -----------------------------------------------------------------------------
template <typename KvPolicy> struct CollectivePvMma {
  struct PvAddrs {
    PingPong<uint32_t> vaddr;
    PingPong<uint32_t> vsc_off;
    PingPong<uint32_t> ff_addr;
    PingPong<uint32_t> p_base;

    template <typename SlmViewT>
    CUTLASS_DEVICE static PvAddrs make(const SlmViewT &slm, uint32_t pv_id,
                                       uint32_t lane) {
      PvAddrs r{};
      KvPolicy::init_pv_v_addrs(slm, pv_id, lane, r.vaddr, r.vsc_off);
      r.ff_addr = {pin_grf<true>(smem_addr(&slm.fflag()(0, 0))),
                   pin_grf<true>(smem_addr(&slm.fflag()(1, 0)))};
      r.p_base = {pin_grf<true>(smem_addr(slm.p_tile()(0, 0, cute::_))),
                  pin_grf<true>(smem_addr(slm.p_tile()(1, 0, cute::_)))};
      return r;
    }
  };

  CUTLASS_DEVICE static void clear_acc(MmaPV::DVector o_acc[8][4]) {
    CUTE_UNROLL
    for (int db = 0; db < 8; ++db) {
      CUTE_UNROLL
      for (int hb = 0; hb < 4; ++hb) {
        zero_f32_grf8(o_acc[db][hb]);
      }
    }
  }

  template <bool IntraCore32, typename PvTokensT, typename SlmViewT,
            typename LoadFn>
  CUTLASS_DEVICE static void
  run_tile_body(int slot, uint32_t t_local, uint32_t pv_sig_end,
                const PvTokensT &bar, const SlmViewT &slm,
                MmaPV::DVector o_acc[8][4], LoadFn &&load_v_and_p_fn) {
    MmaPV::AVector vt0[8], vt1[8];
    uint32_t fflag_reg = 0u;
    MmaPV::BVector p_lo[4], p_hi[4];

    load_v_and_p_fn(vt0, vt1, fflag_reg, p_lo, p_hi);

    if (__builtin_expect(t_local > 0u, 1)) {
      auto sg =
          sycl::ext::oneapi::this_work_item::get_nd_item<1>().get_sub_group();
      const uint32_t ff0 = sycl::group_broadcast(sg, fflag_reg, 0);
      const uint32_t ff1 = sycl::group_broadcast(sg, fflag_reg, 1);
      const uint32_t ff2 = sycl::group_broadcast(sg, fflag_reg, 2);
      const uint32_t ff3 = sycl::group_broadcast(sg, fflag_reg, 3);
      if (__builtin_expect((ff0 | ff1 | ff2 | ff3) != 0u, 0)) {
        f32x4 f_all{};
        auto sF = slm.f_rescale();
        XE_SLM_LOAD_BLOCK<256>::copy(sF(slot, 0, cute::_), f_all);
        const uint32_t ffs[4] = {ff0, ff1, ff2, ff3};
        CUTE_UNROLL
        for (int hb = 0; hb < 4; ++hb) {
          if (ffs[hb] != 0u) {
            const u32x2 f2 = dup_f32_grf2(f_all[hb]);
            CUTE_UNROLL
            for (int db = 0; db < 8; ++db) {
              scale_f32_grf8_dup(o_acc[db][hb], f2);
            }
          }
        }
      }
    }

    cute::for_each(cute::make_int_sequence<8>{}, [&](auto db_c) {
      constexpr int db = decltype(db_c)::value;
      CUTE_UNROLL
      for (int hb = 0; hb < 4; ++hb) {
        MmaPV::fma(o_acc[db][hb], vt0[db], p_lo[hb], o_acc[db][hb]);
        MmaPV::fma(o_acc[db][hb], vt1[db], p_hi[hb], o_acc[db][hb]);
      }
      if constexpr (db == 0) {
        if (__builtin_expect(t_local < pv_sig_end, 1)) {
          bar.signal_pf_free(slot);
        }
      }
    });
  }

  template <bool IntraCore32, typename PvTokensT, typename SlmViewT>
  CUTLASS_DEVICE static void
  run_tile(int slot, uint32_t t_local, uint32_t pv_sig_end, bool is_hi,
           const PvTokensT &bar, const PvAddrs &pa, const SlmViewT &slm,
           const MmaVDeq::AVector sel_v[4], MmaPV::DVector o_acc[8][4]) {
    run_tile_body<IntraCore32>(slot, t_local, pv_sig_end, bar, slm, o_acc,
                               [&](MmaPV::AVector(&vt0)[8],
                                   MmaPV::AVector(&vt1)[8], uint32_t &fflag_reg,
                                   MmaPV::BVector(&p_lo)[4],
                                   MmaPV::BVector(&p_hi)[4]) {
                                 KvPolicy::template load_v_and_p<IntraCore32>(
                                     slot, t_local, pv_sig_end, is_hi, bar, pa,
                                     sel_v, vt0, vt1, fflag_reg, p_lo, p_hi);
                               });
  }

  template <typename SlmViewT>
  CUTLASS_DEVICE static void
  stage_f32_hb_pair(const SlmViewT &slm, uint32_t pv_id, uint32_t lane,
                    uint32_t hb_pair, const u32x2 n2_all[4],
                    MmaPV::DVector o_acc[8][4]) {
    auto sEpi = slm.epi_priv_split();
    auto sPo = slm.po_split_f32();
    const uint32_t epi_base = smem_addr(sEpi(int(pv_id), cute::_));
    const uint32_t epi_base_p = pin_slm_addr(epi_base);
    const uint32_t epi_sad_f32 = epi_base + (lane << 7);

    CUTE_UNROLL
    for (int hb_local = 0; hb_local < 2; ++hb_local) {
      const int hb = int(hb_pair << 1) + hb_local;
      CUTE_UNROLL
      for (int cp = 0; cp < 2; ++cp) {
        const int db0 = 4 * cp;
        CUTE_UNROLL
        for (int k = 0; k < 4; ++k) {
          scale_f32_grf8_dup(o_acc[db0 + k][hb], n2_all[hb]);
        }
        XE_SLM_STORE_SCATTERED<32, 0>::copy(o_acc[db0 + 0][hb], epi_sad_f32);
        XE_SLM_STORE_SCATTERED<32, 32>::copy(o_acc[db0 + 1][hb], epi_sad_f32);
        XE_SLM_STORE_SCATTERED<32, 64>::copy(o_acc[db0 + 2][hb], epi_sad_f32);
        XE_SLM_STORE_SCATTERED<32, 96>::copy(o_acc[db0 + 3][hb], epi_sad_f32);
        fence_slm();
        f32x8 q0{}, q1{}, q2{}, q3{};
        XE_SLM_LOAD_BLOCK<512, 0>::copy(epi_base_p, q0);
        XE_SLM_LOAD_BLOCK<512, 512>::copy(epi_base_p, q1);
        XE_SLM_LOAD_BLOCK<512, 1024>::copy(epi_base_p, q2);
        XE_SLM_LOAD_BLOCK<512, 1536>::copy(epi_base_p, q3);
        const uint32_t po_addr =
            pin_slm_addr(smem_addr(sPo(int(pv_id), hb_local, cp, cute::_)));
        XE_SLM_STORE_BLOCK<512, 0>::copy(q0, po_addr);
        XE_SLM_STORE_BLOCK<512, 512>::copy(q1, po_addr);
        XE_SLM_STORE_BLOCK<512, 1024>::copy(q2, po_addr);
        XE_SLM_STORE_BLOCK<512, 1536>::copy(q3, po_addr);
      }
    }
  }
};

// -----------------------------------------------------------------------------
// 4. CollectiveMergeEpilogue: shared 32-SG 2-pass pure-FP32 (m_log2, sum) merge
// -----------------------------------------------------------------------------
struct CollectiveMergeEpilogue {
  struct MergeWeights {
    float m_log2;
    float m_sum;
    float m_max;
    float e0;
    float e1;
  };

  template <typename SlmViewT>
  CUTLASS_DEVICE static MergeWeights
  load_and_combine_stats(const SlmViewT &slm0, const SlmViewT &slm1,
                         uint32_t my_hb) {
    float m0 = 0.0f, sum0 = 0.0f, max0 = 0.0f;
    float m1 = 0.0f, sum1 = 0.0f, max1 = 0.0f;
    XE_SLM_LOAD_LANE::copy(slm0.pmref()(int(my_hb), cute::_), m0);
    XE_SLM_LOAD_LANE::copy(slm0.psum()(int(my_hb), cute::_), sum0);
    XE_SLM_LOAD_LANE::copy(slm0.pmax()(int(my_hb), cute::_), max0);
    XE_SLM_LOAD_LANE::copy(slm1.pmref()(int(my_hb), cute::_), m1);
    XE_SLM_LOAD_LANE::copy(slm1.psum()(int(my_hb), cute::_), sum1);
    XE_SLM_LOAD_LANE::copy(slm1.pmax()(int(my_hb), cute::_), max1);

    const float m_log2 = sycl::fmax(m0, m1);
    const float m_max = sycl::fmax(max0, max1);
    const float e0 =
        (sum0 > 0.0f) ? (sum0 * sycl::native::exp2(m0 - m_log2)) : 0.0f;
    const float e1 =
        (sum1 > 0.0f) ? (sum1 * sycl::native::exp2(m1 - m_log2)) : 0.0f;
    return MergeWeights{m_log2, e0 + e1, m_max, e0, e1};
  }

  // Shared 4-quarter pure-FP32 SLM load + blend core.
  template <typename SlmViewT, typename EmitPairFn>
  CUTLASS_DEVICE static void
  blend_four_quarters(const SlmViewT &slm0, const SlmViewT &slm1,
                      uint32_t my_pv, uint32_t my_hb_local, uint32_t my_cp,
                      float w0, float w1, EmitPairFn &&emit_quarters) {
    const uint32_t s0 = pin_slm_addr(smem_addr(slm0.po_split_f32()(
        int(my_pv), int(my_hb_local), int(my_cp), cute::_)));
    const uint32_t s1 = pin_slm_addr(smem_addr(slm1.po_split_f32()(
        int(my_pv), int(my_hb_local), int(my_cp), cute::_)));

    f32x8 p0_q0{}, p1_q0{}, p0_q1{}, p1_q1{}, p0_q2{}, p1_q2{}, p0_q3{},
        p1_q3{};
    XE_SLM_LOAD_BLOCK<512, 0>::copy(s0, p0_q0);
    XE_SLM_LOAD_BLOCK<512, 0>::copy(s1, p1_q0);
    XE_SLM_LOAD_BLOCK<512, 512>::copy(s0, p0_q1);
    XE_SLM_LOAD_BLOCK<512, 512>::copy(s1, p1_q1);
    const f32x8 b_q0 = XE_BLEND_ROW_F32x32x4<0>::apply(p0_q0, p1_q0, w0, w1);
    XE_SLM_LOAD_BLOCK<512, 1024>::copy(s0, p0_q2);
    XE_SLM_LOAD_BLOCK<512, 1024>::copy(s1, p1_q2);
    const f32x8 b_q1 = XE_BLEND_ROW_F32x32x4<4>::apply(p0_q1, p1_q1, w0, w1);
    XE_SLM_LOAD_BLOCK<512, 1536>::copy(s0, p0_q3);
    XE_SLM_LOAD_BLOCK<512, 1536>::copy(s1, p1_q3);
    const f32x8 b_q2 = XE_BLEND_ROW_F32x32x4<8>::apply(p0_q2, p1_q2, w0, w1);
    const f32x8 b_q3 = XE_BLEND_ROW_F32x32x4<12>::apply(p0_q3, p1_q3, w0, w1);
    emit_quarters(b_q0, b_q1, b_q2, b_q3);
  }
};

} // namespace common
} // namespace FLASH_NAMESPACE
