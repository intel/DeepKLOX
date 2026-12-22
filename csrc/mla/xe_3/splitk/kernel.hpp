/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include "../../../namespace_config.h"
#include "../../../register_policy.h"
#include "../../../sycl_launch.h"
#include "../common/collective_roles.hpp"
#include "bf16_kv_ring.hpp"

#include <cute/tensor.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <limits>

// Tiny-Batch 2-Kernel Split-K for V4.1 MXFP8 Sparse MLA on Intel Xe3P (CRI):
//   - K1 (FlashMlaSplitK1Kernel): single-segment 32-SG x 512-GRF kernel
//     sharing warp-specialized collectives from common/collective_roles.hpp.
//   - K2 (FlashMlaSplitK2Kernel): 16-SG x 128-GRF L2-hot FP32
//     reduction kernel with coalesced 64 B (m_log2, sum) metadata loads,
//     parallel SIMD16 attn_sink normalization, and single final BF16 store.

namespace FLASH_NAMESPACE {
namespace splitk {

using namespace common;

namespace syclex = sycl::ext::oneapi::experimental;

inline constexpr int kMaxSplitKWgs = 32;
// Per-split FP32 partial-O stride: (h_blocks * 32 + 1) * 256 floats
// (65 KiB for H64, 33 KiB for H32, 17 KiB for H16). The odd +1 KiB pad
// prevents L2 set/bank aliasing when striding across splits.
using common::splitk_opart_stride_bytes;
using common::splitk_opart_stride_elems;
inline constexpr int64_t splitk_meta_stride_bytes(int h_blocks) {
  return int64_t(h_blocks) * 16ll * int64_t(sizeof(float));
}
inline constexpr int64_t kSplitKOPartStrideElems =
    splitk_opart_stride_elems(int(kHeadBlocks));
inline constexpr int64_t kSplitKOPartStrideBytes =
    splitk_opart_stride_bytes(int(kHeadBlocks));
inline constexpr int64_t kSplitKMetaStrideBytes =
    splitk_meta_stride_bytes(int(kHeadBlocks));

// Split-K global workspace tensors (all strides int64-safe for SO-1/SO-2):
//   - meta : [tok:s_q, split:S, hb:h_blocks, lane:16] of float
//   - opart: [tok:s_q, split:S, hb:h_blocks, chunk:16, head:16, col:32] of
//            bfloat16 (explicitly narrowed at K1 epilogue, matching main's
//            Split-KV o_accum contract)
template <typename FloatPtr>
CUTLASS_DEVICE auto
make_gmem_splitk_meta_tensor(FloatPtr base, uint32_t s_q, uint32_t split_wgs,
                             uint32_t h_blocks = kHeadBlocks) {
  const int64_t heads = int64_t(h_blocks) * int64_t(kSubgroupSize);
  return cute::make_tensor(
      cute::make_gmem_ptr(base),
      cute::make_layout(
          cute::make_shape(int64_t(s_q), int64_t(split_wgs), int64_t(h_blocks),
                           cute::Int<kSubgroupSize>{}),
          cute::make_stride(int64_t(split_wgs) * heads, heads,
                            cute::Int<kSubgroupSize>{}, cute::Int<1>{})));
}

template <typename BytePtr>
CUTLASS_DEVICE auto
make_gmem_splitk_opart_tensor(BytePtr base, uint32_t s_q, uint32_t split_wgs,
                              uint32_t h_blocks = kHeadBlocks) {
  using Bf16Ptr =
      std::conditional_t<std::is_const_v<std::remove_pointer_t<BytePtr>>,
                         const cutlass::bfloat16_t *, cutlass::bfloat16_t *>;
  const int64_t s_stride = splitk_opart_stride_elems(int(h_blocks));
  return cute::make_tensor(
      cute::make_gmem_ptr(reinterpret_cast<Bf16Ptr>(base)),
      cute::make_layout(
          cute::make_shape(int64_t(s_q), int64_t(split_wgs), int64_t(h_blocks),
                           cute::Int<kChunks>{}, cute::Int<kSubgroupSize>{},
                           cute::Int<kScaleGroup>{}),
          cute::make_stride(int64_t(split_wgs) * s_stride, s_stride,
                            cute::Int<16 * 512>{}, cute::Int<512>{},
                            cute::Int<kScaleGroup>{}, cute::Int<1>{})));
}

// Split-K1 partial-O merge barrier (all 32 SGs).
using BarSplitKMerge =
    XeNamedBarrier<30, XeBarrierRole::ProducerConsumer, 32, 32, false>;

// Split-K1 BF16 QK atom, addresses, and segment loop.
template <bool NullSrc0, int KHalf, int QHalf> struct XE_MMA_QK_BF16 {
  using KPageVec = cute::intel::ushort16;

  CUTLASS_DEVICE static void fma(MmaPV::DVector &acc, const KPageVec &k_page,
                                 const u32x16 &q_chunk) {
    static_assert(QHalf == 0 || QHalf == 1);
    constexpr int kBByteOff = QHalf * int(sizeof(MmaPV::BVector));
    const auto a_half = slice_k_half<KHalf, 8, MmaPV::AVector>(k_page);
    if constexpr (NullSrc0) {
      MmaPV::fma<kBByteOff>(acc, a_half, q_chunk);
    } else {
      MmaPV::fma<kBByteOff>(acc, a_half, q_chunk, acc);
    }
  }
};

struct SplitKQkAddrs {
  PingPong<uint32_t> kv_base;
  PingPong<uint32_t> s_off;

  CUTLASS_DEVICE static SplitKQkAddrs make(const Bf16SplitKSlmTensors &slm,
                                           uint32_t q_id) {
    SplitKQkAddrs r{};
    PingPong<uint32_t> unused_ksc{};
    Bf16KvPolicy::init_qk_kv_addrs(slm, r.kv_base, unused_ksc);
    r.s_off = {pin_grf<true>(smem_addr(slm.s_tile()(int(q_id), 0, cute::_))),
               pin_grf<true>(smem_addr(slm.s_tile()(int(q_id), 1, cute::_)))};
    return r;
  }
};

template <class Engine, class Layout>
CUTLASS_DEVICE void
load_q_bf16_resident(const cute::Tensor<Engine, Layout> &gQ_tok, uint32_t y_q,
                     u32x16 q_bf[16]) {
  const Xe2DBlockPayload q_hdr0 = make_xe2d_q_payload(gQ_tok, 0u, y_q);
  const Xe2DBlockPayload q_hdr1 = make_xe2d_q_payload(gQ_tok, 128u, y_q);
  cute::for_each(cute::make_int_sequence<8>{}, [&](auto g_c) {
    constexpr int g = decltype(g_c)::value;
    XE_LOAD_2D_Q<16 * g>::copy(q_hdr0, q_bf[g]);
  });
  cute::for_each(cute::make_int_sequence<8>{}, [&](auto g_c) {
    constexpr int g = decltype(g_c)::value;
    XE_LOAD_2D_Q<16 * g>::copy(q_hdr1, q_bf[8 + g]);
  });
}

CUTLASS_DEVICE void
run_tile_bf16(int slot, bool is_hi,
              const typename CollectivePipeline<true>::QkTokens &bar,
              const SplitKQkAddrs &qa, const u32x16 q_bf[16]) {
  typename XE_MMA_QK_BF16<true, 0, 0>::KPageVec k_ring[6][4];
  const uint32_t kv_base = qa.kv_base(slot);
  auto load_k_stage = [&](auto stg_c, auto g_c) {
    constexpr int stg = decltype(stg_c)::value;
    constexpr int g = decltype(g_c)::value;
    if constexpr (g == 0) {
      bar.wait_kv(slot, is_hi);
    }
    XE_SLM_LOAD_BLOCK_X4<g * 2048, true>::copy(kv_base, k_ring[stg][0],
                                               k_ring[stg][1], k_ring[stg][2],
                                               k_ring[stg][3]);
  };

  load_k_stage(cute::Int<0>{}, cute::Int<0>{});
  load_k_stage(cute::Int<1>{}, cute::Int<1>{});
  load_k_stage(cute::Int<2>{}, cute::Int<2>{});
  load_k_stage(cute::Int<3>{}, cute::Int<3>{});

  MmaPV::DVector st[4];
  cute::for_each(cute::make_int_sequence<8>{}, [&](auto gg_c) {
    constexpr int gg = decltype(gg_c)::value;
    constexpr int g0 = 2 * gg;
    constexpr int g1 = g0 + 1;
    constexpr int s0 = g0 % 6;
    constexpr int s1 = g1 % 6;
    cute::for_each(cute::make_int_sequence<4>{}, [&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      constexpr int p_idx = kb >> 1;
      constexpr int half = kb & 1;
      XE_MMA_QK_BF16<(gg == 0), half, 0>::fma(st[kb], k_ring[s0][p_idx],
                                              q_bf[g0]);
      XE_MMA_QK_BF16<false, half, 1>::fma(st[kb], k_ring[s0][2 + p_idx],
                                          q_bf[g0]);
      XE_MMA_QK_BF16<false, half, 0>::fma(st[kb], k_ring[s1][p_idx], q_bf[g1]);
      XE_MMA_QK_BF16<false, half, 1>::fma(st[kb], k_ring[s1][2 + p_idx],
                                          q_bf[g1]);
      if constexpr (kb == 3 && g0 + 4 < 16) {
        load_k_stage(cute::Int<(g0 + 4) % 6>{}, cute::Int<g0 + 4>{});
        load_k_stage(cute::Int<(g0 + 5) % 6>{}, cute::Int<g0 + 5>{});
      }
    });
  });

  XE_SLM_STORE_BLOCK_X4_FENCE::copy(st[0], st[1], st[2], st[3], qa.s_off(slot));
  bar.signal_s_ready(slot);
}

template <class Engine, class Layout>
CUTLASS_DEVICE void
run_bf16_segment(const cute::Tensor<Engine, Layout> &gQ_tok, uint32_t y_q,
                 uint32_t n_tiles, bool is_hi,
                 const typename CollectivePipeline<true>::QkTokens &bar,
                 const SplitKQkAddrs &qa) {
  u32x16 q_bf[16];
  load_q_bf16_resident(gQ_tok, y_q, q_bf);
#pragma nounroll
  for (uint32_t t_local = 0u; t_local < n_tiles; ++t_local) {
    run_tile_bf16(int(t_local & 1u), is_hi, bar, qa, q_bf);
  }
}

CUTLASS_DEVICE void run_splitk1_pass(const Bf16SplitKSlmTensors &slm0,
                                     const Bf16SplitKSlmTensors &slm1,
                                     uint32_t orig_sg, uint32_t tok,
                                     uint32_t s_q, uint32_t swg,
                                     uint32_t split_wgs, uint32_t hb_pair,
                                     uint8_t *o_part, float *lse_part,
                                     float *sum_part, float *max_part) {
  fence_slm();
  BarSplitKMerge::arrive_and_wait(false);

  const uint32_t my_pv = orig_sg >> 2;
  const uint32_t my_hb_local = (orig_sg >> 1) & 1u;
  const uint32_t my_hb = (hb_pair << 1) + my_hb_local;
  const uint32_t my_cp = orig_sg & 1u;
  const float kInf = std::numeric_limits<float>::infinity();

  const auto mw =
      CollectiveMergeEpilogue::load_and_combine_stats(slm0, slm1, my_hb);

  if (my_pv == 0u && my_cp == 0u) {
    auto gLseP = make_gmem_splitk_meta_tensor(lse_part, s_q, split_wgs);
    auto gSumP = make_gmem_splitk_meta_tensor(sum_part, s_q, split_wgs);
    XE_GMEM_STORE_BLOCK<64, false>::copy((mw.m_sum > 0.0f) ? mw.m_log2 : -kInf,
                                         gLseP(tok, swg, int(my_hb), cute::_));
    XE_GMEM_STORE_BLOCK<64, false>::copy(mw.m_sum,
                                         gSumP(tok, swg, int(my_hb), cute::_));
    if (max_part != nullptr) {
      auto gMaxP = make_gmem_splitk_meta_tensor(max_part, s_q, split_wgs);
      XE_GMEM_STORE_BLOCK<64, false>::copy(
          mw.m_max, gMaxP(tok, swg, int(my_hb), cute::_));
    }
  }

  const float inv_sum =
      (mw.m_sum > 0.0f) ? sycl::native::recip(mw.m_sum) : 0.0f;
  const float w0 = mw.e0 * inv_sum;
  const float w1 = mw.e1 * inv_sum;

  auto gOPart = make_gmem_splitk_opart_tensor(o_part, s_q, split_wgs);
  const int d_chunk = int((my_pv << 1) + my_cp);

  CollectiveMergeEpilogue::blend_four_quarters(
      slm0, slm1, my_pv, my_hb_local, my_cp, w0, w1,
      [&](const f32x8 &b_q0, const f32x8 &b_q1, const f32x8 &b_q2,
          const f32x8 &b_q3) {
        // Explicit FP32 -> BF16 partial store (matches main Split-KV o_accum).
        const cute::intel::ushort16 out_lo =
            common::pack_f32x8_pair_to_bf16(b_q0, b_q1);
        const cute::intel::ushort16 out_hi =
            common::pack_f32x8_pair_to_bf16(b_q2, b_q3);
        XE_GMEM_STORE_BLOCK<512, false>::copy(
            out_lo, gOPart(tok, swg, int(my_hb), d_chunk, 0, cute::_));
        XE_GMEM_STORE_BLOCK<512, false>::copy(
            out_hi, gOPart(tok, swg, int(my_hb), d_chunk, 8, cute::_));
      });

  if (hb_pair == 0u) {
    CollectivePipeline<true>::BarMergePass0Done::arrive_and_wait(false);
  }
}

struct SplitK1Args : ProblemArgs {
  uint8_t *__restrict__ o_part;
  float *__restrict__ lse_part;
  float *__restrict__ sum_part;
  float *__restrict__ max_part;
  uint32_t split_wgs;
};
static_assert(std::is_trivially_copyable_v<SplitK1Args>);

struct SplitK2Args {
  const uint8_t *__restrict__ o_part;
  const float *__restrict__ lse_part;
  const float *__restrict__ sum_part;
  const float *__restrict__ max_part;
  const float *__restrict__ attn_sink;
  cutlass::bfloat16_t *__restrict__ out;
  float *__restrict__ lse;
  float *__restrict__ max_logits;

  uint32_t s_q;
  uint32_t split_wgs;
  uint32_t db_wgs;
  uint32_t hg_mask;
  uint32_t h_blocks;
};

template <int ChunksPerSg> struct FlashMlaSplitK2Traits {
  static_assert(ChunksPerSg == 2 || ChunksPerSg == 4 || ChunksPerSg == 8,
                "ChunksPerSg must be 2, 4, or 8");
  static constexpr int SUBGROUP_SIZE = int(kSubgroupSize);
  static constexpr int NUM_SUBGROUPS = 16;
  static constexpr int NUM_THREADS = NUM_SUBGROUPS * SUBGROUP_SIZE;

  struct alignas(kSlmBankPad) SharedStorage {
    float mref[kMaxSplitKWgs * 17];
    float sum[kMaxSplitKWgs * 17];
    float mx[kMaxSplitKWgs * 17];
  };
  static constexpr size_t SharedStorageSize = sizeof(SharedStorage);
};

template <bool WideKv, SplitKKvMode Mode = SplitKKvMode::kFp8>
struct FlashMlaSplitK1Kernel {
  using Traits = PersistentTraits<true>;
  using SharedStorage = typename Traits::SharedStorage;
  static constexpr size_t SharedStorageSize = Traits::SharedStorageSize;
  static constexpr float kLowS = -std::numeric_limits<float>::infinity();

  using SlmView = Bf16SplitKSlmTensors;
  using Pipe = CollectivePipeline<true>;
  using KvLoader = CollectiveKvLoader<WideKv, Bf16KvPolicy>;
  using LdSmxLoop = SplitKLdSmxMainloop<WideKv, Mode>;
  using PvMma = CollectivePvMma<Bf16KvPolicy>;

  SplitK1Args a;

  auto get(syclex::properties_tag) const {
    return syclex::properties{
        syclex::sub_group_size<Traits::SUBGROUP_SIZE>,
        DEEPKLOX_GRF_PROP(512),
        syclex::work_group_scratch_size(SharedStorageSize),
    };
  }

  // ---------------------------------------------------------------------------
  // ROLE 0: 8 PV SGs per half
  // ---------------------------------------------------------------------------
  CUTLASS_DEVICE void run_pv_role(const SlmView &slm0, const SlmView &slm1,
                                  const SlmView &slm, uint32_t orig_sg,
                                  uint32_t pv_id, uint32_t lane, uint32_t tok,
                                  uint32_t swg, uint32_t n_tiles,
                                  bool is_hi) const {
    const MmaVDeq::AVector sel_v[4]{};
    const auto pa = PvMma::PvAddrs::make(slm, pv_id, lane);
    const auto bar = Pipe::PvTokens::make(is_hi);

    MmaPV::DVector o_acc[8][4];
    PvMma::clear_acc(o_acc);

    const uint32_t pv_sig_end = (n_tiles >= 2u) ? (n_tiles - 2u) : 0u;
#pragma nounroll
    for (uint32_t t_local = 0u; t_local < n_tiles; ++t_local) {
      const int slot = int(t_local & 1u);
      bar.wait_kv(slot, is_hi);
      PvMma::template run_tile<true>(slot, t_local, pv_sig_end, is_hi, bar, pa,
                                     slm, sel_v, o_acc);
    }

    Pipe::BarNReadyCons::arrive_and_wait(is_hi);
    f32x4 n_all{};
    XE_SLM_LOAD_BLOCK<256>::copy(slm.n_norm(/*is_split=*/true)(0, cute::_),
                                 n_all);
    const u32x2 n2_all[4] = {
        dup_f32_grf2(n_all[0]),
        dup_f32_grf2(n_all[1]),
        dup_f32_grf2(n_all[2]),
        dup_f32_grf2(n_all[3]),
    };

    for (uint32_t pass = 0u; pass < 2u; ++pass) {
      PvMma::stage_f32_hb_pair(slm, pv_id, lane, pass, n2_all, o_acc);
      run_splitk1_pass(slm0, slm1, orig_sg, tok, a.s_q, swg, a.split_wgs, pass,
                       a.o_part, a.lse_part, a.sum_part, a.max_part);
    }
  }

  // ---------------------------------------------------------------------------
  // ROLE 1: 4 LD + SMX SGs per half
  // ---------------------------------------------------------------------------
  CUTLASS_DEVICE void run_ld_smx_role(const SlmView &slm, uint32_t smx_id,
                                      uint32_t lane, uint32_t tok,
                                      uint32_t len_idx, uint32_t t_begin,
                                      uint32_t n_tiles, bool is_hi) const {
    const uint32_t main_blocks = (a.topk + kTile - 1u) / kTile;
    const float sm_s = a.sm_scale_log2;
    const float kInf = std::numeric_limits<float>::infinity();
    const bool has_extra = (a.extra_topk > 0u) && (a.extra_s_kv > 0u);

    const auto st = LdSmxLoop::PinnedState::make(
        slm, smx_id, lane, sm_s, smx_tau_for_tiles(a.total_blocks), kLowS,
        is_hi);
    const KvLoader loader{a.kv,
                          a.extra_kv,
                          a.s_kv,
                          a.extra_s_kv,
                          a.stride_kv_block,
                          a.stride_extra_kv_block,
                          a.page_shift(),
                          a.page_mask(),
                          a.extra_page_shift(),
                          a.extra_page_mask(),
                          a.row_bytes()};
    const uint32_t idx_tok = tok >> a.hg_shift();
    const int32_t *idx_main_row =
        a.indices + int64_t(idx_tok) * a.stride_indices_s_q;
    const int32_t *idx_ex_row =
        a.extra_indices + int64_t(idx_tok) * a.stride_extra_indices_s_q;

    const bool t0_is_ex = (t_begin >= main_blocks);
    const uint32_t t0_blk_pos = (t0_is_ex ? (t_begin - main_blocks) : t_begin)
                                << 5;
    const uint32_t t0_pos0 = t0_blk_pos + (smx_id << 3);
    const uint32_t t0_p0_end = t0_pos0 + 8u;
    const uint32_t t0_cap = t0_is_ex ? a.extra_topk : a.topk;
    const bool can_spec0 = (t0_p0_end <= t0_cap);
    const int32_t *t0_idx_ptr =
        (t0_is_ex ? idx_ex_row : idx_main_row) + t0_pos0;

    uint32_t main_len = 0u, ex_len = 0u, spec_idx0 = 0xFFFFFFFFu;
    LdSmxLoop::load_lengths_and_spec_idx0(
        a.topk_length, a.extra_topk_length, a.topk, a.extra_topk, len_idx,
        can_spec0, t0_idx_ptr, main_len, ex_len, spec_idx0);

    float m_ref = kLowS;
    float m_true = kLowS;
    float l_sum = 0.0f;

    typename LdSmxLoop::KvBuf kv_buf;
    const uint32_t t0_len = t0_is_ex ? ex_len : main_len;
    uint32_t idx_cur =
        (__builtin_expect(can_spec0 && (t0_p0_end <= t0_len), 1))
            ? spec_idx0
            : KvLoader::load_idx8(t_begin, main_blocks, main_len, ex_len,
                                  idx_main_row, idx_ex_row, smx_id, lane);
    LdSmxLoop::gather_first(loader, t_begin, main_blocks, idx_cur, lane,
                            kv_buf);
    idx_cur =
        (n_tiles > 1u)
            ? KvLoader::load_idx8(t_begin + 1u, main_blocks, main_len, ex_len,
                                  idx_main_row, idx_ex_row, smx_id, lane)
            : 0xFFFFFFFFu;

    LdSmxLoop::run_tiles(slm, loader, st, smx_id, lane, t_begin, n_tiles,
                         main_blocks, main_len, ex_len, idx_main_row,
                         idx_ex_row, has_extra, is_hi, kv_buf, idx_cur, m_ref,
                         m_true, l_sum);

    const float m_ref_log2 = m_ref * sm_s;
    const float m_true_log2 = m_true * sm_s;
    const float snosk = l_sum;
    const float inv_den = (l_sum > 0.0f) ? sycl::native::recip(l_sum) : 0.0f;

    slm.n_norm(true)(int(smx_id), int(lane)) = inv_den;
    fence_slm();
    const float max_val = (snosk > 0.0f) ? (m_true_log2 * LOG_E_2) : -kInf;
    Pipe::BarNReadyProd::arrive(is_hi);
    slm.pmref()(int(smx_id), int(lane)) = (snosk > 0.0f) ? m_ref_log2 : -kInf;
    slm.psum()(int(smx_id), int(lane)) = snosk;
    slm.pmax()(int(smx_id), int(lane)) = max_val;
  }

  // ---------------------------------------------------------------------------
  // ROLE 2: 4 QK SGs per half
  // ---------------------------------------------------------------------------
  CUTLASS_DEVICE void run_qk_role(const SlmView &slm, uint32_t q_id,
                                  uint32_t tok, uint32_t n_tiles,
                                  bool is_hi) const {
    const uint32_t y_q = q_id << 4;
    const auto bar = Pipe::QkTokens::make(is_hi);
    const auto qa = SplitKQkAddrs::make(slm, q_id);
    auto gQ = make_gmem_qo_tensor(a.q, a.s_q);
    auto gQ_tok = gQ(tok, cute::_, cute::_);
    run_bf16_segment(gQ_tok, y_q, n_tiles, is_hi, bar, qa);
  }

  [[intel::kernel_args_restrict]] CUTLASS_DEVICE void
  operator()(sycl::nd_item<1> it) const {
    auto *slm_storage = deepklox::scratch_ptr<SharedStorage>();
    uint8_t *slm_raw = slm_storage->data;

    auto sg = it.get_sub_group();
    const uint32_t orig_sg = sg.get_group_linear_id();
    const uint32_t half_id = orig_sg >> 4;
    const bool is_hi = (half_id != 0u);
    uint32_t sg_id = orig_sg & 15u;
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t wg_id = it.get_group_linear_id();

    const uint32_t tok = wg_id / a.split_wgs;
    const uint32_t swg = wg_id - tok * a.split_wgs;
    const uint32_t len_idx = a.div_length_rows(tok);
    const uint32_t total_halves = a.split_wgs << 1;
    const uint32_t h_idx = (swg << 1) + half_id;
    const uint32_t q_t = a.total_blocks / total_halves;
    const uint32_t r_t = a.total_blocks - q_t * total_halves;
    const uint32_t t_begin = h_idx * q_t + (h_idx < r_t ? h_idx : r_t);
    const uint32_t n_tiles = q_t + (h_idx < r_t ? 1u : 0u);

    const SlmView slm0{slm_raw};
    const SlmView slm1{slm_raw + kSlmHalfBytes};
    const SlmView slm = is_hi ? slm1 : slm0;

    if (is_hi && sg_id >= 8u) {
      sg_id ^= 4u;
    }

    if (sg_id < 8u) {
      run_pv_role(slm0, slm1, slm, orig_sg, sg_id, lane, tok, swg, n_tiles,
                  is_hi);
    } else {
      if (sg_id < 12u) {
        run_ld_smx_role(slm, sg_id - 8u, lane, tok, len_idx, t_begin, n_tiles,
                        is_hi);
      } else {
        run_qk_role(slm, sg_id - 12u, tok, n_tiles, is_hi);
      }
      for (uint32_t pass = 0u; pass < 2u; ++pass) {
        run_splitk1_pass(slm0, slm1, orig_sg, tok, a.s_q, swg, a.split_wgs,
                         pass, a.o_part, a.lse_part, a.sum_part, a.max_part);
      }
    }
  }
};

// -----------------------------------------------------------------------------
// K2: L2-Hot Pure-FP32 Split-K Reduction Kernel (16-SG x 128-GRF)
// -----------------------------------------------------------------------------
template <int ChunksPerSg> struct FlashMlaSplitK2Kernel {
  using Traits = FlashMlaSplitK2Traits<ChunksPerSg>;
  using SharedStorage = typename Traits::SharedStorage;
  static constexpr size_t SharedStorageSize = Traits::SharedStorageSize;

  SplitK2Args a;

  auto get(syclex::properties_tag) const {
    return syclex::properties{
        syclex::sub_group_size<Traits::SUBGROUP_SIZE>,
        DEEPKLOX_GRF_PROP(128),
        syclex::work_group_scratch_size(SharedStorageSize),
    };
  }

  [[intel::kernel_args_restrict]] CUTLASS_DEVICE void
  operator()(sycl::nd_item<1> it) const {
    auto *slm_ptr = deepklox::scratch_ptr<SharedStorage>();
    auto meta_layout = cute::make_layout(
        cute::make_shape(cute::Int<kMaxSplitKWgs>{}, cute::Int<16>{}),
        cute::make_stride(cute::Int<17>{}, cute::Int<1>{}));
    auto sMRef =
        cute::make_tensor(cute::make_smem_ptr(slm_ptr->mref), meta_layout);
    auto sSum =
        cute::make_tensor(cute::make_smem_ptr(slm_ptr->sum), meta_layout);
    auto sMax =
        cute::make_tensor(cute::make_smem_ptr(slm_ptr->mx), meta_layout);

    auto sg = it.get_sub_group();
    const uint32_t sg_id = sg.get_group_linear_id();
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t wg_id = it.get_group_linear_id();

    const uint32_t h_blocks = a.h_blocks;
    const int64_t heads = int64_t(h_blocks) * int64_t(kSubgroupSize);
    const uint32_t per_tok_wgs = a.db_wgs * h_blocks;
    const uint32_t tok = wg_id / per_tok_wgs;
    const uint32_t rem = wg_id - tok * per_tok_wgs;
    const uint32_t hb = rem / a.db_wgs;
    const uint32_t db = rem - hb * a.db_wgs;
    const uint32_t S = a.split_wgs;
    const float kInf = std::numeric_limits<float>::infinity();

    auto gLseP = make_gmem_splitk_meta_tensor(a.lse_part, a.s_q, S, h_blocks);
    auto gSumP = make_gmem_splitk_meta_tensor(a.sum_part, a.s_q, S, h_blocks);
    auto gMaxP = make_gmem_splitk_meta_tensor(a.max_part, a.s_q, S, h_blocks);
    const bool do_max =
        (db == 0u) && (a.max_part != nullptr) && (a.max_logits != nullptr);

    auto load_meta_split = [&](uint32_t s) {
      XE_GMEM_LOAD_BLOCK<64>::copy(gLseP(tok, s, int(hb), cute::_),
                                   sMRef(s, lane));
      XE_GMEM_LOAD_BLOCK<64>::copy(gSumP(tok, s, int(hb), cute::_),
                                   sSum(s, lane));
      if (do_max) {
        XE_GMEM_LOAD_BLOCK<64>::copy(gMaxP(tok, s, int(hb), cute::_),
                                     sMax(s, lane));
      }
    };
    if (sg_id < S) {
      load_meta_split(sg_id);
      if (sg_id + 16u < S) {
        load_meta_split(sg_id + 16u);
      }
    }
    fence_slm();
    XeNamedBarrier<1, XeBarrierRole::ProducerConsumer, 16, 16,
                   false>::arrive_and_wait(false);

    const float raw_s0 = (lane < S) ? sSum(lane, sg_id) : 0.0f;
    const float raw_s1 = (lane + 16u < S) ? sSum(lane + 16u, sg_id) : 0.0f;
    const bool v0 = (raw_s0 > 0.0f);
    const bool v1 = (raw_s1 > 0.0f);
    const float fm0 = v0 ? sMRef(lane, sg_id) : -kInf;
    const float fm1 = v1 ? sMRef(lane + 16u, sg_id) : -kInf;

    const float m_log2 = sycl::reduce_over_group(sg, sycl::fmax(fm0, fm1),
                                                 sycl::maximum<float>());
    const float e0 = (v0 && m_log2 > -kInf)
                         ? (raw_s0 * sycl::native::exp2(fm0 - m_log2))
                         : 0.0f;
    const float e1 = (v1 && m_log2 > -kInf)
                         ? (raw_s1 * sycl::native::exp2(fm1 - m_log2))
                         : 0.0f;
    const float m_sum =
        sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
    const float lse_mrg = (m_sum > 0.0f)
                              ? ((m_log2 + sycl::native::log2(m_sum)) * LOG_E_2)
                              : kInf;

    if (db == 0u) {
      const int64_t meta_off =
          int64_t(tok) * heads + int64_t((hb << 4) + sg_id);
      if (a.lse != nullptr && lane == 0u) {
        a.lse[meta_off] = lse_mrg;
      }
      if (do_max) {
        const float mx0 = v0 ? sMax(lane, sg_id) : -kInf;
        const float mx1 = v1 ? sMax(lane + 16u, sg_id) : -kInf;
        const float m_max = sycl::reduce_over_group(sg, sycl::fmax(mx0, mx1),
                                                    sycl::maximum<float>());
        if (lane == 0u) {
          a.max_logits[meta_off] = m_max;
        }
      }
    }

    float inv_den = 0.0f;
    if (a.attn_sink != nullptr) {
      float snk = 0.0f;
      if (m_sum > 0.0f) {
        const float *tok_sink = a.attn_sink + int64_t(tok & a.hg_mask) * heads;
        snk = tok_sink[(hb << 4) + sg_id];
      }
      inv_den = compute_merge_inv_den<true>(m_log2, m_sum, snk);
    } else {
      inv_den = compute_merge_inv_den<false>(m_log2, m_sum, 0.0f);
    }
    const float w0 = e0 * inv_den;
    const float w1 = e1 * inv_den;

    const int d_chunk0 = int(db * uint32_t(ChunksPerSg));
    const int64_t split_stride_b = splitk_opart_stride_bytes(int(h_blocks));
    const uint64_t opart_base =
        reinterpret_cast<uint64_t>(a.o_part) +
        uint64_t(int64_t(tok) * int64_t(S) * split_stride_b +
                 (int64_t(hb) * 8192ll + int64_t(d_chunk0) * 512ll +
                  int64_t(sg_id) * 32ll) *
                     2ll);
    const uint64_t split_step_b = uint64_t(split_stride_b);
    const int64_t out_elem_off =
        (int64_t(tok) * heads + int64_t((hb << 4) + sg_id)) * int64_t(kD) +
        int64_t(db * uint32_t(ChunksPerSg) * kScaleGroup);
    const uint64_t out_ptr =
        reinterpret_cast<uint64_t>(a.out) + uint64_t(out_elem_off) * 2ull;

    auto get_w_const = [&](auto s_c) -> float {
      constexpr uint32_t kS = decltype(s_c)::value;
      if constexpr (kS < 16u) {
        return sycl::group_broadcast(sg, w0, kS);
      } else {
        return sycl::group_broadcast(sg, w1, kS - 16u);
      }
    };

    if constexpr (ChunksPerSg == 2) {
      f32x2 acc0{0.0f, 0.0f};
      f32x2 acc1{0.0f, 0.0f};
      auto fma_split = [&](const cute::intel::ushort2 &v0_,
                           const cute::intel::ushort2 &v1_, float ws) {
        acc0[0] = sycl::fma(common::bf16_bits_to_f32(v0_[0]), ws, acc0[0]);
        acc0[1] = sycl::fma(common::bf16_bits_to_f32(v0_[1]), ws, acc0[1]);
        acc1[0] = sycl::fma(common::bf16_bits_to_f32(v1_[0]), ws, acc1[0]);
        acc1[1] = sycl::fma(common::bf16_bits_to_f32(v1_[1]), ws, acc1[1]);
      };
      uint64_t p_cur = opart_base;
      auto run_blk4 = [&](auto base_c) {
        constexpr uint32_t kB = decltype(base_c)::value;
        if (kB >= S)
          return;
        if (kB + 4u <= S) {
          cute::intel::ushort2 va[4], vb[4];
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto j_c) {
            constexpr int j = decltype(j_c)::value;
            XE_GMEM_LOAD_BLOCK<64>::copy(p_cur, va[j]);
            XE_GMEM_LOAD_BLOCK<64>::copy(p_cur + 1024ull, vb[j]);
            p_cur += split_step_b;
          });
          cute::for_each(cute::make_int_sequence<4>{}, [&](auto j_c) {
            constexpr int j = decltype(j_c)::value;
            fma_split(va[j], vb[j], get_w_const(cute::Int<kB + j>{}));
          });
        } else {
          for (uint32_t s = kB; s < S; ++s) {
            cute::intel::ushort2 va{}, vb{};
            XE_GMEM_LOAD_BLOCK<64>::copy(p_cur, va);
            XE_GMEM_LOAD_BLOCK<64>::copy(p_cur + 1024ull, vb);
            p_cur += split_step_b;
            const float ws = (s < 16u) ? sycl::group_broadcast(sg, w0, s)
                                       : sycl::group_broadcast(sg, w1, s - 16u);
            fma_split(va, vb, ws);
          }
        }
      };
      cute::for_each(cute::make_int_sequence<8>{}, [&](auto i_c) {
        run_blk4(cute::Int<4 * decltype(i_c)::value>{});
      });
      cute::intel::ushort4 out_v;
      out_v[0] = cutlass::bfloat16_t(acc0[0]).storage;
      out_v[1] = cutlass::bfloat16_t(acc0[1]).storage;
      out_v[2] = cutlass::bfloat16_t(acc1[0]).storage;
      out_v[3] = cutlass::bfloat16_t(acc1[1]).storage;
      XE_GMEM_STORE_BLOCK<128, false>::copy(out_v, out_ptr);
    } else {
      constexpr int kSub4 = ChunksPerSg / 4;
      cute::for_each(cute::make_int_sequence<kSub4>{}, [&](auto sub_c) {
        constexpr int kSub = decltype(sub_c)::value;
        uint64_t p_cur = opart_base + uint64_t(kSub) * 4096ull;
        f32x2 acc[4] = {
            f32x2{0.0f, 0.0f},
            f32x2{0.0f, 0.0f},
            f32x2{0.0f, 0.0f},
            f32x2{0.0f, 0.0f},
        };
        auto accum_blk2 = [&](auto base_c) {
          constexpr uint32_t kB = decltype(base_c)::value;
          if (kB >= S)
            return;
          if (kB + 2u <= S) {
            cute::intel::ushort2 v0_[4], v1_[4];
            const uint64_t p0 = p_cur;
            const uint64_t p1 = p_cur + split_step_b;
            p_cur += 2ull * split_step_b;
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              XE_GMEM_LOAD_BLOCK<64>::copy(p0 + uint64_t(c) * 1024ull, v0_[c]);
              XE_GMEM_LOAD_BLOCK<64>::copy(p1 + uint64_t(c) * 1024ull, v1_[c]);
            }
            const float w0_ = get_w_const(cute::Int<kB + 0>{});
            const float w1_ = get_w_const(cute::Int<kB + 1>{});
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              acc[c][0] = sycl::fma(common::bf16_bits_to_f32(v0_[c][0]), w0_,
                                    acc[c][0]);
              acc[c][1] = sycl::fma(common::bf16_bits_to_f32(v0_[c][1]), w0_,
                                    acc[c][1]);
              acc[c][0] = sycl::fma(common::bf16_bits_to_f32(v1_[c][0]), w1_,
                                    acc[c][0]);
              acc[c][1] = sycl::fma(common::bf16_bits_to_f32(v1_[c][1]), w1_,
                                    acc[c][1]);
            }
          } else {
            cute::intel::ushort2 vv[4];
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              XE_GMEM_LOAD_BLOCK<64>::copy(p_cur + uint64_t(c) * 1024ull,
                                           vv[c]);
            }
            p_cur += split_step_b;
            const float ws = get_w_const(cute::Int<kB>{});
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              acc[c][0] =
                  sycl::fma(common::bf16_bits_to_f32(vv[c][0]), ws, acc[c][0]);
              acc[c][1] =
                  sycl::fma(common::bf16_bits_to_f32(vv[c][1]), ws, acc[c][1]);
            }
          }
        };
        cute::for_each(cute::make_int_sequence<3>{}, [&](auto i_c) {
          accum_blk2(cute::Int<2 * decltype(i_c)::value>{});
        });
        if (S > 6u) {
          for (uint32_t s = 6u; s < S; ++s) {
            cute::intel::ushort2 vv[4];
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              XE_GMEM_LOAD_BLOCK<64>::copy(p_cur + uint64_t(c) * 1024ull,
                                           vv[c]);
            }
            p_cur += split_step_b;
            const float ws = (s < 16u) ? sycl::group_broadcast(sg, w0, s)
                                       : sycl::group_broadcast(sg, w1, s - 16u);
            CUTE_UNROLL
            for (int c = 0; c < 4; ++c) {
              acc[c][0] =
                  sycl::fma(common::bf16_bits_to_f32(vv[c][0]), ws, acc[c][0]);
              acc[c][1] =
                  sycl::fma(common::bf16_bits_to_f32(vv[c][1]), ws, acc[c][1]);
            }
          }
        }
        cute::intel::ushort8 out_v;
        CUTE_UNROLL
        for (int c = 0; c < 4; ++c) {
          out_v[2 * c + 0] = cutlass::bfloat16_t(acc[c][0]).storage;
          out_v[2 * c + 1] = cutlass::bfloat16_t(acc[c][1]).storage;
        }
        XE_GMEM_STORE_BLOCK<256, false>::copy(out_v, out_ptr + uint64_t(kSub) *
                                                                   256ull);
      });
    }
  }
};

} // namespace splitk
} // namespace FLASH_NAMESPACE
