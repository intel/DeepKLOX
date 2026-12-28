/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- decode kernel for Xe3P (bf16 and fp8 KV).
//
// Decode batches have too few rows to fill the machine one row per
// sub-group, so the selection of each (row, KV head) is partitioned twice:
//
//   * LOCAL partitions inside a work-group: its SGS x LOCAL sub-groups (head
//     slices x local partitions) take interleaved 16-token tiles, then combine
//     their raw accumulators through SLM, 64 dims at a time, and normalise
//     once (no per-partition LSE);
//   * n_splits global partitions across work-groups (BlockIdxZ), each writing
//     one log2-space partial for qsa_merge_splitkv_kernel_t.  With
//     n_splits == 1 the work-group writes the bf16 output itself and there is
//     no merge.
//
// Tile tt of the selection belongs to global split (tt / LOCAL) % n_splits and
// local partition tt % LOCAL.  Each sub-group holds 3 heads at TP8 and 6
// otherwise, so a TP2
// head group (12) runs as two head slices that read the same K/V lines (L1
// hits for the second); that beat one 12-head sub-group per row in decode,
// where the selected KV is streamed from DRAM and the extra sub-groups add
// memory-level parallelism.  See qsa_attn_common.hpp for the per-tile data
// flow.

#pragma once

#include "qsa_attn_common.hpp"
#include "qsa_mxfp4_bdpas.hpp"
#include "cutlass/fast_math.h"

namespace FLASH_NAMESPACE {

namespace qsa_attn {

inline constexpr int kDecodeHeadsPerSg = 6;
inline constexpr int kDecodeGrfSize = 512;

// LOCAL: local partitions per work-group (1, 2, 4, 8 or 16).  Blocks: the
// selection holds compression blocks (BlockSelection).  ElementKV: bf16 or
// e4m3 K/V cache.  SingleSlice: keep all 12 bf16 heads in one sub-group so K/V
// are read once per partition instead of twice across two 6-head slices.
template <int HeadGroupNum, int LOCAL, bool FastDiv = false,
          bool Blocks = false, class ElementKV = cutlass::bfloat16_t,
          bool ShortK = false, bool WideK = false, bool SingleSlice = false>
class qsa_decode_kernel_t {
public:
  static constexpr int HEADS_PER_SG =
      (SingleSlice && HeadGroupNum == 12 &&
       std::is_same_v<ElementKV, cutlass::bfloat16_t>)
          ? 12
          : (HeadGroupNum == 3
                 ? 3
                 : ((HeadGroupNum == 4 || HeadGroupNum == 8)
                        ? 4
                        : kDecodeHeadsPerSg));
  static_assert(HeadGroupNum % HEADS_PER_SG == 0);
  using Attn = RowAttn<HEADS_PER_SG, ElementKV>;
  static constexpr int T = kTileTokens;
  static constexpr int M = Attn::M;
  static constexpr int MCH = Attn::MCH;
  // Dims per lane dword: 2 for bf16, 4 for e4m3.  O tile (jg, q) is dim
  // E (16 jg + l) + q.
  static constexpr int E = Attn::E;
  // E bf16 output (or gate) values of one lane.
  using OutVec = sycl::vec<uint32_t, E / 2>;
  static constexpr int SGS = HeadGroupNum / HEADS_PER_SG; // head slices
  static constexpr int N_SG = SGS * LOCAL;
  static constexpr int threads_per_wg = N_SG * kSubgroupSize;

  // Local reduction: dims exchanged per round and the O tiles they cover.
  static constexpr int CH = (LOCAL <= 4) ? 256 : 128;
  static constexpr int CH_TILES = CH / 16;
  static constexpr int ROUNDS = kHeadDim / CH;
  struct Shared {
    float o[N_SG][HEADS_PER_SG][CH_TILES][kSubgroupSize];
    float m[N_SG][HEADS_PER_SG];
    float l[N_SG][HEADS_PER_SG];
  };
  static constexpr int SharedStorageSize =
      LOCAL > 1 ? int(sizeof(Shared)) : kScratchBytes;
  using Params =
      std::conditional_t<Blocks, QsaSparseAttnBlockParams,
                         std::conditional_t<FastDiv, QsaSparseAttnFastDivParams,
                                            QsaSparseAttnParams>>;
  static_assert(std::is_trivially_copyable_v<Params>);

  CUTLASS_DEVICE
  void operator()(const Params &p, char *smem_buf) const {
#ifdef __SYCL_DEVICE_ONLY__
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int tid = int(ThreadIdxX());
    const int sg = tid / kSubgroupSize;
    const int lane = tid % kSubgroupSize;
    const int slice = sg % SGS;
    const int local = sg / SGS;
    const int row = int(BlockIdxX());
    const int kvh = int(BlockIdxY());
    const int split_id = int(BlockIdxZ());
    const int head0 = kvh * HeadGroupNum + slice * HEADS_PER_SG;
    const float kNegInf = -std::numeric_limits<float>::infinity();

    Attn attn;
    attn.init(reinterpret_cast<const uint16_t *>(p.q_ptr) +
                  int64_t(row) * p.sq_n + int64_t(head0) * p.sq_h,
              p.sq_h);

    const int req = p.t2r_ptr[row];
    const bool req_ok = req >= 0 && req < p.num_requests;
    const int n_splits = p.n_splits;
    const bool split = n_splits > 1;

    // With local partitions, the combined output is stored in (head, E-tile
    // group) units shared out over the local partitions of the slice; a unit
    // is E consecutive O tiles, i.e. E dims per lane.  Their gate is loaded
    // before the tiles, which hide its latency.
    constexpr int TGROUPS = CH_TILES / E; // E-tile groups per round
    constexpr int UNITS = HEADS_PER_SG * TGROUPS;
    constexpr int SG_UNITS = LOCAL > 1 ? (UNITS + LOCAL - 1) / LOCAL : 1;
    OutVec gate[ROUNDS][SG_UNITS];
    if (LOCAL > 1 && !split && p.g_ptr != nullptr) {
      CUTE_UNROLL
      for (int r = 0; r < ROUNDS; ++r) {
        CUTE_UNROLL
        for (int k = 0; k < SG_UNITS; ++k) {
          const int u = local + k * LOCAL;
          if (u < UNITS) {
            const auto *gp = reinterpret_cast<const OutVec *>(
                reinterpret_cast<const uint16_t *>(p.g_ptr) +
                int64_t(row) * p.sg_n + int64_t(head0 + u / TGROUPS) * p.sg_h);
            gate[r][k] = gp[16 * (r * TGROUPS + u % TGROUPS) + lane];
          }
        }
      }
    }

    attend_tiles<Attn, FastDiv, ShortK, WideK>(
        attn, p, selection(p, row),
        p.bt_ptr + int64_t(req_ok ? req : 0) * p.sbt_r, req_ok,
        int64_t(kvh) * p.skv_h,
        /*first=*/split_id * LOCAL + local,
        /*stride=*/n_splits * LOCAL);

    const int64_t ph = (int64_t(split_id) * p.rows + row) * p.num_heads;
    if constexpr (LOCAL == 1) {
      if (split)
        attn.store_partial(p.po_ptr + (ph + head0) * kHeadDim,
                           p.plse_ptr + ph + head0, p.o_scale);
      else
        attn.store_out(reinterpret_cast<uint16_t *>(p.o_ptr) +
                           int64_t(row) * p.so_n + int64_t(head0) * p.so_h,
                       p.so_h, p.o_scale,
                       p.g_ptr != nullptr
                           ? reinterpret_cast<const uint16_t *>(p.g_ptr) +
                                 int64_t(row) * p.sg_n + int64_t(head0) * p.sg_h
                           : nullptr,
                       p.sg_h, p.round_before_gate);
    } else {
      // ---- combine the LOCAL partitions of each head slice through SLM ----
      auto *sh = reinterpret_cast<Shared *>(smem_buf);
      auto wg = sycl::ext::oneapi::this_work_item::get_work_group<1>();
      CUTE_UNROLL
      for (int c = 0; c < MCH; ++c) {
        CUTE_UNROLL
        for (int h = 0; h < M; ++h) {
          const float l = sycl::reduce_over_group(sgrp, attn.lsum[c][h],
                                                  sycl::plus<float>());
          if (lane == 0) {
            sh->m[sg][c * M + h] = attn.mrow[c][h];
            sh->l[sg][c * M + h] = l;
          }
        }
      }
      // Precomputed per-head max, weights, and normalization factors.
      // Computed once in round 0 after the first barrier (which synchronizes sh->m)
      // to avoid an extra work-group barrier while eliminating exp2 from rounds 1-3.
      float head_inv[HEADS_PER_SG];
      float head_lse[HEADS_PER_SG];
      float head_f[LOCAL][HEADS_PER_SG];

      CUTE_UNROLL
      for (int r = 0; r < ROUNDS; ++r) {
        CUTE_UNROLL
        for (int c = 0; c < MCH; ++c) {
          CUTE_UNROLL
          for (int h = 0; h < M; ++h) {
            CUTE_UNROLL
            for (int dl = 0; dl < CH_TILES; ++dl)
              sh->o[sg][c * M + h][dl][lane] = attn.o[c][r * CH_TILES + dl][h];
          }
        }
        sycl::group_barrier(wg);

        if (r == 0) {
          CUTE_UNROLL
          for (int hh = 0; hh < HEADS_PER_SG; ++hh) {
            float mx = kNegInf;
            CUTE_UNROLL
            for (int j = 0; j < LOCAL; ++j)
              mx = sycl::max(mx, sh->m[slice + j * SGS][hh]);
            float den = 0.f;
            CUTE_UNROLL
            for (int j = 0; j < LOCAL; ++j) {
              const int sj = slice + j * SGS;
              const float mj = sh->m[sj][hh];
              const float f = mj > kNegInf ? sycl::native::exp2(mj - mx) : 0.f;
              head_f[j][hh] = f;
              den += sh->l[sj][hh] * f;
            }
            head_inv[hh] = den > 0.f ? p.o_scale / den : 0.f;
            head_lse[hh] = den > 0.f ? mx + sycl::log2(den) : kNegInf;
          }
        }

        CUTE_UNROLL
        for (int k = 0; k < SG_UNITS; ++k) {
          const int u = local + k * LOCAL;
          if (u >= UNITS)
            break;
          const int hh = u / TGROUPS;
          const int jl = u % TGROUPS; // E-tile group within the round
          const float inv = head_inv[hh];
          float v[E];
          CUTE_UNROLL
          for (int q = 0; q < E; ++q)
            v[q] = 0.f;
          CUTE_UNROLL
          for (int j = 0; j < LOCAL; ++j) {
            const int sj = slice + j * SGS;
            const float f = head_f[j][hh];
            CUTE_UNROLL
            for (int q = 0; q < E; ++q)
              v[q] += sh->o[sj][hh][E * jl + q][lane] * f;
          }
          const int head = head0 + hh;
          const int jg = r * TGROUPS + jl; // dims E (16 jg + lane) + q
          if (split) {
            sycl::vec<float, E> pv;
            CUTE_UNROLL
            for (int q = 0; q < E; ++q)
              pv[q] = v[q] * inv;
            // Lane l writes dims 16*E*jg + E*l .. +E-1: one scatter store.
            lane_store<E>(
                reinterpret_cast<uintptr_t>(
                    p.po_ptr + (ph + head) * kHeadDim) +
                    (16 * jg + lane) * E * sizeof(float),
                *reinterpret_cast<const intel::vector_t<uint32_t, E> *>(&pv));
            if (jg == 0 && lane == 0)
              p.plse_ptr[ph + head] = head_lse[hh];
          } else {
            auto *op = reinterpret_cast<OutVec *>(
                reinterpret_cast<uint16_t *>(p.o_ptr) + int64_t(row) * p.so_n +
                int64_t(head) * p.so_h);
            const OutVec g = p.g_ptr != nullptr ? gate[r][k] : OutVec(0u);
            OutVec val;
            CUTE_UNROLL
            for (int q = 0; q < E; q += 2) {
              float out0 = v[q] * inv;
              float out1 = v[q + 1] * inv;
              const uint32_t g_pair = g[q / 2];
              uint32_t lo, hi;
              if (p.g_ptr != nullptr && p.round_before_gate) {
                lo = rounded_gate_bf16(out0, uint16_t(g_pair));
                hi = rounded_gate_bf16(out1, uint16_t(g_pair >> 16));
              } else {
                if (p.g_ptr != nullptr) {
                  const float g0 =
                      float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(
                          uint16_t(g_pair)));
                  const float g1 =
                      float(sycl::bit_cast<sycl::ext::oneapi::bfloat16>(
                          uint16_t(g_pair >> 16)));
                  out0 *= 1.0f / (1.0f + sycl::native::exp(-g0));
                  out1 *= 1.0f / (1.0f + sycl::native::exp(-g1));
                }
                lo =
                    sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(out0));
                hi =
                    sycl::bit_cast<uint16_t>(sycl::ext::oneapi::bfloat16(out1));
              }
              val[q / 2] = lo | (hi << 16);
            }
            op[16 * jg + lane] = val;
          }
        }
        sycl::group_barrier(wg); // the next round overwrites sh->o
      }
    }
#endif
  }
};

template <int HeadGroupNum, int LOCAL, bool Blocks, class ElementKV>
void launch_decode(const QsaSparseAttnParams &p) {
  if constexpr (HeadGroupNum == 12 &&
                std::is_same_v<ElementKV, cutlass::bfloat16_t>) {
    if (p.rows == 40 && p.num_kv_heads == 1 && p.page_shift < 0 &&
        (LOCAL != 8 || p.single_slice)) {
      using Kernel = qsa_decode_kernel_t<HeadGroupNum, LOCAL, true, Blocks,
                                         ElementKV, false, false, LOCAL == 8>;
      typename Kernel::Params fast{};
      if constexpr (Blocks)
        fast = static_cast<const QsaSparseAttnBlockParams &>(p);
      else
        static_cast<QsaSparseAttnParams &>(fast) = p;
      const cutlass::FastDivmod divmod(p.page_size);
      fast.page_multiplier = divmod.multiplier;
      fast.page_divisor_shift = divmod.shift_right;
      launch_kernel<Kernel, kDecodeGrfSize>(
          fast, compat::dim3(p.rows, p.num_kv_heads, p.n_splits),
          Kernel::SharedStorageSize);
      return;
    }
  }
  if constexpr (HeadGroupNum == 12 && LOCAL == 8 &&
                std::is_same_v<ElementKV, cutlass::bfloat16_t>) {
    if (p.single_slice) {
      using Kernel = qsa_decode_kernel_t<HeadGroupNum, LOCAL, false, Blocks,
                                         ElementKV, false, false, true>;
      launch_kernel<Kernel, kDecodeGrfSize>(
          static_cast<const typename Kernel::Params &>(p),
          compat::dim3(p.rows, p.num_kv_heads, p.n_splits),
          Kernel::SharedStorageSize);
      return;
    }
  }
  if constexpr (HeadGroupNum == 12 && (LOCAL == 2 || LOCAL == 4) &&
                std::is_same_v<ElementKV, cutlass::bfloat16_t>) {
    if (p.short_k) {
      using Kernel =
          qsa_decode_kernel_t<HeadGroupNum, LOCAL, false, Blocks, ElementKV, true>;
      launch_kernel<Kernel, kDecodeGrfSize>(
          static_cast<const typename Kernel::Params &>(p),
          compat::dim3(p.rows, p.num_kv_heads, p.n_splits),
          Kernel::SharedStorageSize);
      return;
    }
  }
  if constexpr (LOCAL >= 8 &&
                std::is_same_v<ElementKV, cutlass::bfloat16_t>) {
    if (p.wide_k) {
      using Kernel = qsa_decode_kernel_t<HeadGroupNum, LOCAL, false, Blocks,
                                         ElementKV, false, true>;
      launch_kernel<Kernel, kDecodeGrfSize>(
          static_cast<const typename Kernel::Params &>(p),
          compat::dim3(p.rows, p.num_kv_heads, p.n_splits),
          Kernel::SharedStorageSize);
      return;
    }
  }
  using Kernel =
      qsa_decode_kernel_t<HeadGroupNum, LOCAL, false, Blocks, ElementKV>;
  launch_kernel<Kernel, kDecodeGrfSize>(
      static_cast<const typename Kernel::Params &>(p),
      compat::dim3(p.rows, p.num_kv_heads, p.n_splits),
      Kernel::SharedStorageSize);
}

template <int HeadGroupNum, bool Blocks, class ElementKV>
void launch_decode_partitions(const QsaSparseAttnParams &p) {
  switch (p.local_splits) {
  case 1:
    launch_decode<HeadGroupNum, 1, Blocks, ElementKV>(p);
    break;
  case 2:
    launch_decode<HeadGroupNum, 2, Blocks, ElementKV>(p);
    break;
  case 4:
    launch_decode<HeadGroupNum, 4, Blocks, ElementKV>(p);
    break;
  case 8:
    launch_decode<HeadGroupNum, 8, Blocks, ElementKV>(p);
    break;
  case 16:
    launch_decode<HeadGroupNum, 16, Blocks, ElementKV>(p);
    break;
  default:
    TORCH_CHECK(false, "QSA decode: local_splits must be 1, 2, 4, 8 or 16, got ",
                p.local_splits);
  }
}

template <int HeadGroupNum, class ElementKV>
void run_decode(const QsaSparseAttnParams &p) {
  if (p.blocks)
    launch_decode_partitions<HeadGroupNum, true, ElementKV>(p);
  else
    launch_decode_partitions<HeadGroupNum, false, ElementKV>(p);
  if (p.n_splits > 1)
    launch_qsa_merge_splitkv<kHeadDim>(p);
}

} // namespace qsa_attn

template <class KERNEL_TRAITS>
void run_qsa_decode(const QsaSparseAttnParams &p) {
  qsa_attn::run_decode<KERNEL_TRAITS::HEAD_GROUP_NUM, cutlass::bfloat16_t>(p);
}

template <class KERNEL_TRAITS>
void run_qsa_decode_fp8(const QsaSparseAttnParams &p) {
  qsa_attn::run_decode<KERNEL_TRAITS::HEAD_GROUP_NUM, cutlass::float_e4m3_t>(p);
}

template <class KERNEL_TRAITS>
void run_qsa_decode_mxfp4(const QsaSparseAttnParams &p) {
  if (qsa_mxfp4_bdpas::maybe_run_decode<KERNEL_TRAITS::HEAD_GROUP_NUM>(p)) return;
  qsa_attn::run_decode<KERNEL_TRAITS::HEAD_GROUP_NUM, qsa_attn::Mxfp4Element>(p);
}

} // namespace FLASH_NAMESPACE
