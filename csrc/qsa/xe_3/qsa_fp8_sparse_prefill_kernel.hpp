/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Xe3P FP8 QSA fused prefill: attends straight from the paged E4M3 cache.
//
// Q/K use E4M3 DPAS, P/V use FP16 DPAS (V promoted exactly in registers),
// accumulators are FP32, the output is BF16.
//
// One sub-group owns one (query row, KV head) and walks the row's index list
// in 16-token steps, so no compute is spent on unselected tokens.  Nothing is
// pre-packed; the cache is read in place:
//
//   * K^T B operands (lane = token, dword = 4 dims) are one 32-byte-per-lane
//     gather per 32-dim chunk.  A token's contiguous dims are already the
//     4-per-dword VNNI order E4M3 DPAS wants.
//   * V B operands come from the hardware VNNI 2D block load of a
//     [4 tokens x 64 B] block: it packs 4 consecutive physical tokens into one
//     dword per dim, which is exactly a compression group (RATIO 4) of the
//     index list.  A step whose four lane-quads are all such groups takes that
//     path (16 loads per step); any other step (causal tail, -1 padding,
//     arbitrary indices) builds the same registers from four single-token
//     loads per quad plus byte masks, which also zeroes invalid tokens so an
//     unwritten cache slot can never reach the output through 0 * NaN.
//   * E4M3 -> FP16 is the exact bit relocation h = (b + (b & 0x80)) << 7,
//     which yields v * 2^-8 (denormals included); the 2^8 is folded into the
//     output scale.  Working on the even and odd bytes of a dword at once
//     makes the K order of a quad (0, 2, 1, 3), so the lane that holds K index
//     4i+j reads index-list slot 4i+perm(j), perm = swap(1, 2).
//
// The online softmax is lazy: the running row max is only raised when a step
// exceeds it by more than 2^8, so the O rescale is rare and the per-step
// cross-lane reduction is a single value, not one per head.
//
// Register layout (sub-group size 16), HeadGroupNum heads split into DPAS
// repeat counts MA (8) + MB (0 or 4), lane = token for S/P and lane = dim for
// Q/K-chunk/O:
//   S = Q K^T per step: A = Q[M heads, 32 dims] (2D block load, resident),
//   B = K^T[32 dims, 16 tokens] (gather).
//   O += P V per 16-dim tile: A = P[M heads, 16 tokens] (S converted to fp16
//   in place), B = V[16 tokens, 16 dims] built from the VNNI loads.

#pragma once

#include <cstdint>
#include <limits>

#include "../../register_policy.h"
#include <sycl/sycl.hpp>

#include <c10/xpu/XPUStream.h>
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"

// clang-format off
// Same include order constraint as qsa_sparse_attn_kernel.hpp.
#include "cute/tensor.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"
// clang-format on

#include "../../namespace_config.h"
#include "../qsa_fp8.h"
#include "../qsa_kernel_traits.h"

namespace FLASH_NAMESPACE {

namespace qsa_fp8 {
using namespace cute;
inline constexpr int kTileTokens = 16;
inline constexpr int kSubgroups = 16; // rows per work-group
// Head dims are whole 64 B V blocks; 512 would need 24 KB of O accumulator.
inline constexpr bool supported_head_dim(int head_dim) {
  return head_dim == 64 || head_dim == 128 || head_dim == 256;
}
// GQA ratios the build dispatches (3 / 6 / 12 / 16, see qsa_kernel_traits.h).
inline constexpr bool supported(int head_group_num) {
  return head_group_num == 3 || head_group_num == 6 || head_group_num == 12 ||
         head_group_num == 16;
}
} // namespace qsa_fp8

namespace {
using namespace cute;

template <int HeadDim, int HeadGroupNum> class qsa_fp8_sparse_prefill_kernel_t {
public:
  static_assert(qsa_fp8::supported_head_dim(HeadDim),
                "FP8 QSA prefill supports head_dim 64, 128 and 256");
  static_assert(qsa_fp8::supported(HeadGroupNum),
                "FP8 supports head groups 3, 6, 12 and 16");
  // Heads beyond HeadGroupNum in the MA block read zero Q rows and their
  // output rows are clipped by the 2D store.
  static constexpr int MA = HeadGroupNum > 4 ? 8 : 4;
  static constexpr int MB = HeadGroupNum > 8 ? HeadGroupNum - 8 : 0;
  static constexpr int MBX = MB > 0 ? MB : 1; // instantiation-only stand-in
  static_assert(MB == 0 || MB == 4 || MB == 8, "second DPAS block is 0/4/8");
  static constexpr int N_SG = qsa_fp8::kSubgroups;
  static constexpr int ROWS = N_SG;
  static constexpr int SG_SIZE = 16;
  static constexpr int threads_per_wg = N_SG * SG_SIZE;

  static constexpr int T = qsa_fp8::kTileTokens;
  static constexpr int QUADS = T / 4;
  static constexpr int KCHUNKS = HeadDim / 32;  // K^T gathers per step
  static constexpr int DTILES = HeadDim / 16;   // O N-tiles
  static constexpr int QUARTERS = HeadDim / 64; // V 2D loads per quad

  using QKA = XE_DPAS_TT<MA, float, cutlass::float_e4m3_t>;
  using QKB = XE_DPAS_TT<MBX, float, cutlass::float_e4m3_t>;
  using PVA = XE_DPAS_TT<MA, float, cutlass::half_t>;
  using PVB = XE_DPAS_TT<MBX, float, cutlass::half_t>;
  using FragQA = typename QKA::AVector; // e4m3 x 2*MA per lane
  using FragQB = typename QKB::AVector;
  using FragSA = typename QKA::DVector; // float x MA per lane
  using FragSB = typename QKB::DVector;
  using FragPA = typename PVA::AVector; // fp16 x MA per lane
  using FragPB = typename PVB::AVector;
  using FragKB = intel::vector_t<uint32_t, 8>;   // K^T chunk, 8 GRFs
  using FragVRaw = intel::vector_t<uint32_t, 4>; // one VNNI load, 4 d-tiles
  using FragVB = intel::vector_t<uint32_t, 8>;   // fp16 V N-tile, 8 GRFs
  using FragOA = intel::vector_t<uint16_t, MA>;  // bf16 output rows
  using FragOB = intel::vector_t<uint16_t, MBX>;

  using QLoadA = XE_LOAD_2D<8, MA, 32>;
  using QLoadB = XE_LOAD_2D<8, MBX, 32>;
  // [4 tokens x 64 B] -> 4 GRFs, GRF e = dims 16e..16e+15, dword = 4 tokens.
  using VLoad = XE_LOAD_2D_VNNI<8, 4, 64, 16>;
  using OStoreA = XE_STORE_2D<16, MA, 16>;
  using OStoreB = XE_STORE_2D<16, MBX, 16>;

  static constexpr int SharedStorageSize =
      1; // launch policy requires a nonzero size

  using Params = QsaFp8Params;

  CUTLASS_DEVICE
  static uint32_t ballot(const sycl::sub_group &sgrp, bool pred) {
    uint32_t bits = 0;
    sycl::ext::oneapi::group_ballot(sgrp, pred).extract_bits(bits);
    return bits;
  }

  // Two E4M3 bytes (even or odd positions of a dword, already masked to
  // 0x00ff00ff) -> two FP16 halves holding 2^-8 times their values.
  CUTLASS_DEVICE
  static uint32_t promote_pair(uint32_t b) {
    return (b + (b & 0x00800080u)) << 7;
  }

  CUTLASS_DEVICE
  void operator()(const Params &p, char *) const {
#ifdef __SYCL_DEVICE_ONLY__
    auto sgrp = sycl::ext::oneapi::this_work_item::get_sub_group();

    const int num_blocks = int(GridDimX());
    // Heaviest rows first: in a prefill later rows see more context.
    const int block = num_blocks - 1 - int(BlockIdxX());
    const int kvh = int(BlockIdxY());
    const int sg = int(ThreadIdxX()) / SG_SIZE;
    const int lane = int(ThreadIdxX()) % SG_SIZE;
    const int row = block * ROWS + sg;
    if (row >= p.rows)
      return;
    const int head0 = kvh * HeadGroupNum;
    // This lane holds K index `lane`; its token is index-list slot `slot`.
    const int slot = (lane & ~3) | ((lane & 1) << 1) | ((lane >> 1) & 1);

    // ---- Q: resident A operands --------------------------------------------
    const auto q_base = reinterpret_cast<uint64_t>(p.q_ptr) +
                        uint64_t(row) * p.sq_n + uint64_t(head0) * p.sq_h;
    FragQA qa[KCHUNKS];
    FragQB qb[KCHUNKS];
    {
      int *pq = __builtin_IB_subgroup_createBlock2DAddressPayload(
          long(q_base), HeadDim - 1, HeadGroupNum - 1, int(p.sq_h) - 1, 0, 0,
          32, MA, 1);
      CUTE_UNROLL
      for (int c = 0; c < KCHUNKS; ++c) {
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pq, 32 * c);
        QLoadA::copy(pq, reinterpret_cast<uint8_t *>(&qa[c]));
      }
      if constexpr (MB > 0) {
        int *pq2 = __builtin_IB_subgroup_createBlock2DAddressPayload(
            long(q_base + 8 * p.sq_h), HeadDim - 1, HeadGroupNum - 8 - 1,
            int(p.sq_h) - 1, 0, 0, 32, MB, 1);
        CUTE_UNROLL
        for (int c = 0; c < KCHUNKS; ++c) {
          __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pq2, 32 * c);
          QLoadB::copy(pq2, reinterpret_cast<uint8_t *>(&qb[c]));
        }
      }
    }

    FragSA oa[DTILES];
    FragSB ob[DTILES];
    FragSA lsum;
    FragSB lsumb;
    float mrow[MA], mrowb[MBX];
    CUTE_UNROLL
    for (int d = 0; d < DTILES; ++d) {
      CUTE_UNROLL
      for (int h = 0; h < MA; ++h)
        oa[d][h] = 0.f;
      CUTE_UNROLL
      for (int h = 0; h < MBX; ++h)
        ob[d][h] = 0.f;
    }
    // Finite "empty" max: s - mrow then never produces NaN for masked lanes.
    constexpr float kEmptyMax = -1e30f;
    CUTE_UNROLL
    for (int h = 0; h < MA; ++h) {
      lsum[h] = 0.f;
      mrow[h] = kEmptyMax;
    }
    CUTE_UNROLL
    for (int h = 0; h < MBX; ++h) {
      lsumb[h] = 0.f;
      mrowb[h] = kEmptyMax;
    }

    // A row of a request outside the page table (vLLM pads with -1) attends
    // to nothing and writes zeros.
    const int req = p.t2r_ptr[row];
    const bool req_ok = req >= 0 && req < p.num_requests;
    const int32_t *bt = p.bt_ptr + int64_t(req_ok ? req : 0) * p.sbt_r;
    const int32_t *idx = p.idx_ptr + int64_t(row) * p.sidx_r;
    const auto *kbase =
        reinterpret_cast<const uint8_t *>(p.k_cache) + int64_t(kvh) * p.skv_h;
    const int v_x0 = int(kvh * p.skv_h);
    int *pv = __builtin_IB_subgroup_createBlock2DAddressPayload(
        long(reinterpret_cast<uint64_t>(p.v_cache)), int(p.skv_p) - 1,
        p.num_tokens - 1, int(p.skv_p) - 1, v_x0, 0, 16, 4, 4);

    const float scale = p.sm_scale_log2 * p.q_scale * p.k_scale;
    const float kNegInf = -std::numeric_limits<float>::infinity();
    // Raise the running max only when a step exceeds it by this much (log2):
    // P stays below 2^8, well inside fp16.
    constexpr float kLazyMax = 8.f;

    const int ntiles = req_ok ? (p.topk + T - 1) / T : 0;
    for (int tt = 0; tt < ntiles; ++tt) {
      const int col = tt * T + slot;
      const int tok = col < p.topk ? idx[col] : -1;
      // Skip padding steps before touching the page table.
      if (ballot(sgrp, tok >= 0) == 0u)
        continue;
      const int safe = sycl::max(tok, 0);
      const int page = int((uint64_t(safe) * p.page_magic) >> 40);
      const int off = safe - page * p.page_size;
      // Branch-free upstream validity: a token outside the page table, or
      // mapped to a page outside the cache, is unselected.  The loads of such
      // lanes are clamped onto a real token and masked out of S and V.
      const int32_t page_phys = bt[sycl::min(page, p.page_table_width - 1)];
      const bool valid = tok >= 0 && page < p.page_table_width &&
                         page_phys >= 0 && page_phys < p.num_pages;
      const uint32_t word = ballot(sgrp, valid);
      if (word == 0u)
        continue;
      const int phys =
          sycl::clamp(page_phys, 0, p.num_pages - 1) * p.page_size + off;

      // ---- K^T gathers -------------------------------------------------
      const uint8_t *krow = kbase + int64_t(phys) * p.skv_p;
      FragKB kb[KCHUNKS];
      CUTE_UNROLL
      for (int c = 0; c < KCHUNKS; ++c)
        kb[c] = *reinterpret_cast<const FragKB *>(krow + 32 * c);

      // ---- V loads -----------------------------------------------------
      // A quad is a group when its tokens are the 4-aligned physical run
      // base..base+3 in slot order; then one VNNI block load builds its
      // dwords.
      const int base_tok = sycl::select_from_group(sgrp, phys, lane & ~3);
      const bool grouped =
          valid && (base_tok & 3) == 0 && phys == base_tok + (slot & 3);
      const uint32_t gmask = ballot(sgrp, grouped);
      FragVRaw vraw[QUADS][QUARTERS];
      if (gmask == 0xffffu) {
        CUTE_UNROLL
        for (int i = 0; i < QUADS; ++i) {
          const int y = sycl::select_from_group(sgrp, phys, 4 * i);
          CUTE_UNROLL
          for (int q = 0; q < QUARTERS; ++q) {
            __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(pv,
                                                                 v_x0 + 64 * q);
            __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pv, y);
            VLoad::copy(pv, reinterpret_cast<uint32_t *>(&vraw[i][q]));
          }
        }
      } else {
        // Byte b of a quad's dword is K index 4i+perm(b); load that token's
        // row as block row b (rows above the surface read as zero) and keep
        // only byte b, dropped entirely for an invalid token.
        CUTE_UNROLL
        for (int i = 0; i < QUADS; ++i) {
          CUTE_UNROLL
          for (int b = 0; b < 4; ++b) {
            const int src = 4 * i + (((b & 1) << 1) | (b >> 1));
            const int y = sycl::select_from_group(sgrp, phys, src) - b;
            const uint32_t m = ((word >> src) & 1u) ? (0xffu << (8 * b)) : 0u;
            CUTE_UNROLL
            for (int q = 0; q < QUARTERS; ++q) {
              FragVRaw tmp;
              __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(
                  pv, v_x0 + 64 * q);
              __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(pv, y);
              VLoad::copy(pv, reinterpret_cast<uint32_t *>(&tmp));
              if (b == 0)
                vraw[i][q] = tmp & m;
              else
                vraw[i][q] |= tmp & m;
            }
          }
        }
      }

      // ---- S = Q K^T ---------------------------------------------------
      FragSA sa;
      FragSB sb;
      CUTE_UNROLL
      for (int h = 0; h < MA; ++h)
        sa[h] = 0.f;
      CUTE_UNROLL
      for (int h = 0; h < MBX; ++h)
        sb[h] = 0.f;
      CUTE_UNROLL
      for (int c = 0; c < KCHUNKS; ++c) {
        QKA::template fma<0>(sa, qa[c], kb[c], sa);
        if constexpr (MB > 0)
          QKB::template fma<0>(sb, qb[c], kb[c], sb);
      }

      // ---- mask + lazy online softmax (exp2 domain) --------------------
      const bool sel = (word >> lane) & 1u;
      float dmax = kNegInf;
      CUTE_UNROLL
      for (int h = 0; h < MA; ++h) {
        sa[h] = sel ? sa[h] * scale : kNegInf;
        dmax = sycl::max(dmax, sa[h] - mrow[h]);
      }
      if constexpr (MB > 0) {
        CUTE_UNROLL
        for (int h = 0; h < MB; ++h) {
          sb[h] = sel ? sb[h] * scale : kNegInf;
          dmax = sycl::max(dmax, sb[h] - mrowb[h]);
        }
      }
      dmax = sycl::reduce_over_group(sgrp, dmax, sycl::maximum<float>());
      if (dmax > kLazyMax) {
        CUTE_UNROLL
        for (int h = 0; h < MA; ++h) {
          float tmax =
              sycl::reduce_over_group(sgrp, sa[h], sycl::maximum<float>());
          tmax = sycl::max(tmax, mrow[h]);
          const float cor = sycl::native::exp2(mrow[h] - tmax);
          mrow[h] = tmax;
          lsum[h] *= cor;
          CUTE_UNROLL
          for (int d = 0; d < DTILES; ++d)
            oa[d][h] *= cor;
        }
        if constexpr (MB > 0) {
          CUTE_UNROLL
          for (int h = 0; h < MB; ++h) {
            float tmax =
                sycl::reduce_over_group(sgrp, sb[h], sycl::maximum<float>());
            tmax = sycl::max(tmax, mrowb[h]);
            const float cor = sycl::native::exp2(mrowb[h] - tmax);
            mrowb[h] = tmax;
            lsumb[h] *= cor;
            CUTE_UNROLL
            for (int d = 0; d < DTILES; ++d)
              ob[d][h] *= cor;
          }
        }
      }
      FragPA pa;
      FragPB pb;
      CUTE_UNROLL
      for (int h = 0; h < MA; ++h) {
        const float e = sycl::native::exp2(sa[h] - mrow[h]);
        lsum[h] += e;
        pa[h] = sycl::bit_cast<uint16_t>(sycl::half(e));
      }
      if constexpr (MB > 0) {
        CUTE_UNROLL
        for (int h = 0; h < MB; ++h) {
          const float e = sycl::native::exp2(sb[h] - mrowb[h]);
          lsumb[h] += e;
          pb[h] = sycl::bit_cast<uint16_t>(sycl::half(e));
        }
      }

      // ---- O += P V ----------------------------------------------------
      CUTE_UNROLL
      for (int q = 0; q < QUARTERS; ++q) {
        FragVB vb[4];
        CUTE_UNROLL
        for (int i = 0; i < QUADS; ++i) {
          CUTE_UNROLL
          for (int e = 0; e < 4; ++e) {
            const uint32_t x = vraw[i][q][e];
            vb[e][2 * i] = promote_pair(x & 0x00ff00ffu);
            vb[e][2 * i + 1] = promote_pair((x >> 8) & 0x00ff00ffu);
          }
        }
        CUTE_UNROLL
        for (int e = 0; e < 4; ++e) {
          const int d = 4 * q + e;
          PVA::template fma<0>(oa[d], pa, vb[e], oa[d]);
          if constexpr (MB > 0)
            PVB::template fma<0>(ob[d], pb, vb[e], ob[d]);
        }
      }
    }

    // ---- epilogue: normalize, undo the 2^-8 promotion, bf16 2D store ------
    const float oscale = p.v_scale * 256.f;
    float inv[MA], invb[MBX];
    CUTE_UNROLL
    for (int h = 0; h < MA; ++h) {
      const float l =
          sycl::reduce_over_group(sgrp, lsum[h], sycl::plus<float>());
      inv[h] = l > 0.f ? oscale / l : 0.f;
    }
    CUTE_UNROLL
    for (int h = 0; h < MBX; ++h) {
      const float l =
          sycl::reduce_over_group(sgrp, lsumb[h], sycl::plus<float>());
      invb[h] = l > 0.f ? oscale / l : 0.f;
    }
    const auto o_base = reinterpret_cast<uint64_t>(p.o_ptr) +
                        (uint64_t(row) * p.so_n + uint64_t(head0) * p.so_h) * 2;
    int *po = __builtin_IB_subgroup_createBlock2DAddressPayload(
        long(o_base), HeadDim * 2 - 1, HeadGroupNum - 1, int(p.so_h) * 2 - 1, 0,
        0, 16, MA, 1);
    CUTE_UNROLL
    for (int d = 0; d < DTILES; ++d) {
      FragOA ov;
      CUTE_UNROLL
      for (int h = 0; h < MA; ++h)
        ov[h] = sycl::bit_cast<uint16_t>(
            sycl::ext::oneapi::bfloat16(oa[d][h] * inv[h]));
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(po, 16 * d);
      OStoreA::copy(po, reinterpret_cast<const uint16_t *>(&ov));
    }
    if constexpr (MB > 0) {
      int *po2 = __builtin_IB_subgroup_createBlock2DAddressPayload(
          long(o_base + 8 * p.so_h * 2), HeadDim * 2 - 1, HeadGroupNum - 8 - 1,
          int(p.so_h) * 2 - 1, 0, 0, 16, MB, 1);
      CUTE_UNROLL
      for (int d = 0; d < DTILES; ++d) {
        FragOB ov;
        CUTE_UNROLL
        for (int h = 0; h < MB; ++h)
          ov[h] = sycl::bit_cast<uint16_t>(
              sycl::ext::oneapi::bfloat16(ob[d][h] * invb[h]));
        __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(po2, 16 * d);
        OStoreB::copy(po2, reinterpret_cast<const uint16_t *>(&ov));
      }
    }
#endif
  }
};

} // namespace

template <class KERNEL_TRAITS>
void run_qsa_fp8_sparse_prefill(const QsaFp8Params &p) {
  if constexpr (!qsa_fp8::supported(KERNEL_TRAITS::HEAD_GROUP_NUM) ||
                !qsa_fp8::supported_head_dim(KERNEL_TRAITS::HEAD_DIM)) {
    TORCH_CHECK(false, "FP8 QSA prefill does not support head group ",
                KERNEL_TRAITS::HEAD_GROUP_NUM, " with head_dim ",
                KERNEL_TRAITS::HEAD_DIM);
  } else {
    using Kernel =
        qsa_fp8_sparse_prefill_kernel_t<KERNEL_TRAITS::HEAD_DIM,
                                        KERNEL_TRAITS::HEAD_GROUP_NUM>;
    const int blocks = (p.rows + Kernel::ROWS - 1) / Kernel::ROWS;
    const auto grid = compat::dim3(blocks, p.num_kv_heads, 1);
    const auto block = compat::dim3(Kernel::threads_per_wg, 1, 1);
    auto queue = c10::xpu::getCurrentXPUStream().queue();
    using namespace compat::experimental;
    launch_policy policy{
        grid, block,
        launch_properties{
            sycl::ext::oneapi::experimental::work_group_scratch_size(
                Kernel::SharedStorageSize)},
        kernel_properties{sycl::ext::oneapi::experimental::sub_group_size<16>,
                          DEEPKLOX_GRF_PROP(512)}};
    launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, p);
  }
}

} // namespace FLASH_NAMESPACE
