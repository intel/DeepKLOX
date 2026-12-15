/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- indexer scoring ("MQA paged logits"), Xe3P.
//
// Contract:
//
//     logits[row, col] = (sum_h relu(dot(K[col], Q[row, h]))) / score_divisor
//
// masked to -inf beyond the row's visible compressed length, which the caller
// supplies as a per-row int32 input.
//
// Why this mapping
// ----------------
// The op streams the compressed K cache once (256 B per column for 512 MACs),
// so it is purely bandwidth bound and the only things that matter are the
// memory access pattern and instructions per byte.  A lane-per-dim kernel splits
// head_dim across the 16 lanes and reduces every column with a 4-stage
// butterfly per head, ~90 instructions and 16 shuffles per 256 B -- enough to
// cap it well below the memory bandwidth on Xe3P (40 rows x 8320 columns,
// 85 MB of K).
//
// This kernel borrows the Q K^T mapping of the Xe3P attention kernels
// (xe_3/qsa_attn_common.hpp): one lane owns one column and gathers its own K
// row with per-lane LSC loads (element e of a per-lane uint32 vector lives in
// GRF e, so a 16-dim slice of the row *is* the VNNI B operand), and the four
// heads are the DPAS repeat count.  After HeadDim/16 DPAS the lane holds its
// column's four head scores; relu + sum are four scalar ops and the 16 lane
// scores store as one 64 B line.  No shuffles, no conversions.
//
// Tuning notes (Xe3P, 85 MB stream; see the measurements in the commit)
// ---------------------------------------------------------------------
//   * One 16-column group (4 KB of K) per sub-group, 16 sub-groups per
//     work-group over consecutive columns, column tile on the fast grid axis:
//     consecutive work-groups stream consecutive addresses, which the DRAM
//     side rewards (a permuted order costs ~20%).
//   * Everything that depends only on the row (Q, the page-table entry) is
//     issued before the visibility check, so the K loads wait for one
//     dependent round trip (token_to_req -> page_table) instead of two.
//   * K is loaded L1-cached / L2-uncached when the K footprint exceeds the L2:
//     with L2-cached K the 1.3 MB of logits stores cost ~4 us against the
//     85 MB read stream (~8% of the stream bandwidth); with L2 bypassed
//     they cost nothing.  When K fits in the L2 (shared-prefix batches,
//     small batches) the cached policy keeps L2 reuse and is ~2x faster, so
//     the host picks the policy from the footprint (QsaMqaPagedParams::k_stream).
//   * 256-GRF mode is slightly faster than 128 in the streaming regime (fewer,
//     longer-lived threads), 128 in the cached regime.

#pragma once

#include "../../register_policy.h"

#include <cstdint>
#include <limits>

#include "qsa_attn_common.hpp"

#include "../qsa_mqa_paged_params.h"

namespace FLASH_NAMESPACE {

namespace qsa_mqa_xe3 {

using namespace cute;

// Per-lane gather of VEC32 dwords as one SIMD16 LSC message (UGM gathers allow
// at most 8).  Xe3P's vISA wants all three cache levels spelled out.
// STREAM: L1 cached, L2/L3 uncached (K read once, keep it out of the L2);
// otherwise L1/L2 cached, L3 uncached.
template <int VEC32, bool STREAM>
CUTLASS_DEVICE intel::vector_t<uint32_t, VEC32> lane_load(uintptr_t addr) {
  intel::vector_t<uint32_t, VEC32> dv{};
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  if constexpr (STREAM) {
    asm volatile("{\n"
                 "lsc_load.ugm.ca.uc.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n"
                 "}\n"
                 : "=rw"(dv)
                 : "rw"(addr), "P"(VEC32));
  } else {
    asm volatile("{\n"
                 "lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n"
                 "}\n"
                 : "=rw"(dv)
                 : "rw"(addr), "P"(VEC32));
  }
#endif
  return dv;
}

// NSG: sub-groups (16-column groups) per work-group; STREAM: K load cache
// policy (see lane_load); GrfSizeV: GRF mode.
template <int HeadDim, int NumHeads, int NSG, bool STREAM, int GrfSizeV>
class qsa_mqa_paged_xe3_kernel_t {
public:
  using Params = QsaMqaPagedParams;

  static constexpr int SG = qsa_attn::kSubgroupSize; // 16
  static constexpr int threads_per_wg = NSG * SG;
  static constexpr int COLS_PER_WG = NSG * SG;

  static constexpr int KSTEPS = HeadDim / 16; // DPAS K steps per row
  static constexpr int ROW_BYTES = HeadDim * 2;
  static constexpr int VEC32 = 8; // dwords per lane per message = one K step
  static constexpr int MSG_BYTES = VEC32 * 4;
  static constexpr int MSGS = ROW_BYTES / MSG_BYTES;
  static_assert(HeadDim % 16 == 0, "head_dim must be a multiple of the DPAS K");
  static_assert(ROW_BYTES % MSG_BYTES == 0, "whole K steps per message");
  static_assert(KSTEPS == 8, "Q is block-loaded as 8 ushorts per lane");
  static_assert(NumHeads <= 8, "DPAS repeat count is at most 8");

  using DPAS = XE_DPAS_TT<NumHeads, float, bfloat16_t>;
  using FragA = typename DPAS::AVector; // NumHeads bf16 per lane
  using FragC = typename DPAS::DVector; // NumHeads floats per lane
  using FragK = intel::vector_t<uint32_t, VEC32>;

  static constexpr int GrfSize = GrfSizeV;
  static constexpr int SharedStorageSize = qsa_attn::kScratchBytes;

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
    // Column tile on the fast grid axis: consecutive work-groups stream
    // consecutive columns of one row.
    const int tile = static_cast<int>(BlockIdxX());
    const int row = static_cast<int>(BlockIdxY());
    const int thread = static_cast<int>(ThreadIdxX());
    const int sg_id = thread / SG;
    const int lane = thread % SG;

    // ---- row metadata (uniform across the work-group) ----------------------
    const int request = p.token_to_req_ptr[row];
    const bool request_valid = request >= 0 && request < p.num_requests;
    const int visible_in = request_valid ? p.visible_ptr[row] : 0;

    const int visible =
        visible_in <= 0 ? 0
                        : (visible_in >= p.num_columns ? p.num_columns
                                                       : visible_in);

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    const int col0_g = tile * COLS_PER_WG + sg_id * SG;
    const int col = col0_g + lane;

    // ---- Q as DPAS A operands: lane l holds dims 16k + l of every head ------
    // Depends on the row only, so it is issued before the metadata chain
    // resolves (L1 hits after the first sub-group of the row).
    FragA qa[KSTEPS];
    {
      const auto *q_base = reinterpret_cast<const uint16_t *>(p.q_ptr) +
                           static_cast<int64_t>(row) * p.q_row_stride;
      CUTE_UNROLL
      for (int h = 0; h < NumHeads; ++h) {
        const auto qrow = qsa_attn::block_load<KSTEPS>(
            q_base + static_cast<int64_t>(h) * p.q_head_stride);
        // Raw bf16 bits; FragA's element type differs between the device
        // (uint16_t storage) and host (bfloat16_t) views.
        CUTE_UNROLL
        for (int k = 0; k < KSTEPS; ++k)
          reinterpret_cast<uint16_t *>(&qa[k])[h] = qrow[k];
      }
    }

    // ---- per-lane column -> K row ------------------------------------------
    // The page-table row of a clamped request is read in parallel with
    // seq_len (both depend only on token_to_req), so the K loads wait for one
    // dependent round trip, not two.
    const int32_t *table =
        p.page_table_ptr +
        static_cast<int64_t>(request_valid ? request : 0) * p.page_table_stride;
    int logical_page = 0, page_offset = 0;
    if (p.page_shift >= 0) {
      logical_page = col >> p.page_shift;
      page_offset = col & (p.page_size - 1);
    } else {
      logical_page = col / p.page_size;
      page_offset = col - logical_page * p.page_size;
    }
    const int physical_page =
        logical_page < p.page_table_width ? table[logical_page] : -1;

    // Sub-group uniform: nothing populated in this group, skip the K traffic
    // and just write -inf.
    const bool live = request_valid && col0_g < visible;
    // This lane's column is populated and addressable.
    const bool ok = live && col < visible && physical_page >= 0 &&
                    physical_page < p.num_pages;

    float score = kNegInf;
    if (live) {
      // Invalid lanes read row 0 of page 0 (always allocated) and are masked
      // below; keeps the loads unpredicated.
      const auto k_base = reinterpret_cast<uintptr_t>(p.k_cache_ptr);
      const uintptr_t addr =
          ok ? k_base + (static_cast<int64_t>(physical_page) * p.k_page_stride +
                         static_cast<int64_t>(page_offset) * p.k_pos_stride) *
                            int64_t{2}
             : k_base;
      FragK kb[MSGS];
      CUTE_UNROLL
      for (int m = 0; m < MSGS; ++m)
        kb[m] = lane_load<VEC32, STREAM>(addr + static_cast<uintptr_t>(m * MSG_BYTES));

      // ---- S = Q K^T: lane l ends with its column's NumHeads scores --------
      FragC s;
      CUTE_UNROLL
      for (int k = 0; k < KSTEPS; ++k) {
        if (k == 0)
          DPAS::fma(s, qa[k], kb[k]);
        else
          DPAS::fma(s, qa[k], kb[k], s);
      }

      // relu per head, then sum (matches torch.relu(scores).sum(-1)).
      if (ok) {
        float total = 0.f;
        CUTE_UNROLL
        for (int h = 0; h < NumHeads; ++h)
          total += sycl::max(s[h], 0.f);
        score = total * p.inv_score_divisor;
      }
    }

    // ---- store: lane = column, 16 consecutive fp32 per group ---------------
    if (col < p.num_columns)
      p.logits_ptr[static_cast<int64_t>(row) * p.logits_row_stride + col] =
          score;
  }
};

template <int HeadDim, int NumHeads, int NSG, bool STREAM, int GrfSizeV>
void launch_config(const QsaMqaPagedParams &params) {
  using Kernel =
      qsa_mqa_paged_xe3_kernel_t<HeadDim, NumHeads, NSG, STREAM, GrfSizeV>;
  const int column_tiles =
      (params.num_columns + Kernel::COLS_PER_WG - 1) / Kernel::COLS_PER_WG;
  const auto grid = compat::dim3(column_tiles, params.rows, 1);
  const auto block = compat::dim3(Kernel::threads_per_wg, 1, 1);
  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using namespace compat::experimental;
  launch_policy policy{
      grid, block,
      launch_properties{
          sycl::ext::oneapi::experimental::work_group_scratch_size(
              Kernel::SharedStorageSize)},
      kernel_properties{
          sycl::ext::oneapi::experimental::sub_group_size<Kernel::SG>,
          DEEPKLOX_GRF_PROP(Kernel::GrfSize)}};
  launch<cutlass::device_kernel<Kernel>, Kernel>(policy, queue, params);
}

} // namespace qsa_mqa_xe3

// Entry point used by the host interface on Xe3P builds.  Requires bf16 Q
// whose head rows are 16 B aligned (block loads) and a bf16 K cache with 4 B
// aligned rows (d32 gathers); the host checks both and sets k_stream.
template <int HeadDim, int NumHeads>
void launch_qsa_mqa_paged_xe3(const QsaMqaPagedParams &params) {
  if (params.k_stream)
    qsa_mqa_xe3::launch_config<HeadDim, NumHeads, 16, true, 256>(params);
  else
    qsa_mqa_xe3::launch_config<HeadDim, NumHeads, 16, false, 128>(params);
}

} // namespace FLASH_NAMESPACE
