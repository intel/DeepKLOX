/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Qwen sparse attention (QSA) -- indexer scoring ("MQA paged logits"), Xe3P.
//
// Same contract as qsa_mqa_paged_kernel.hpp:
//
//     logits[row, col] = (sum_h relu(dot(K[col], Q[row, h]))) / score_divisor
//
// masked to -inf beyond the row's visible compressed length, which the caller
// supplies as a per-row int32 input.
//
// Prefill reuses compressed K across rows and writes a large fp32 score
// matrix. Each sub-group scores several rows against consecutive 16-column
// K tiles. It reuses Q across the tiles and K across the rows, skips Q/K loads
// for fully masked tiles, and writes scores in contiguous sub-group blocks.
// Decode and prefill choose K cache policy and tile sizes at launch.

#pragma once

#include "../../register_policy.h"

#include <cstdint>
#include <limits>

#include "qsa_attn_common.hpp"

#include "../qsa_mqa_paged_params.h"

namespace FLASH_NAMESPACE {

namespace qsa_mqa_xe3_progressive {

using namespace cute;

// Per-lane gather of VEC32 dwords as one SIMD16 LSC message (UGM gathers allow
// at most 8).  Xe3P's vISA wants all three cache levels spelled out.
// STREAM: L1 cached, L2/L3 uncached (K read once, keep it out of the L2);
// otherwise L1/L2 cached, L3 uncached.
template <int VEC32, bool STREAM>
CUTLASS_DEVICE intel::vector_t<uint32_t, VEC32> lane_load(uintptr_t addr) {
  intel::vector_t<uint32_t, VEC32> dv{};
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  // Not `volatile` and with no memory clobber: the gathers are pure reads of a
  // buffer this kernel never writes, so IGC is free to hoist them across the
  // score stores of the previous column tile.  Making them ordered against the
  // stores (as volatile asm is) serialises the two streams.
  if constexpr (STREAM) {
    asm("lsc_load.ugm.ca.uc.uc (M1, 16) %0:d32x%2 flat[%1]:a64"
        : "=rw"(dv)
        : "rw"(addr), "P"(VEC32));
  } else {
    asm("lsc_load.ugm.ca.ca.uc (M1, 16) %0:d32x%2 flat[%1]:a64"
        : "=rw"(dv)
        : "rw"(addr), "P"(VEC32));
  }
#endif
  return dv;
}

#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
template <class E, int N> using dev_vec = E __attribute__((ext_vector_type(N)));
#else
template <class E, int N> struct dev_vec {
  E data[N];
  E &operator[](int i) { return data[i]; }
};
#endif

// Lane l writes score l of each 16-column tile. A block store combines those
// lanes into a contiguous run. STREAM_ST bypasses L2 for large logits outputs.
template <int N, int STREAM_ST>
CUTLASS_DEVICE void block_store_scores(float *ptr, const float (&v)[N]) {
#if defined(__SYCL_DEVICE_ONLY__) && defined(SYCL_INTEL_TARGET)
  // One float per lane is one GRF, i.e. the 64 B run lane l -> dword l; N of
  // them are N GRFs, which the transposed store writes as 8 N qwords.
  dev_vec<uint32_t, N> packed;
  CUTE_UNROLL
  for (int k = 0; k < N; ++k)
    packed[k] = sycl::bit_cast<uint32_t>(v[k]);
  if constexpr (STREAM_ST == 1) {
    // No memory clobber: this kernel never reads its logits output.
    asm volatile("lsc_store.ugm.wt.uc (M1_NM, 1) flat[%0]:a64 %1:d64x%2t"
                 :
                 : "rw"(reinterpret_cast<uint64_t>(ptr)), "rw"(packed),
                   "P"(N * 8));
  } else {
    auto gptr = sycl::ext::oneapi::experimental::static_address_cast<
                    sycl::access::address_space::global_space>(
                    reinterpret_cast<uint32_t *>(ptr))
                    .get_decorated();
    if constexpr (N == 1)
      __spirv_SubgroupBlockWriteINTEL(gptr, packed[0]);
    else
      __spirv_SubgroupBlockWriteINTEL(gptr, packed);
  }
#else
  (void)ptr, (void)v;
#endif
}

// NSG: sub-groups (16-column groups) per work-group; ROWS: query rows scored
// together (the DPAS repeat count); NC: 16-column groups one sub-group walks,
// which is how often Q and the row metadata are re-read; STREAM: K load cache
// policy (see lane_load); GrfSizeV: GRF mode.
template <int HeadDim, int NumHeads, int NSG, int ROWS, int NC, bool STREAM,
          int GrfSizeV>
class qsa_mqa_paged_xe3_kernel_t {
public:
  using Params = QsaMqaPagedParams;

  static constexpr int SG = qsa_attn::kSubgroupSize; // 16
  static constexpr int threads_per_wg = NSG * SG;
  // Each sub-group scores one row block across NC consecutive column tiles.
  static constexpr int COLS_PER_SG = SG * NC;
  static constexpr int COLS_PER_WG = COLS_PER_SG;
  static constexpr int ROWS_PER_WG = NSG * ROWS;

  // Combine STG tiles into one block store. STG divides NC for masked tails.
  static constexpr int STG = (NC % 8 == 0) ? 8 : (NC % 4 == 0) ? 4 : 1;

  static constexpr int KSTEPS = HeadDim / 16; // DPAS K steps per row
  static constexpr int ROW_BYTES = HeadDim * 2;
  static constexpr int VEC32 = 8; // dwords per lane per message = one K step
  static constexpr int MSG_BYTES = VEC32 * 4;
  static constexpr int MSGS = ROW_BYTES / MSG_BYTES;
  static_assert(HeadDim % 16 == 0, "head_dim must be a multiple of the DPAS K");
  static_assert(ROW_BYTES % MSG_BYTES == 0, "whole K steps per message");
  static_assert(KSTEPS == 8, "Q is block-loaded as 8 ushorts per lane");
  static_assert(MSGS == KSTEPS, "one K gather message per DPAS K step");
  static_assert(ROWS >= 1 && ROWS <= 4, "supported row block size is 1..4");

  using DPAS = XE_DPAS_TT<ROWS, float, bfloat16_t>;
  using FragA = typename DPAS::AVector; // ROWS bf16 per lane
  using FragC = typename DPAS::DVector; // ROWS floats per lane
  using FragK = intel::vector_t<uint32_t, VEC32>;

  static constexpr int GrfSize = GrfSizeV;
  static constexpr int SharedStorageSize = qsa_attn::kScratchBytes;

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
    // Column window on the fast grid axis; sub-groups share its K columns
    // across distinct row blocks.
    const int tile = static_cast<int>(BlockIdxX());
    const int thread = static_cast<int>(ThreadIdxX());
    const int sg_id = thread / SG;
    const int lane = thread % SG;
    const int row0 =
        static_cast<int>(BlockIdxY()) * ROWS_PER_WG + sg_id * ROWS;
    const int col0_sg = tile * COLS_PER_WG;

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();

    // ---- row metadata for this sub-group -----------------------------------
    // request[r] < 0 means "score nothing": out of the row range, or an
    // out-of-bounds request id.
    if (row0 >= p.rows) // tail sub-group of the last row block
      return;
    const int live_rows = p.rows - row0 < ROWS ? p.rows - row0 : ROWS;
    int request[ROWS], visible[ROWS];
    int max_visible = 0;
    CUTE_UNROLL
    for (int r = 0; r < ROWS; ++r) {
      const int req =
          r < live_rows ? p.token_to_req_ptr[row0 + r] : -1;
      const bool req_ok = req >= 0 && req < p.num_requests;
      request[r] = req_ok ? req : -1;
      const int vis_in = req_ok ? p.visible_ptr[row0 + r] : 0;
      const int vis = vis_in <= 0 ? 0
                                  : (vis_in >= p.num_columns ? p.num_columns
                                                             : vis_in);
      visible[r] = vis;
      max_visible = vis > max_visible ? vis : max_visible;
    }

    // ---- NC column groups, one 16-column DPAS N tile at a time -------------
    // Tile j lane l of this sub-group's window is column col0_sg + 16j + l of
    // one contiguous 64 NC byte run, so the scores can go out as one striped
    // block store per row (see block_store_scores).

    // ---- Q as DPAS A operands: lane l holds dims 16k + l of every row ------
    // Load Q once per row block and column window. Fully masked windows skip Q.
    const bool need_q = col0_sg < max_visible;
    const auto *q_base = reinterpret_cast<const uint16_t *>(p.q_ptr) +
                         static_cast<int64_t>(row0) * p.q_row_stride;
    FragA qa[NumHeads][KSTEPS];
    if (need_q) {
      CUTE_UNROLL
      for (int h = 0; h < NumHeads; ++h)
        CUTE_UNROLL
        for (int r = 0; r < ROWS; ++r) {
          const int rr = r < live_rows ? r : 0; // in range; masked below
          const auto qrow = qsa_attn::block_load<KSTEPS>(
              q_base + static_cast<int64_t>(rr) * p.q_row_stride +
              static_cast<int64_t>(h) * p.q_head_stride);
          // Raw bf16 bits; FragA's element type differs between the device
          // (uint16_t storage) and host (bfloat16_t) views.
          CUTE_UNROLL
          for (int k = 0; k < KSTEPS; ++k)
            reinterpret_cast<uint16_t *>(&qa[h][k])[r] = qrow[k];
        }
    }

    // ---- one pass per request group ----------------------------------------
    // Rows sharing a request reuse each K gather. A block crossing a request
    // boundary scans the columns once per request group.
    const auto k_base = reinterpret_cast<uintptr_t>(p.k_cache_ptr);
    const int64_t col_bytes = p.k_pos_stride * 2; // one K column
    // The incremental addressing below needs the sub-group's column range to
    // span at most two pages, which the host arranges by keeping
    // 16 * col_groups <= page_size (see QsaMqaPagedParams::col_groups).  A
    // cache with pages smaller than that falls back to the per-tile split.
    const bool fast_addr = p.page_size >= COLS_PER_SG;
    // Block stores require whole 16-column tiles and aligned row strides.
    const bool wide1 =
        p.num_columns % SG == 0 && p.logits_row_stride % SG == 0;
    const bool wide = p.num_columns % (SG * STG) == 0 &&
                      p.logits_row_stride % static_cast<int64_t>(SG * STG) == 0;
    const int tmaxvis = max_visible - col0_sg;
    const uintptr_t tile_bytes = static_cast<uintptr_t>(SG) * col_bytes;

    // Tiles of this sub-group's window that are inside the row.  The grid is
    // sized in whole windows, so the last one is partial whenever
    // `num_columns` is not a multiple of COLS_PER_SG; every store past
    // `ntiles` would land in the *next* row -- and past the tensor on the last
    // row.  The masked and inf-only paths below write a tile whether or not it
    // scores anything, so they need this bound even though they touch no K.
    //
    // When `wide` holds, `num_columns` is a multiple of SG * STG and `col0_sg`
    // is a multiple of SG * NC (and STG divides NC), so `ntiles` is a whole
    // number of store groups and every group the loops below emit is full.
    // That is what lets the wide path keep its unconditional W-tile message.
    const int ncols_sg = p.num_columns - col0_sg;
    const int ntiles =
        ncols_sg >= COLS_PER_SG ? NC : (ncols_sg + SG - 1) / SG;
    const int ngroups = (ntiles + STG - 1) / STG;

    // Row base pointers, hoisted out of the store groups.  This is a wash on
    // the benchmark -- IGC already sank the row multiply out of the loop -- and
    // is kept only because the store helper's column bound reads better
    // against a row base than against a row index.
    float *row_out[ROWS];
    CUTE_UNROLL
    for (int r = 0; r < ROWS; ++r)
      row_out[r] = p.logits_ptr +
                   static_cast<int64_t>(row0 + r) * p.logits_row_stride;

    int pending = 0;  // live rows with a usable request, still unscored
    int inf_only = 0; // live rows with no usable request: all -inf
    CUTE_UNROLL
    for (int r = 0; r < ROWS; ++r) {
      const int bit = r < live_rows ? 1 << r : 0;
      if (request[r] >= 0)
        pending |= bit;
      else
        inf_only |= bit;
    }

    while (pending) {
      // The lowest pending row picks the request; scanning down leaves it in
      // `req` without indexing the array by a runtime value.
      int req = 0;
      CUTE_UNROLL
      for (int r = ROWS - 1; r >= 0; --r)
        if ((pending >> r) & 1)
          req = request[r];
      // Rows of this block that share req, and the widest column range any of
      // them needs.
      int group = 0, group_visible = 0;
      CUTE_UNROLL
      for (int r = 0; r < ROWS; ++r)
        if (((pending >> r) & 1) && request[r] == req) {
          group |= 1 << r;
          group_visible =
              visible[r] > group_visible ? visible[r] : group_visible;
        }
      pending &= ~group;

      const int tvis = group_visible - col0_sg;
      int tlim[ROWS]; // per-row column limit; rows outside the group: none
      CUTE_UNROLL
      for (int r = 0; r < ROWS; ++r)
        tlim[r] = (((group >> r) & 1) ? visible[r] : 0) - col0_sg;

      // One page split and up to two page-table reads for this column window.
      const int32_t *table =
          p.page_table_ptr + static_cast<int64_t>(req) * p.page_table_stride;
      int page0 = 0, off0 = 0;
      if (p.page_shift >= 0) {
        page0 = col0_sg >> p.page_shift;
        off0 = col0_sg & (p.page_size - 1);
      } else {
        page0 = col0_sg / p.page_size;
        off0 = col0_sg - page0 * p.page_size;
      }
      const int cross = p.page_size - off0; // column at which the page changes
      uintptr_t base[2];
      bool page_ok[2];
      CUTE_UNROLL
      for (int s = 0; s < 2; ++s) {
        const int lpage = page0 + s;
        const int phys = lpage < p.page_table_width ? table[lpage] : -1;
        page_ok[s] = phys >= 0 && phys < p.num_pages;
        // Column col0_sg + t of this page sits at base[s] + t * col_bytes:
        // the offset is relative to the start of the range, so a lane only
        // ever adds its own column offset.
        base[s] = page_ok[s]
                      ? k_base + static_cast<uintptr_t>(
                                     (static_cast<int64_t>(phys) *
                                          p.k_page_stride +
                                      static_cast<int64_t>(off0 -
                                                           s * p.page_size) *
                                          p.k_pos_stride) *
                                     int64_t{2})
                      : k_base;
      }

      // ---- NC column tiles -------------------------------------------------
      // Score STG tiles into registers, then store them in one block message.
      // t and tbytes advance with the tile loop.
      int t = lane;
      uintptr_t tbytes = static_cast<uintptr_t>(lane) * col_bytes;
      // Round the potentially scored tiles up to a whole store group. Write
      // later tiles as -inf without loading K.
      const int nscored =
          tvis <= 0 ? 0 : (tvis >= COLS_PER_SG ? NC : (tvis + SG - 1) / SG);
      const int scored_groups_vis = (nscored + STG - 1) / STG;
      const int scored_groups =
          scored_groups_vis < ngroups ? scored_groups_vis : ngroups;

      for (int jg = 0; jg < scored_groups * STG; jg += STG) {
        float sbuf[ROWS][STG]; // the STG tiles of one store message
        CUTE_UNROLL
        for (int i = 0; i < STG; ++i, t += SG, tbytes += tile_bytes) {
          const int tile0 = (jg + i) * SG; // sub-group uniform
          float score[ROWS];
          CUTE_UNROLL
          for (int r = 0; r < ROWS; ++r)
            score[r] = kNegInf;

        // Sub-group uniform: no row of the group has a populated column here,
        // so skip the K traffic and just write -inf.
        if (tile0 < tvis) {
          // ---- per-lane column -> K row ------------------------------------
          // This lane's column is populated and addressable.  Invalid lanes
          // read row 0 of page 0 (always allocated) and are masked below,
          // which keeps the loads unpredicated.
          bool ok = false;
          uintptr_t addr = 0;
          if (fast_addr) {
            const bool crossed = t >= cross;
            ok = t < tvis && (crossed ? page_ok[1] : page_ok[0]);
            addr = ok ? (crossed ? base[1] : base[0]) + tbytes : k_base;
          } else {
            // A 16-column tile still spans at most two pages: split the
            // uniform first column and fix up the lanes that crossed, so the
            // page split and the page table read stay scalar instead of
            // becoming a per-lane divide and a 16-address gather.
            const int col = col0_sg + t;
            int lpage = 0, pos = 0;
            if (p.page_shift >= 0) {
              lpage = col >> p.page_shift;
              pos = col & (p.page_size - 1);
            } else {
              const int pg = (col0_sg + tile0) / p.page_size;
              const int o0 = col0_sg + tile0 - pg * p.page_size + lane;
              const bool crossed = o0 >= p.page_size;
              lpage = pg + (crossed ? 1 : 0);
              pos = crossed ? o0 - p.page_size : o0;
            }
            const int phys = lpage < p.page_table_width ? table[lpage] : -1;
            ok = t < tvis && phys >= 0 && phys < p.num_pages;
            addr = ok ? k_base + static_cast<uintptr_t>(
                                     (static_cast<int64_t>(phys) *
                                          p.k_page_stride +
                                      static_cast<int64_t>(pos) *
                                          p.k_pos_stride) *
                                     int64_t{2})
                      : k_base;
          }

          // ---- S = Q K^T: K step by K step ---------------------------------
          // Keep one K slice live at a time to limit register use.
          FragC s[NumHeads];
          CUTE_UNROLL
          for (int k = 0; k < KSTEPS; ++k) {
            const FragK kb = lane_load<VEC32, STREAM>(addr + static_cast<uintptr_t>(k * MSG_BYTES));
            CUTE_UNROLL
            for (int h = 0; h < NumHeads; ++h) {
              if (k == 0)
                DPAS::fma(s[h], qa[h][k], kb);
              else
                DPAS::fma(s[h], qa[h][k], kb, s[h]);
            }
          }

          // relu per head, then sum (matches torch.relu(scores).sum(-1)).
          float total[ROWS];
          CUTE_UNROLL
          for (int r = 0; r < ROWS; ++r)
            total[r] = 0.f;
          CUTE_UNROLL
          for (int h = 0; h < NumHeads; ++h)
            CUTE_UNROLL
            for (int r = 0; r < ROWS; ++r)
              total[r] += sycl::max(s[h][r], 0.f);

          // An unusable column fails the visible limit for every row.
          const int teff = ok ? t : std::numeric_limits<int>::max();
          CUTE_UNROLL
          for (int r = 0; r < ROWS; ++r)
            if (teff < tlim[r])
              score[r] = total[r] * p.inv_score_divisor;
        }

        // ---- store: one block message per row and STG tiles ----------------
        // Only this group's rows: a row belongs to exactly one group, and the
        // rows that belong to none are filled in below.
        CUTE_UNROLL
        for (int r = 0; r < ROWS; ++r)
          sbuf[r][i] = score[r];
        }
        store_tiles(p, group, row_out, col0_sg + jg * SG, lane, sbuf, wide,
                    wide1, ntiles - jg);
      }

      // ---- fully masked tail ------------------------------------------------
      if (scored_groups < ngroups) {
        float nbuf[ROWS][STG];
        CUTE_UNROLL
        for (int r = 0; r < ROWS; ++r)
          CUTE_UNROLL
          for (int i = 0; i < STG; ++i)
            nbuf[r][i] = kNegInf;
        // Use the same STG-wide store as the scored loop. The runtime trip
        // count avoids predicating copies that would increase register use.
        for (int jg = scored_groups * STG; jg < ngroups * STG; jg += STG)
          store_tiles(p, group, row_out, col0_sg + jg * SG, lane, nbuf, wide,
                      wide1, ntiles - jg);
      }
    }

    // Live rows whose request is unusable score nothing at all.
    if (inf_only) {
      float sbuf[ROWS][1];
      CUTE_UNROLL
      for (int r = 0; r < ROWS; ++r)
        sbuf[r][0] = kNegInf;
      for (int jb = 0; jb < ntiles; ++jb)
        store_tiles(p, inf_only, row_out, col0_sg + jb * SG, lane, sbuf,
                    /*wide=*/false, wide1, /*nvalid=*/1);
    }
  }

  // Stores the W column tiles that start at `col0` for every row of
  // `rows_mask`: tile i lane l is column col0 + 16i + l, which is dword
  // l + 16i of one contiguous run -- exactly the block store's layout.  With
  // `wide` that run is one 64 W byte message per row; otherwise it is W 64 B
  // messages, and failing `wide1` too, per-lane stores.
  //
  // `nvalid` is how many of the W tiles are inside the row; the narrow paths
  // stop there.  The wide path ignores it because `wide` already implies the
  // caller only ever hands it full groups (see `ntiles` above) -- a runtime
  // compare on that path would sit on the only hot store in the kernel.
  template <int W>
  CUTLASS_DEVICE void store_tiles(const Params &p, int rows_mask,
                                  float *const (&row_out)[ROWS], int col0,
                                  int lane, const float (&score)[ROWS][W],
                                  bool wide, bool wide1, int nvalid) const {
    CUTE_UNROLL
    for (int r = 0; r < ROWS; ++r) {
      if (!((rows_mask >> r) & 1))
        continue;
      float *out = row_out[r];
      if (W > 1 && wide) {
        float v[W];
        CUTE_UNROLL
        for (int i = 0; i < W; ++i)
          v[i] = score[r][i];
        if (p.logits_stream)
          block_store_scores<W, 1>(out + col0, v);
        else
          block_store_scores<W, 0>(out + col0, v);
      } else if (wide1) {
        CUTE_UNROLL
        for (int i = 0; i < W; ++i) {
          if (i >= nvalid)
            break;
          const float v[1] = {score[r][i]};
          if (p.logits_stream)
            block_store_scores<1, 1>(out + col0 + static_cast<ptrdiff_t>(i * SG), v);
          else
            block_store_scores<1, 0>(out + col0 + static_cast<ptrdiff_t>(i * SG), v);
        }
      } else {
        CUTE_UNROLL
        for (int i = 0; i < W; ++i) {
          const int col = col0 + i * SG + lane;
          if (col < p.num_columns)
            out[col] = score[r][i];
        }
      }
    }
  }
};

template <int HeadDim, int NumHeads, int NSG, int ROWS, int NC, bool STREAM,
          int GrfSizeV>
void launch_config(const QsaMqaPagedParams &params) {
  using Kernel = qsa_mqa_paged_xe3_kernel_t<HeadDim, NumHeads, NSG, ROWS, NC,
                                            STREAM, GrfSizeV>;
  const int column_tiles =
      (params.num_columns + Kernel::COLS_PER_WG - 1) / Kernel::COLS_PER_WG;
  const int row_blocks =
      (params.rows + Kernel::ROWS_PER_WG - 1) / Kernel::ROWS_PER_WG;
  const auto grid = compat::dim3(column_tiles, row_blocks, 1);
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

// Host-selected NC amortises Q loads across neighboring column tiles.
template <int HeadDim, int NumHeads, int ROWS, bool STREAM>
void dispatch_nc(const QsaMqaPagedParams &params, int nc) {
  // The supported 1, 2, and 4-row variants fit in 128-GRF mode.
  constexpr int GRF = 128;
  if (nc >= 32)
    launch_config<HeadDim, NumHeads, 16, ROWS, 32, STREAM, GRF>(params);
  else if (nc >= 16)
    launch_config<HeadDim, NumHeads, 16, ROWS, 16, STREAM, GRF>(params);
  else if (nc >= 4)
    launch_config<HeadDim, NumHeads, 16, ROWS, 4, STREAM, GRF>(params);
  else
    launch_config<HeadDim, NumHeads, 16, ROWS, 1, STREAM, GRF>(params);
}

template <int HeadDim, int NumHeads, bool STREAM>
void dispatch_rows(const QsaMqaPagedParams &params) {
  const int nc = params.col_groups;
  switch (params.rows_per_block) {
  case 4:
    dispatch_nc<HeadDim, NumHeads, 4, STREAM>(params, nc);
    return;
  case 2:
    dispatch_nc<HeadDim, NumHeads, 2, STREAM>(params, nc);
    return;
  default:
    dispatch_nc<HeadDim, NumHeads, 1, STREAM>(params, nc);
    return;
  }
}

} // namespace qsa_mqa_xe3_progressive

// Entry point used by the host interface on Xe3P builds.  Requires bf16 Q
// whose head rows are 16 B aligned (block loads) and a bf16 K cache with 4 B
// aligned rows (d32 gathers); the host checks both and sets k_stream.
template <int HeadDim, int NumHeads>
void launch_qsa_mqa_paged_xe3_progressive(const QsaMqaPagedParams &params) {
  // The two K cache policies differ only in the gather's cache controls, but
  // they are a template parameter so that the policy is baked into the
  // message rather than branched on per gather.
  if (params.k_stream)
    qsa_mqa_xe3_progressive::dispatch_rows<HeadDim, NumHeads, true>(params);
  else
    qsa_mqa_xe3_progressive::dispatch_rows<HeadDim, NumHeads, false>(params);
}

} // namespace FLASH_NAMESPACE
