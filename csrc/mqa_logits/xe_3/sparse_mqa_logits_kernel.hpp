/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
// Sparse MQA logits for Xe3p (CRI), MXFP4 / MXFP8 with hardware BDPAS.
//
// logits[row, j*SBK + o] = sum_h w[row,h] * relu(q[row,h] . kv[t])   (UE8M0 scales, gran 32)
//   t = indices[row, j] * SBK + token_offset[row] + o
//
// One DPAS covers a 16-token "unit" (N = 16 lanes = 16 output columns): one block
// for SBK = 16, two consecutive blocks for SBK = 8 (lanes 0-7 / 8-15), so the
// epilogue and the output stores are the same for both.
//
// Work decomposition: one subgroup owns all 32 heads of one query row and a
// contiguous range of that row's sparse blocks; the head reduction is in-lane
// (the DPAS C layout puts one KV token per lane), so the main loop needs no SLM
// and no barriers. Columns j >= n_valid(row) are not written (DeepGEMM rule).
//
// Bad metadata is reported as NaN instead of reading out of bounds: the whole row when
// the metadata tag does not match the call (sbk / use_unaligned_ks / paged) or the row's
// base_tile lies past the KV, and single blocks whose page is outside [0, num_pages).
//
// Paged (fused vLLM cache, uint8 [pages, page_kv, 1, D + 4]): page p holds page_kv
// token rows of D bytes, then page_kv int32 scales. The KV tensor is 3-D
// (page_kv, D, pages), so each block-2D load targets a single page surface (the
// payload base moves per page). indices hold (page, row-in-page) pairs resolved
// from the block table by the metadata builder.
//
// Block-2D surfaces are at most 2^24 rows (rows past that silently read as zero), so
// the contiguous KV surface starts at the row's first block (metadata base_tile)
// instead of token 0; one row's [ks, ke) must stay below 2^24 tokens.
#pragma once

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/numeric_types.h"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"

#include <sycl/ext/oneapi/experimental/group_load_store.hpp>

namespace sparse_mqa {

using namespace cute;

struct SparseMqaLogitsParams {
  const uint8_t* q;          // [rows, 32, bytes_per_token], row stride q_row_stride bytes
  const int32_t* q_sf;       // [rows, 32] packed UE8M0, row stride q_sf_row_stride
  const uint8_t* kv;         // [num_kv, bytes_per_token]; paged: fused cache base
  const int32_t* kv_sf;      // [num_kv] packed UE8M0; unused when paged
  const cutlass::bfloat16_t* weights;  // [rows, 32], row stride w_row_stride
  const int32_t* indices;    // [rows, S] block indices; paged: [rows, S] (page, row-in-page) pairs
  const int32_t* row_meta;   // row r: {n_valid, token_offset, base_tile, tag}; paged: {n_valid, 0, 0, tag}
  cutlass::bfloat16_t* out;  // [rows, S*SBK], row stride out_row_stride
  int rows;
  int num_kv;
  int S;
  int blocks_per_sg;         // in 16-token units, even
  int64_t q_row_stride;
  int64_t q_sf_row_stride;
  int64_t w_row_stride;
  int64_t idx_row_stride;    // int32 elements, like the other strides
  int64_t out_row_stride;
  int64_t meta_row_stride;
  // Paged only.
  int page_kv;
  int num_pages;
  int64_t page_stride;       // bytes, multiple of 512
  int meta_tag;              // expected row_meta[3]
};

template <class DataT_, int kSbk_ = 16, bool kPaged_ = false, int kNB_ = 2, int kSubgroups_ = 4,
          int kNativeHeads_ = 32>
struct SparseMqaLogitsKernel {
  using DataT = DataT_;
  using Params = SparseMqaLogitsParams;
  using ElementScale = cutlass::float_ue8m0_t;
  using MMAOperation = XE_BDPAS_TT<8, float, DataT>;
  static constexpr int kSbk = kSbk_;
  static constexpr bool kPaged = kPaged_;
  static constexpr int kMaxSurfaceRows = 1 << 24;
  static constexpr int kNB = kNB_;
  static constexpr int kSubgroups = kSubgroups_;
  static constexpr int kNativeHeads = kNativeHeads_;
  static constexpr int kMmaHeads = kNativeHeads == 4 ? 8 : 32;
  static_assert(kNativeHeads == 32 ||
                (kNativeHeads == 4 && kPaged && std::is_same_v<DataT, cutlass::float_e2m1_t>));
  static constexpr int kD = 128;
  static constexpr int kScaleGroup = 32;
  static constexpr int kSgSize = 16;
  static constexpr int threads_per_wg = kSubgroups * kSgSize;
  static constexpr int kBytesPerToken = kD * sizeof_bits_v<DataT> / 8;
  static constexpr int kUnit = 16;
  static constexpr int kBlocksPerUnit = kUnit / kSbk;
  static constexpr uint16_t kNaN = 0x7FC0;  // bf16 quiet NaN
  static_assert(kSbk == 16 || kSbk == 8, "sbk must be 8 or 16");
  // Outputs of two consecutive units form one 64 B subgroup block store.
  static_assert(kNB % 2 == 0, "kNB must be even");

  using WGTile = Shape<Int<kMmaHeads>, Int<kUnit>, Int<kD>>;
  using SGLayout = Layout<Shape<_1, _1, _1>, Stride<_1, _1, _0>>;
  using MMA = typename TiledMMAHelper<MMA_Atom<MMAOperation>, Layout<WGTile>, SGLayout>::TiledMMA;
  static constexpr int mma_k = get<2>(typename MMA::Shape_MNK{});
  // BDPAS scale blob: MN-major, width 32 bytes, D128/32 = 4 K-groups; blob byte
  // (kg*32 + mn) lives in lane (mn % 16), element 2*kg + mn/16.
  using ScaleBlockShape = Shape<_4, _32>;
  static constexpr int kScaleBytesPerLane = 4 * 32 / kSgSize;

  CUTLASS_DEVICE
  void operator()(Params const& p, char* /*smem*/) const {
    const int row = int(BlockIdxY());
    // Subgroup id from the sub-group builtin: provably uniform, so per-block index
    // loads and page math stay scalar.
    auto sg_handle = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int sg = int(sg_handle.get_group_linear_id());
    const int lane = int(sg_handle.get_local_linear_id());
    // j indexes 16-token units. blocks_per_sg is even, so every subgroup range
    // starts on an even unit (64 B aligned output).
    const int j_begin = (int(BlockIdxX()) * kSubgroups + sg) * p.blocks_per_sg;
    const int32_t* meta = p.row_meta + int64_t(row) * p.meta_row_stride;
    const int n_valid = cute::min(meta[0], p.S);  // in blocks
    // Contiguous: the KV surface starts at token base_tile * SBK (the row's first block).
    const int base_tile = kPaged ? 0 : meta[2];
    const int64_t base_token = int64_t(base_tile) * kSbk;
    if (meta[3] != p.meta_tag || (!kPaged && n_valid > 0 && (base_tile < 0 || base_token >= p.num_kv))) {
      uint16_t* row_out = reinterpret_cast<uint16_t*>(p.out + int64_t(row) * p.out_row_stride);
      const int units_end = cute::min(j_begin + p.blocks_per_sg, p.S * kSbk / kUnit);
      for (int j = j_begin; j < units_end; ++j) row_out[j * kUnit + lane] = kNaN;
      return;
    }
    const int n_units = (n_valid + kBlocksPerUnit - 1) / kBlocksPerUnit;
    if (j_begin >= n_units) return;
    const int j_end = cute::min(j_begin + p.blocks_per_sg, n_units);
    const int blk_end = cute::min(j_end * kBlocksPerUnit, n_valid);
    const int y_off = kPaged ? 0 : meta[1];
    const int surface_rows = kPaged ? 0 : int(cute::min(int64_t(p.num_kv) - base_token, int64_t(kMaxSurfaceRows)));

    auto q_tensor = make_tensor(
        reinterpret_cast<const DataT*>(p.q + int64_t(row) * p.q_row_stride),
        make_layout(make_shape(Int<kNativeHeads>{}, Int<kD>{}), make_stride(Int<kD>{}, _1{})));
    auto kv_tensor = [&] {
      if constexpr (kPaged) {
        // Dynamic row stride: block 2D takes the first dynamic stride as its Y mode.
        const int64_t page_stride_elems = p.page_stride * 8 / sizeof_bits_v<DataT>;
        return make_tensor(
            reinterpret_cast<const DataT*>(p.kv),
            make_layout(make_shape(p.page_kv, Int<kD>{}, p.num_pages),
                        make_stride(int(kD), _1{}, page_stride_elems)));
      } else {
        return make_tensor(
            reinterpret_cast<const DataT*>(p.kv + base_token * kBytesPerToken),
            make_layout(make_shape(surface_rows, Int<kD>{}), make_stride(Int<kD>{}, _1{})));
      }
    }();

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(lane);

    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(0, 0));
    // (16, D, nblk) coordinate tiles; tile i starts at surface row i*SBK + y_off + shift.
    // Paged: (16, D, 1, (row, page)) tiles starting at row `row` of page `page` (the
    // unit third mode matches the rank-3 copy tiler).
    // SBK = 8: the second block of a unit is loaded from 8 tokens early (shift -8) so
    // that its tokens sit where tokens 8-15 of a tile go (rows < 0 read as zero).
    const int num_tiles = (surface_rows + kSbk - 1) / kSbk;
    auto make_kv_tiles = [&](int shift) {
      if constexpr (kPaged) {
        Tensor c = domain_offset(make_coord(shift, 0, 0), make_identity_tensor(kv_tensor.shape()));
        return make_tensor(c.data(),
                           make_layout(make_shape(Int<kUnit>{}, Int<kD>{}, _1{}, make_shape(p.page_kv, p.num_pages)),
                                       make_stride(E<0>{}, E<1>{}, E<2>{}, make_stride(E<0>{}, E<2>{}))));
      } else {
        Tensor c = domain_offset(make_coord(y_off + shift, 0), make_identity_tensor(kv_tensor.shape()));
        return make_tensor(c.data(), make_layout(make_shape(Int<kUnit>{}, Int<kD>{}, num_tiles),
                                                 make_stride(E<0>{}, E<1>{}, Int<kSbk>{} * E<0>{})));
      }
    };
    Tensor gKV = make_kv_tiles(0);

    // Kick off the first blocks' prefetch before the Q prologue.
    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_kv = copy_kv.get_slice(lane);
    Tensor tBgB = thr_copy_kv.partition_S(gKV);
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(lane);
    Tensor pBgB = thr_prefetch_kv.partition_S(gKV);
    // Separate copy object (own block-2D payload) for the second block: sharing one
    // payload between the two loads of a unit returned block 0's data on MXFP4.
    auto copy_kv_hi = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_kv_hi = copy_kv_hi.get_slice(lane);
    Tensor tBgB_hi = thr_copy_kv_hi.partition_S(make_kv_tiles(kSbk - kUnit));
    Tensor pBgB_hi = thr_prefetch_kv.partition_S(make_kv_tiles(kSbk - kUnit));

    const int32_t* row_idx = p.indices + int64_t(row) * p.idx_row_stride;
    // Block reference: contiguous = tile index in the surface; paged = (row in page, page).
    // bad: page outside [0, num_pages); loads page 0 instead and the block's output is NaN.
    struct BlockRef { int t; int pg; bool bad; };
    // Block b of this subgroup's range, clamped (past-the-end repeats the last block).
    auto load_block_idx = [&](int b) -> BlockRef {
      b = cute::min(b, blk_end - 1);
      if constexpr (kPaged) {
        // Pairs are resolved by the metadata builder; page -1 marks a block past the block table.
        const int64_t v = reinterpret_cast<const int64_t*>(row_idx)[b];
        const int t = int(uint32_t(uint64_t(v) >> 32));
        const int pg = int(uint32_t(v));
        const bool bad = pg < 0 || pg >= p.num_pages;
        return {bad ? 0 : t, bad ? 0 : pg, bad};
      } else {
        return {cute::min(cute::max(row_idx[b] - base_tile, 0), num_tiles - 1), 0, false};
      }
    };
    auto tile_of = [&](auto const& t, BlockRef r) {
      if constexpr (kPaged) return t(_, _, _, _, make_coord(r.t, r.pg));
      else return t(_, _, _, r.t);
    };
    auto prefetch_unit = [&](BlockRef const (&b)[kBlocksPerUnit]) {
      prefetch(prefetch_kv, tile_of(pBgB, b[0]));
      if constexpr (kBlocksPerUnit == 2) prefetch(prefetch_kv, tile_of(pBgB_hi, b[1]));
    };
    BlockRef blk[kNB][kBlocksPerUnit];
    CUTE_UNROLL
    for (int n = 0; n < kNB; ++n) {
      CUTE_UNROLL
      for (int h = 0; h < kBlocksPerUnit; ++h) blk[n][h] = load_block_idx((j_begin + n) * kBlocksPerUnit + h);
      prefetch_unit(blk[n]);
    }

    // ---- Q (resident for the whole block range) ----
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ);
    {
      auto copy_q = make_block_2d_copy_A(mma, q_tensor);
      auto thr_copy_q = copy_q.get_slice(lane);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ);
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      copy(copy_q, tAgA, tArA);
      reorder(tArA, tCrA);
    }
    auto sfa = make_tensor<ElementScale>(Layout<Shape<Int<kScaleBytesPerLane>, _1, _1>>{});
    {
      auto sfa_u8 = recast<uint8_t>(sfa);
      const int32_t* qsf = p.q_sf + int64_t(row) * p.q_sf_row_stride;
      const uint32_t s0 = lane < kNativeHeads ? uint32_t(qsf[lane]) : 0;
      const uint32_t s1 = lane + 16 < kNativeHeads ? uint32_t(qsf[lane + 16]) : 0;
      CUTE_UNROLL
      for (int kg = 0; kg < 4; ++kg) {
        sfa_u8(2 * kg) = uint8_t(s0 >> (8 * kg));
        sfa_u8(2 * kg + 1) = uint8_t(s1 >> (8 * kg));
      }
    }

    // Fragments are shaped from the first tile (paged copies are rank 3: (16, D, 1)).
    auto [copy_tile, mma_tile] = [&] {
      if constexpr (kPaged) return cute::make_tuple(gKV(_, _, _, 0), gKV(_, _, 0, 0));
      else return cute::make_tuple(gKV(_, _, 0), gKV(_, _, 0));
    }();
    auto tCrB = thr_mma.partition_sg_fragment_B(mma_tile);
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(copy_tile);
    using scale_vec_t = intel::vector_t<ElementScale, kScaleBytesPerLane>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrB.shape()))::value,
        mma_k, kScaleGroup, ScaleBlockShape, ScaleBlockShape>();
    Tensor sfa_view = make_tensor(
        recast<scale_vec_t>(sfa).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrA.shape())), _1>{}, Stride<_1, _0, _0>{}));

    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(make_identity_tensor(select<0, 1>(wg_tile)));
    constexpr int kEpiM0 = decltype(size<0>(tCrC))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC))::value;
    static_assert(decltype(size<2>(tCrC))::value == 1);
    static_assert(kEpiM0 * kEpiM1 == kMmaHeads);
    // Weights are uniform across lanes (C rows = heads): scalar operands in the epilogue.
    float w_reg[kEpiM0][kEpiM1];
    {
      const cutlass::bfloat16_t* w = p.weights + int64_t(row) * p.w_row_stride;
      CUTE_UNROLL
      for (int i = 0; i < kEpiM0; ++i)
        CUTE_UNROLL
        for (int j = 0; j < kEpiM1; ++j) {
          const int h = get<0>(tCcC(i, j, 0));
          w_reg[i][j] = h < kNativeHeads ? float(w[h]) : 0.0f;
        }
    }
    // C columns are tokens: lane l holds column l, which the striped store below relies on.
    uint16_t* row_out = reinterpret_cast<uint16_t*>(p.out + int64_t(row) * p.out_row_stride);

    decltype(tBrB) bufB[kNB][kBlocksPerUnit];
    decltype(tCrB) fragB[kNB];
    uint32_t sfb_raw[kNB];
    bool bad_blk[kNB];
    // C column / scale lane l is token l of the unit: block l / SBK, offset l % SBK.
    const int lane_blk = lane / kSbk;
    const int lane_tok = lane % kSbk + y_off;
    // Paged scales: page p's int32 scale for row y is at kv + p*page_stride + page_kv*D + 4*y.
    const int32_t* page_sf = reinterpret_cast<const int32_t*>(p.kv + int64_t(p.page_kv) * kBytesPerToken);
    const int32_t* kv_sf = p.kv_sf + base_token;
    const int64_t page_stride_i32 = p.page_stride / 4;
    // SFB blob: only even bytes (tokens 0..15) are live; odd bytes stay zero.
    auto sfb = make_tensor<ElementScale>(Layout<Shape<Int<kScaleBytesPerLane>, _1, _1>>{});
    auto sfb_u8 = recast<uint8_t>(sfb);
    CUTE_UNROLL
    for (int v = 0; v < kScaleBytesPerLane; ++v) sfb_u8(v) = 0;
    Tensor sfb_view = make_tensor(
        recast<scale_vec_t>(sfb).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{}, Stride<_1, _0, _0>{}));

    for (int jb = j_begin; jb < j_end; jb += kNB) {
      // Issue all loads of this group first.
      CUTE_UNROLL
      for (int n = 0; n < kNB; ++n) {
        const BlockRef lb = (kBlocksPerUnit == 2 && lane_blk) ? blk[n][kBlocksPerUnit - 1] : blk[n][0];
        bad_blk[n] = lb.bad;
        if constexpr (kPaged) {
          sfb_raw[n] = uint32_t(page_sf[lb.pg * page_stride_i32 + lb.t + lane_tok]);
        } else {
          // Tokens past the surface load as zero KV, so any finite scale works: clamp, no branch.
          const int token = cute::min(lb.t * kSbk + lane_tok, surface_rows - 1);
          sfb_raw[n] = uint32_t(kv_sf[token]);
        }
        copy(copy_kv, tile_of(tBgB, blk[n][0]), bufB[n][0]);
        if constexpr (kBlocksPerUnit == 2) copy(copy_kv_hi, tile_of(tBgB_hi, blk[n][1]), bufB[n][1]);
      }
      // Next group's indices + prefetch.
      const int jn = jb + kNB;
      CUTE_UNROLL
      for (int n = 0; n < kNB; ++n) {
        CUTE_UNROLL
        for (int h = 0; h < kBlocksPerUnit; ++h) blk[n][h] = load_block_idx((jn + n) * kBlocksPerUnit + h);
        prefetch_unit(blk[n]);
      }
      uint16_t res[kNB];
      CUTE_UNROLL
      for (int n = 0; n < kNB; ++n) {
        if constexpr (kBlocksPerUnit == 2) {
          // B fragment bytes: byte j (j % 4 < 2) holds tokens 0-7 of the tile, j % 4 >= 2
          // tokens 8-15 (fp8 and fp4; the K index of a byte depends on its position).
          // Byte-element selects map to whole half-GRF moves; dword views of the
          // same storage force byte transposes.
          auto* lo = reinterpret_cast<uint8_t*>(&bufB[n][0]);
          auto const* hi = reinterpret_cast<uint8_t const*>(&bufB[n][1]);
          CUTE_UNROLL
          for (int i = 0; i < int(sizeof(bufB[n][0])); ++i)
            if (i % 4 >= 2) lo[i] = hi[i];
        }
        reorder(bufB[n][0], fragB[n]);
        CUTE_UNROLL
        for (int kg = 0; kg < 4; ++kg) sfb_u8(2 * kg) = uint8_t(sfb_raw[n] >> (8 * kg));
        cute::gemm(mma.without_acc(),
                   make_zip_tensor(tCrA, sfa_view, get<0>(scale_offsets), get<2>(scale_offsets)),
                   make_zip_tensor(fragB[n], sfb_view, get<1>(scale_offsets), get<3>(scale_offsets)),
                   tCrC);
        // Reduce only native heads; keep four independent chains for H32.
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; ++i)
          CUTE_UNROLL
          for (int j = 0; j < kEpiM1; ++j) {
            if (get<0>(tCcC(i, j, 0)) < kNativeHeads)
              acc[(i * kEpiM1 + j) % 4] = sycl::fma(sycl::fmax(tCrC(i, j, 0), 0.f), w_reg[i][j],
                                                     acc[(i * kEpiM1 + j) % 4]);
          }
        res[n] = bad_blk[n] ? kNaN : cutlass::bfloat16_t((acc[0] + acc[1]) + (acc[2] + acc[3])).raw();
      }
      // Pairs of units: lane l writes columns (jb+n)*16 + l and (jb+n+1)*16 + l,
      // i.e. a striped 64 B subgroup block store.
      CUTE_UNROLL
      for (int n = 0; n < kNB; n += 2) {
        if (jb + n + 1 < j_end) {
          namespace syclex = sycl::ext::oneapi::experimental;
          auto gptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                               sycl::access::decorated::yes>(row_out + static_cast<int64_t>(jb + n) * kUnit)
                          .get_decorated();
          syclex::group_store(sg_handle, sycl::span<uint16_t, 2>(res + n, 2), gptr,
                              syclex::properties{syclex::data_placement_striped, syclex::full_group,
                                                 syclex::alignment<16>});
        } else if (jb + n < j_end) {
          row_out[(jb + n) * kUnit + lane] = res[n];
        }
      }
    }
  }
};

}  // namespace sparse_mqa
