// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause

// Causal sliding-window MLA prefill over a paged DeepSeek V3.2 fp8_ds_mla
// cache. A work-group owns 64 query rows (tokens x heads of one request). Two
// subgroups share 16 rows and split D: each computes half of the QK scores
// and owns half of O. Key blocks are read with 2D block loads straight from
// the cache pages and converted to fp16 in registers; the per-token NoPE
// scales are applied to the QK partial scores and to P.

#include <ATen/xpu/XPUContext.h>
#include <torch/extension.h>

#include <cute/algorithm/subgroup_algorithms.hpp>
#include <cute/atom/copy_traits_xe_2d.hpp>
#include <cute/tensor.hpp>

#include "../../namespace_config.h"
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include "../../utils.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace FLASH_NAMESPACE {
namespace {

using namespace cute;
using cutlass::bfloat16_t;
using cutlass::float_e4m3_t;
using cutlass::half_t;

constexpr int kSG = 16;
constexpr int kRowsPerSg = 16;
constexpr int kNumSg = 8;                    // four subgroup pairs
constexpr int kBM = kRowsPerSg * kNumSg / 2; // query rows per work-group
constexpr int kBN = 32;                      // keys per block
constexpr int kDNope = 512;
constexpr int kDRope = 64;
constexpr int kDQk = kDNope + kDRope;
constexpr int kDV = 512;
// fp8_ds_mla row: [512 e4m3 NoPE][4 fp32 scales][64 bf16 RoPE].
constexpr int kRowBytes = 656;
constexpr int kScaleOffset = 512;
constexpr int kRopeOffset = 528;
constexpr int kScaleGroup = 128;
constexpr int kDChunk = 32;
// Each subgroup of a pair owns half of NoPE, RoPE and O.
constexpr int kNopeChunks = kDNope / 2 / kDChunk;      // 8
constexpr int kVChunks = kDV / 2 / kDChunk;            // 8
constexpr int kChunksPerGroup = kScaleGroup / kDChunk; // 4
constexpr int kGroups = kNopeChunks / kChunksPerGroup; // 2
static_assert(kDRope / 2 == kDChunk, "one RoPE chunk per subgroup");
// Lazy softmax rescale: the running max is raised only when a block exceeds
// it by more than this (log2 units), so P <= 2^kRescaleSlack.
constexpr float kRescaleSlack = 8.f;

// SLM: per subgroup its fp16 NoPE Q fragments, then two parities of the
// partial QK scores the pair exchanges.
constexpr int kQChunkDwords = kRowsPerSg * kDChunk / 2 / kSG; // 16
constexpr int kQSlmBytes = kNopeChunks * kQChunkDwords * 4 * kSG;
constexpr int kSDwords = kRowsPerSg * kBN / kSG; // 32 per lane
constexpr int kSSlmBytes = kSDwords * 4 * kSG;
constexpr int kSlmBytes = kNumSg * (kQSlmBytes + 2 * kSSlmBytes);

using SgLayout = Layout<Shape<_1, _1, _1>>;
using TileQK = Shape<Int<kRowsPerSg>, Int<kBN>, Int<kDChunk>>;
using TilePV = Shape<Int<kRowsPerSg>, Int<kDChunk>, Int<kBN>>;
using MmaQKH = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, half_t>>,
                                       Layout<TileQK>, SgLayout>::TiledMMA;
using MmaQKB =
    typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, bfloat16_t>>,
                            Layout<TileQK>, SgLayout>::TiledMMA;
using MmaPV = typename TiledMMAHelper<MMA_Atom<XE_DPAS_TT<8, float, half_t>>,
                                      Layout<TilePV>, SgLayout>::TiledMMA;

using Float4 = cute::intel::vector_t<float, 4>;

int log2_or_negative(int v) {
  if (v <= 0 || (v & (v - 1)) != 0)
    return -1;
  int s = 0;
  while ((1 << s) < v)
    ++s;
  return s;
}

// Raw register copies of a fragment to and from SLM with sub-group block
// messages: element e of lane l lives at slm[16 * e + l].
#ifdef __SYCL_DEVICE_ONLY__
template <typename E, int N>
using DevVec = E __attribute__((ext_vector_type(N)));
#endif

template <class Frag>
CUTLASS_DEVICE void frag_to_slm(const Frag &f, uint8_t *slm) {
#ifdef __SYCL_DEVICE_ONLY__
  using T = typename Frag::value_type;
  using E = cute::uint_bit_t<sizeof_bits_v<T>>;
  constexpr int N = decltype(f.size())::value;
  constexpr int V = 8;
  static_assert(N % V == 0);
  const auto *src =
      reinterpret_cast<const DevVec<E, V> *>(raw_pointer_cast(f.data()));
  auto *dst =
      syclex::static_address_cast<sycl::access::address_space::local_space>(
          reinterpret_cast<E *>(slm))
          .get_decorated();
  CUTE_UNROLL
  for (int k = 0; k < N / V; ++k) {
    __spirv_SubgroupBlockWriteINTEL(dst + k * V * kSG, src[k]);
  }
#else
  (void)f, (void)slm;
#endif
}

template <class Frag>
CUTLASS_DEVICE void slm_to_frag(const uint8_t *slm, Frag &f) {
#ifdef __SYCL_DEVICE_ONLY__
  using T = typename Frag::value_type;
  using E = cute::uint_bit_t<sizeof_bits_v<T>>;
  constexpr int N = decltype(f.size())::value;
  constexpr int V = 8;
  static_assert(N % V == 0);
  auto *dst = reinterpret_cast<DevVec<E, V> *>(raw_pointer_cast(f.data()));
  const auto *src =
      syclex::static_address_cast<sycl::access::address_space::local_space>(
          reinterpret_cast<const E *>(slm))
          .get_decorated();
  CUTE_UNROLL
  for (int k = 0; k < N / V; ++k) {
    dst[k] = __spirv_SubgroupBlockReadINTEL<DevVec<E, V>>(src + k * V * kSG);
  }
#else
  (void)slm, (void)f;
#endif
}

template <bool HAS_SINK> struct MlaWindowPrefillKernel {
  const bfloat16_t *__restrict q; // [s_q * h_q, 576]
  const uint8_t *__restrict kv;   // pages of [block_size, 656]
  const int *__restrict block_table;
  const int *__restrict cu_seqlens_q;
  const int *__restrict seq_lens;
  const float *__restrict attn_sink;
  bfloat16_t *__restrict out; // [s_q * h_q, 512]
  float *__restrict lse;      // [s_q * h_q]
  int64_t kv_block_stride;    // bytes between pages
  int64_t block_table_stride;
  int num_blocks;
  int block_shift; // log2(block_size)
  int num_reqs;
  int h_q;
  int window;
  int tile_tokens;  // query tokens per work-group tile
  int head_tiles;   // work-groups per tile of tokens
  float scale_log2; // sm_scale * log2(e)

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<kSG>,
                              DEEPKLOX_GRF_PROP(512),
                              syclex::work_group_scratch_size(kSlmBytes)};
  }

  struct Tile {
    int req, first_row, tokens, first_pos;
  };

  // Maps token tile `g` to its request; requests are cut into tiles of
  // tile_tokens tokens each. False past the last tile.
  CUTLASS_DEVICE bool find_tile(sycl::sub_group sg, int lane, int g,
                                Tile &t) const {
    int acc = 0;
    for (int base = 0; base < num_reqs; base += kSG) {
      const int r = base + lane;
      int start = 0, len = 0;
      if (r < num_reqs) {
        start = cu_seqlens_q[r];
        len = cu_seqlens_q[r + 1] - start;
      }
      const int cnt = (len + tile_tokens - 1) / tile_tokens;
      const int incl =
          sycl::inclusive_scan_over_group(sg, cnt, sycl::plus<int>());
      const bool hit = r < num_reqs && acc + incl > g;
      const int first =
          sycl::reduce_over_group(sg, hit ? lane : kSG, sycl::minimum<int>());
      if (first < kSG) {
        const int j = g - acc - sycl::select_from_group(sg, incl - cnt, first);
        const int q_start = sycl::select_from_group(sg, start, first);
        const int q_len = sycl::select_from_group(sg, len, first);
        t.req = base + first;
        t.first_row = q_start + j * tile_tokens;
        t.tokens = cute::min(tile_tokens, q_len - j * tile_tokens);
        t.first_pos = seq_lens[t.req] - q_len + j * tile_tokens;
        return true;
      }
      acc += sycl::select_from_group(sg, incl, kSG - 1);
    }
    return false;
  }

  [[intel::kernel_args_restrict]] void operator()(sycl::nd_item<3> item) const {
    using cute::get;
    auto sg = item.get_sub_group();
    const int lane = int(sg.get_local_linear_id());
    const int sg_id = int(sg.get_group_linear_id());
    const int pair = sg_id >> 1;
    const int half = sg_id & 1; // which half of D this subgroup owns
    const int wg = int(item.get_group(2));

    Tile tile;
    if (!find_tile(sg, lane, wg / head_tiles, tile))
      return;
    // Rows of this pair: 16 heads of one token, or (h_q == 8) two tokens.
    const int tile_row = (wg % head_tiles) * kBM + pair * kRowsPerSg;
    const int tok = tile_row / h_q;
    const int head0 = tile_row % h_q;
    const int valid_rows =
        cute::max(0, cute::min(kRowsPerSg, (tile.tokens - tok) * h_q));
    const bool active = valid_rows > 0;
    const int pos_first = tile.first_pos + tok;
    const int pos_last = pos_first + (valid_rows - 1) / h_q;
    const int64_t row0 =
        static_cast<int64_t>(tile.first_row + tok) * h_q + head0;

    uint8_t *slm = deepklox::scratch_ptr<uint8_t>();
    uint8_t *slm_q = slm + sg_id * kQSlmBytes;
    uint8_t *slm_s = slm + kNumSg * kQSlmBytes;
    auto s_slot = [&](int parity, int s) {
      return slm_s + (parity * kNumSg + s) * kSSlmBytes;
    };

    MmaQKH mma_h{};
    MmaQKB mma_b{};
    MmaPV mma_pv{};
    auto thr_h = mma_h.get_slice(lane);
    auto thr_b = mma_b.get_slice(lane);
    auto thr_pv = mma_pv.get_slice(lane);

    // ---- Q: this half's NoPE as fp16 A fragments in SLM, RoPE resident ----
    Tensor Q = make_tensor(
        make_gmem_ptr(q + row0 * kDQk),
        make_layout(make_shape(cute::max(valid_rows, 1), Int<kDQk>{}),
                    make_stride(Int<kDQk>{}, _1{})));
    Tensor cQ =
        make_identity_tensor(make_shape(Int<kRowsPerSg>{}, Int<kDQk>{}));
    Tensor gQ = local_tile(cQ, select<0, 2>(TileQK{}), make_coord(0, _));
    const int nope_chunk0 = half * kNopeChunks;
    const int rope_chunk = kDNope / kDChunk + half;

    auto copy_qh = make_block_2d_copy_A(mma_h, Q);
    auto thr_copy_qh = copy_qh.get_slice(lane);
    auto tQgQh = thr_copy_qh.partition_S(gQ);
    auto tQrQh = thr_copy_qh.partition_sg_fragment_D(gQ(_, _, 0));
    auto tArQh = thr_h.partition_sg_fragment_A(gQ(_, _, 0));
    static_assert(decltype(tArQh.size())::value * sizeof(half_t) ==
                  kQChunkDwords * 4);

    auto copy_qb = make_block_2d_copy_A(mma_b, Q);
    auto thr_copy_qb = copy_qb.get_slice(lane);
    auto tQrQb = thr_copy_qb.partition_sg_fragment_D(gQ(_, _, 0));
    auto tArQb = thr_b.partition_sg_fragment_A(gQ(_, _, 0));
    float nope_up = 1.f;
    if (active) {
      copy(copy_qb, thr_copy_qb.partition_S(gQ)(_, _, _, rope_chunk), tQrQb);
      reorder(tQrQb, tArQb);

      // fp16 NoPE Q is scaled by 2^-q_shift so |q| stays inside fp16; the
      // factor is folded back into the NoPE scores.
      float q_amax = 0.f;
      CUTE_UNROLL
      for (int c = 0; c < kNopeChunks; ++c) {
        copy(copy_qh, tQgQh(_, _, _, nope_chunk0 + c), tQrQh);
        CUTE_UNROLL
        for (int i = 0; i < tQrQh.size(); ++i) {
          q_amax = sycl::fmax(q_amax, sycl::fabs(float(tQrQh(i))));
        }
      }
      q_amax = sycl::reduce_over_group(sg, q_amax, sycl::maximum<float>());
      // q_amax < 2^q_exp
      const int q_exp =
          int((sycl::bit_cast<uint32_t>(q_amax) >> 23) & 0xFF) - 126;
      const int q_shift = cute::max(0, q_exp - 15);
      const float q_down = sycl::ldexp(1.f, -q_shift);
      nope_up = sycl::ldexp(1.f, q_shift);

      CUTE_UNROLL
      for (int c = 0; c < kNopeChunks; ++c) {
        copy(copy_qh, tQgQh(_, _, _, nope_chunk0 + c), tQrQh);
        if (q_shift > 0) {
          CUTE_UNROLL
          for (int i = 0; i < tQrQh.size(); ++i) {
            tQrQh(i) = bfloat16_t(float(tQrQh(i)) * q_down);
          }
        }
        reorder(tQrQh, tArQh);
        frag_to_slm(tArQh, slm_q + c * kQSlmBytes / kNopeChunks);
      }
    }

    // ---- per-block fragments ----
    Tensor cS = make_identity_tensor(select<0, 1>(TileQK{}));
    auto tSrS = thr_h.partition_sg_fragment_C(cS);
    auto tSrAcc = thr_h.partition_sg_fragment_C(cS);
    auto tScS = thr_h.partition_C(cS);
    using RowFrag = decltype(reduce<1>(tSrS, sycl::plus<void>{}));
    using ColFrag = decltype(reduce<0>(tSrS, sycl::plus<void>{}));
    static_assert(decltype(tSrS.size())::value == kSDwords);

    using SingleFragO = decltype(thr_pv.partition_sg_fragment_C(
        make_identity_tensor(select<0, 1>(TilePV{}))));
    using FragO = expand_sg_fragment_t<SingleFragO, 1, kVChunks>;
    FragO tOrO;
    clear(tOrO);
    auto tArP = thr_pv.partition_sg_fragment_A(cS);

    RowFrag row_max, row_sum;
    fill(row_max, -INFINITY);
    fill(row_sum, 0.f);
    float v_ref[kGroups];
    CUTE_UNROLL
    for (int g = 0; g < kGroups; ++g)
      v_ref[g] = 0.f;

    // Coordinates for the per-block cache views: K is (key, d), V is (d, key).
    Tensor cK = make_identity_tensor(make_shape(Int<kBN>{}, Int<kDNope>{}));
    Tensor cKr = make_identity_tensor(make_shape(Int<kBN>{}, Int<kDChunk>{}));
    Tensor cV = make_identity_tensor(make_shape(Int<kDV>{}, Int<kBN>{}));

    // This half's NoPE scales of the block's keys. Keys past `rows` are inside
    // the page but may be unset, so they get 0.
    auto load_scales = [&](const uint8_t *blk, int rows,
                           ColFrag(&cs)[kGroups]) {
      CUTE_UNROLL
      for (int i = 0; i < cs[0].size(); ++i) {
        const int n = lane + i * kSG;
        const Float4 s = *reinterpret_cast<const Float4 *>(blk + n * kRowBytes +
                                                           kScaleOffset);
        CUTE_UNROLL
        for (int g = 0; g < kGroups; ++g) {
          cs[g](i) = n < rows ? s[half * kGroups + g] : 0.f;
        }
      }
    };

    const int *bt_row =
        block_table + static_cast<int64_t>(tile.req) * block_table_stride;
    const int block_mask = (1 << block_shift) - 1;
    const int own_first = cute::max(0, pos_first - window + 1);
    // All subgroups walk the work-group's key range for the pair barriers.
    const int tile_last = tile.first_pos + tile.tokens - 1;
    const int b_begin = cute::max(0, tile.first_pos - window + 1) / kBN;
    const int b_end = tile_last >= 0 ? tile_last / kBN + 1 : 0;

    CUTE_NO_UNROLL
    for (int b = b_begin; b < b_end; ++b) {
      const int pos0 = b * kBN;
      const int page = bt_row[pos0 >> block_shift];
      const bool run = active && page >= 0 && page < num_blocks &&
                       pos0 + kBN > own_first && pos0 <= pos_last;
      const uint8_t *blk = kv + static_cast<int64_t>(page) * kv_block_stride +
                           static_cast<int64_t>(pos0 & block_mask) * kRowBytes;
      // Keys past the last row read as zero: the page tail may be unset.
      const int rows = cute::min(kBN, pos_last - pos0 + 1);
      // 2D block surfaces start 64-byte aligned; pages may be only 16-byte
      // aligned, so the views start up to 48 bytes early and x is shifted.
      const int x0 = int(reinterpret_cast<uintptr_t>(blk) & 63);
      const uint8_t *base = blk - x0;

      Tensor Kn = make_tensor(
          make_gmem_ptr(reinterpret_cast<const float_e4m3_t *>(base)),
          make_layout(make_shape(rows, kRowBytes + x0),
                      make_stride(Int<kRowBytes>{}, _1{})));
      Tensor Kr = make_tensor(
          make_gmem_ptr(reinterpret_cast<const bfloat16_t *>(base)),
          make_layout(make_shape(rows, (kRowBytes + x0) / 2),
                      make_stride(Int<kRowBytes / 2>{}, _1{})));
      Tensor Vt = make_tensor(
          make_gmem_ptr(reinterpret_cast<const float_e4m3_t *>(base)),
          make_layout(make_shape(kRowBytes + x0, rows),
                      make_stride(_1{}, Int<kRowBytes>{})));
      Tensor gK = local_tile(domain_offset(make_coord(0, x0), cK),
                             select<1, 2>(TileQK{}), make_coord(0, _));
      Tensor gKr = domain_offset(
          make_coord(0, (kRopeOffset + x0) / 2 + half * kDChunk), cKr);
      Tensor gV = local_tile(domain_offset(make_coord(x0, 0), cV),
                             select<1, 2>(TilePV{}), make_coord(_, 0));
      auto copy_v = make_block_2d_copy_B(mma_pv, Vt);
      auto thr_copy_v = copy_v.get_slice(lane);
      auto tVgV = thr_copy_v.partition_S(gV);
      using VFrag = decltype(thr_copy_v.partition_sg_fragment_D(gV(_, _, 0)));
      VFrag vbuf[2];
      const int v_chunk0 = half * kVChunks;
      ColFrag col_scale[kGroups];

      if (run) {
        auto copy_k = make_block_2d_copy_B(mma_h, Kn);
        auto thr_copy_k = copy_k.get_slice(lane);
        auto tKgK = thr_copy_k.partition_S(gK);
        auto tBrK = thr_h.partition_sg_fragment_B(gK(_, _, 0));
        using KFrag = decltype(thr_copy_k.partition_sg_fragment_D(gK(_, _, 0)));
        KFrag kbuf[2];

        auto copy_kr = make_block_2d_copy_B(mma_b, Kr);
        auto thr_copy_kr = copy_kr.get_slice(lane);
        auto tKrKr = thr_copy_kr.partition_sg_fragment_D(cKr);
        auto tBrKr = thr_b.partition_sg_fragment_B(cKr);

        copy(copy_kr, thr_copy_kr.partition_S(gKr), tKrKr);
        copy(copy_k, tKgK(_, _, _, nope_chunk0), kbuf[0]);
        load_scales(blk, rows, col_scale);

        // Partial S = RoPE half + sum_g scale_g * (Q_g . K_g)
        clear(tSrS);
        reorder(tKrKr, tBrKr);
        cute::gemm(mma_b, tArQb, tBrKr, tSrS);
        CUTE_UNROLL
        for (int c = 0; c < kNopeChunks; ++c) {
          if (c % kChunksPerGroup == 0)
            clear(tSrAcc);
          if (c + 1 < kNopeChunks) {
            copy(copy_k, tKgK(_, _, _, nope_chunk0 + c + 1), kbuf[(c + 1) & 1]);
          }
          slm_to_frag(slm_q + c * kQSlmBytes / kNopeChunks, tArQh);
          reorder(kbuf[c & 1], tBrK);
          cute::gemm(mma_h, tArQh, tBrK, tSrAcc);
          if (c % kChunksPerGroup == kChunksPerGroup - 1) {
            const int g = c / kChunksPerGroup;
            CUTE_UNROLL
            for (int i = 0; i < tSrS.size(); ++i) {
              tSrS(i) +=
                  tSrAcc(i) * (broadcast<1>(col_scale[g], tSrS, i) * nope_up);
            }
          }
        }
        frag_to_slm(tSrS, s_slot(b & 1, sg_id));
        copy(copy_v, tVgV(_, _, _, v_chunk0), vbuf[0]);
      }

      sycl::group_barrier(item.get_group());
      if (!run)
        continue;

      auto tBrV = thr_pv.partition_sg_fragment_B(gV(_, _, 0));

      // Full S = both halves' partials, added in the same order by both.
      auto tSrOther = tSrAcc;
      slm_to_frag(s_slot(b & 1, sg_id ^ 1), tSrOther);
      CUTE_UNROLL
      for (int i = 0; i < tSrS.size(); ++i) {
        tSrS(i) =
            (half ? tSrOther(i) + tSrS(i) : tSrS(i) + tSrOther(i)) * scale_log2;
      }
      // Row r of this pair is at position pos_first + (r >= h_q).
      if (pos0 < pos_last - window + 1 || pos0 + kBN - 1 > pos_first) {
        CUTE_UNROLL
        for (int i = 0; i < tSrS.size(); ++i) {
          const int p = pos_first + (get<0>(tScS(i)) >= h_q);
          const int kp = pos0 + get<1>(tScS(i));
          if (kp <= p - window || kp > p)
            tSrS(i) = -INFINITY;
        }
      }

      // Online softmax in the log2 domain with a lazily raised max.
      auto blk_max = reduce<1>(tSrS, sycl::maximum<void>{});
      bool raise = false;
      CUTE_UNROLL
      for (int i = 0; i < row_max.size(); ++i) {
        raise |= blk_max(i) > row_max(i) + kRescaleSlack;
      }
      if (sycl::any_of_group(sg, raise)) {
        RowFrag alpha;
        CUTE_UNROLL
        for (int i = 0; i < row_max.size(); ++i) {
          const float m = sycl::fmax(row_max(i), blk_max(i));
          alpha(i) = m == -INFINITY ? 1.f : sycl::native::exp2(row_max(i) - m);
          row_max(i) = m;
          row_sum(i) *= alpha(i);
        }
        CUTE_UNROLL
        for (int i = 0; i < tOrO.size(); ++i) {
          tOrO(i) *= broadcast<0>(alpha, tOrO, i);
        }
      }
      CUTE_UNROLL
      for (int i = 0; i < tSrS.size(); ++i) {
        const float m = broadcast<0>(row_max, tSrS, i);
        tSrS(i) = sycl::native::exp2(tSrS(i) - (m == -INFINITY ? 0.f : m));
      }
      auto blk_sum = reduce<1>(tSrS, sycl::plus<void>{});
      CUTE_UNROLL
      for (int i = 0; i < row_sum.size(); ++i)
        row_sum(i) += blk_sum(i);

      // O_g is kept divided by v_ref[g], the largest V scale seen so far, so
      // P * scale / v_ref stays within [0, 2^kRescaleSlack] in fp16.
      CUTE_UNROLL
      for (int g = 0; g < kGroups; ++g) {
        float lane_max = 0.f;
        CUTE_UNROLL
        for (int i = 0; i < col_scale[g].size(); ++i) {
          lane_max = sycl::fmax(lane_max, col_scale[g](i));
        }
        const float ref =
            sycl::reduce_over_group(sg, lane_max, sycl::maximum<float>());
        if (ref > v_ref[g]) {
          const float ratio = v_ref[g] * sycl::native::recip(ref);
          CUTE_UNROLL
          for (int cc = 0; cc < kChunksPerGroup; ++cc) {
            auto o = tOrO(_, _, _, g * kChunksPerGroup + cc);
            CUTE_UNROLL
            for (int i = 0; i < o.size(); ++i)
              o(i) *= ratio;
          }
          v_ref[g] = ref;
        }
      }

      CUTE_UNROLL
      for (int c = 0; c < kVChunks; ++c) {
        const int g = c / kChunksPerGroup;
        if (c % kChunksPerGroup == 0) {
          const float inv_ref = v_ref[g] > 0.f ? 1.f / v_ref[g] : 0.f;
          auto tSrP = tSrAcc;
          CUTE_UNROLL
          for (int i = 0; i < tSrS.size(); ++i) {
            tSrP(i) = tSrS(i) * (broadcast<1>(col_scale[g], tSrS, i) * inv_ref);
          }
          reorder(tSrP, tArP);
        }
        if (c + 1 < kVChunks) {
          copy(copy_v, tVgV(_, _, _, v_chunk0 + c + 1), vbuf[(c + 1) & 1]);
        }
        reorder(vbuf[c & 1], tBrV);
        cute::gemm(mma_pv, tArP, tBrV, tOrO(_, _, _, c));
      }
    }

    if (!active)
      return;

    // ---- epilogue ----
    RowFrag inv_sum;
    CUTE_UNROLL
    for (int i = 0; i < row_sum.size(); ++i) {
      float denom = row_sum(i);
      if constexpr (HAS_SINK) {
        const float sink = attn_sink[(head0 + lane) % h_q];
        denom += sycl::native::exp2(sink * float(M_LOG2E) - row_max(i));
      }
      inv_sum(i) = denom > 0.f ? 1.f / denom : 0.f;
    }
    if (half == 0 && lane < valid_rows) {
      lse[row0 + lane] =
          row_sum(0) > 0.f
              ? (row_max(0) + sycl::log2(row_sum(0))) * float(M_LN2)
              : INFINITY;
    }

    CUTE_UNROLL
    for (int c = 0; c < kVChunks; ++c) {
      auto o = tOrO(_, _, _, c);
      const float r = v_ref[c / kChunksPerGroup];
      CUTE_UNROLL
      for (int i = 0; i < o.size(); ++i)
        o(i) *= r;
    }
    CUTE_UNROLL
    for (int i = 0; i < tOrO.size(); ++i) {
      tOrO(i) *= broadcast<0>(inv_sum, tOrO, i);
    }

    Tensor O = make_tensor(make_gmem_ptr(out + row0 * kDV + half * (kDV / 2)),
                           make_layout(make_shape(valid_rows, Int<kDV / 2>{}),
                                       make_stride(Int<kDV>{}, _1{})));
    auto copy_o = make_block_2d_copy_D(mma_pv, O);
    auto thr_copy_o = copy_o.get_slice(lane);
    Tensor cO =
        make_identity_tensor(make_shape(Int<kRowsPerSg>{}, Int<kDV / 2>{}));
    auto tOrOut = thr_copy_o.partition_sg_fragment_S(cO);
    reorder(tOrO, tOrOut);
    copy(copy_o, tOrOut, thr_copy_o.partition_D(cO));
  }
};

} // namespace

// Causal sliding-window MLA prefill over the paged V3.2 fp8_ds_mla cache. The
// i-th query row of request r is at position
// p = seq_lens[r] - (cu_seqlens_q[r + 1] - cu_seqlens_q[r]) + i and attends
// the keys at positions (p - window, p] of request r. Those keys must be in
// the cache. Rows outside cu_seqlens_q are not written.
std::vector<at::Tensor> flash_mla_window_prefill_interface(
    const at::Tensor &q,            // [s_q, h_q, 576] bf16
    const at::Tensor &kv_cache,     // [num_blocks, block_size, (1,) 656]
    const at::Tensor &block_table,  // [>= num_reqs, max_blocks] int32
    const at::Tensor &cu_seqlens_q, // [num_reqs + 1] int32
    const at::Tensor &seq_lens,     // [num_reqs] int32
    int64_t window, double sm_scale,
    const std::optional<at::Tensor> &attn_sink, // [h_q] fp32
    const std::optional<at::Tensor> &output) {  // [s_q, h_q, 512] bf16
  TORCH_CHECK(is_xe3p_arch(q.device().index()),
              "flash_mla_window_prefill: requires an Xe3P (CRI) device");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == kDQk, "q must be [s_q, h_q, 576]");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16, "q must be bfloat16");
  TORCH_CHECK(q.is_contiguous(), "q must be contiguous");
  const int64_t s_q = q.size(0);
  const int64_t h_q = q.size(1);
  // A subgroup pair takes 16 rows: 16 heads of one token, or 8 heads of two.
  TORCH_CHECK(h_q == 8 || h_q == 16 || h_q == 32 || (h_q > 0 && h_q % kBM == 0),
              "h_q must be 8, 16, 32 or a multiple of 64; got ", h_q);
  TORCH_CHECK(window >= 1 && window <= std::numeric_limits<int>::max(),
              "window must be positive");

  TORCH_CHECK(kv_cache.scalar_type() == at::kByte ||
                  kv_cache.scalar_type() == at::kFloat8_e4m3fn,
              "kv_cache must be uint8 or float8_e4m3fn fp8_ds_mla storage");
  TORCH_CHECK(
      (kv_cache.dim() == 3 || (kv_cache.dim() == 4 && kv_cache.size(2) == 1)) &&
          kv_cache.size(-1) == kRowBytes,
      "kv_cache must be [num_blocks, block_size, (1,) 656]");
  const int64_t num_blocks = kv_cache.size(0);
  const int64_t block_size = kv_cache.size(1);
  const int block_shift = log2_or_negative(static_cast<int>(block_size));
  TORCH_CHECK(block_shift >= 0 && block_size >= kBN,
              "kv_cache block_size must be a power of 2 and at least ", kBN);
  TORCH_CHECK(kv_cache.stride(-1) == 1 && kv_cache.stride(1) == kRowBytes,
              "kv_cache rows must be contiguous 656-byte rows");
  TORCH_CHECK(kv_cache.stride(0) >= block_size * kRowBytes &&
                  kv_cache.stride(0) % 16 == 0,
              "kv_cache pages must not overlap and must be 16-byte aligned");
  TORCH_CHECK(num_blocks <= std::numeric_limits<int>::max(),
              "too many kv_cache blocks");

  TORCH_CHECK(seq_lens.dim() == 1 && seq_lens.scalar_type() == at::kInt &&
                  seq_lens.is_contiguous(),
              "seq_lens must be a contiguous int32 [num_reqs] tensor");
  const int64_t num_reqs = seq_lens.size(0);
  TORCH_CHECK(cu_seqlens_q.dim() == 1 && cu_seqlens_q.size(0) == num_reqs + 1 &&
                  cu_seqlens_q.scalar_type() == at::kInt &&
                  cu_seqlens_q.is_contiguous(),
              "cu_seqlens_q must be a contiguous int32 [num_reqs + 1] tensor");
  TORCH_CHECK(block_table.dim() == 2 && block_table.size(0) >= num_reqs &&
                  block_table.scalar_type() == at::kInt &&
                  block_table.stride(1) == 1,
              "block_table must be int32 [>= num_reqs, max_blocks] with "
              "contiguous rows");
  CHECK_DEVICE(q);
  CHECK_DEVICE(kv_cache);
  CHECK_DEVICE(block_table);
  CHECK_DEVICE(cu_seqlens_q);
  CHECK_DEVICE(seq_lens);
  if (attn_sink.has_value()) {
    const at::Tensor &s = attn_sink.value();
    TORCH_CHECK(s.dim() == 1 && s.size(0) == h_q &&
                    s.scalar_type() == at::kFloat && s.is_contiguous(),
                "attn_sink must be a contiguous float32 [h_q] tensor");
    CHECK_DEVICE(s);
  }

  const c10::DeviceGuard device_guard(q.device());
  at::Tensor out = output.has_value() ? output.value()
                                      : at::empty({s_q, h_q, kDV}, q.options());
  if (output.has_value()) {
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.dim() == 3 &&
                    out.size(0) == s_q && out.size(1) == h_q &&
                    out.size(2) == kDV && out.is_contiguous(),
                "out must be a contiguous bfloat16 [s_q, h_q, 512] tensor");
    CHECK_DEVICE(out);
  }
  at::Tensor lse = at::empty({s_q, h_q}, q.options().dtype(at::kFloat));
  // 2D block messages need 64-byte aligned surfaces.
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 64 == 0 &&
                  reinterpret_cast<uintptr_t>(out.data_ptr()) % 64 == 0,
              "q and out must be 64-byte aligned");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(kv_cache.data_ptr()) % 16 == 0,
              "kv_cache must be 16-byte aligned");
  if (s_q == 0 || num_reqs == 0)
    return {out, lse};

  const int tile_tokens = h_q <= kBM ? static_cast<int>(kBM / h_q) : 1;
  const int head_tiles = h_q <= kBM ? 1 : static_cast<int>(h_q / kBM);
  // Requests are tiled separately, so this bounds the tile count.
  const int64_t num_wg =
      (s_q + num_reqs * (tile_tokens - 1)) / tile_tokens * head_tiles;
  TORCH_CHECK(num_wg <= std::numeric_limits<int>::max() &&
                  s_q * h_q <= std::numeric_limits<int>::max(),
              "too many query rows");

  auto &queue = c10::xpu::getCurrentXPUStream().queue();
  const sycl::nd_range<3> range(
      {1, 1, static_cast<size_t>(num_wg) * kNumSg * kSG}, {1, 1, kNumSg * kSG});
  auto launch = [&](auto has_sink) {
    constexpr bool HAS_SINK = decltype(has_sink)::value;
    MlaWindowPrefillKernel<HAS_SINK> kernel{
        static_cast<const bfloat16_t *>(q.data_ptr()),
        static_cast<const uint8_t *>(kv_cache.data_ptr()),
        block_table.data_ptr<int>(),
        cu_seqlens_q.data_ptr<int>(),
        seq_lens.data_ptr<int>(),
        HAS_SINK ? attn_sink->data_ptr<float>() : nullptr,
        static_cast<bfloat16_t *>(out.data_ptr()),
        lse.data_ptr<float>(),
        kv_cache.stride(0),
        block_table.stride(0),
        static_cast<int>(num_blocks),
        block_shift,
        static_cast<int>(num_reqs),
        static_cast<int>(h_q),
        static_cast<int>(window),
        tile_tokens,
        head_tiles,
        static_cast<float>(sm_scale * M_LOG2E)};
    deepklox::nd_launch(queue, range, kernel);
  };
  if (attn_sink.has_value()) {
    launch(std::true_type{});
  } else {
    launch(std::false_type{});
  }
  return {out, lse};
}

} // namespace FLASH_NAMESPACE
