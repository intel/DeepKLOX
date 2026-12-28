/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 *ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 *LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 *CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 *SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 *INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 *CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 *ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
// The D store of the MoE greedy mainloop:
//   moe_store_tile               reorder the accumulator into the store fragment, 2D store
//   moe_store_gate_up_mx         gate/up: MXFP8 / MXFP4 quantized D and its padded scale surface
//   MoeDeferredStore             park the accumulator; the next tile of the kind stores it
//   moe_last_ktile_bf16_inplace  mxfp4 / mxfp8: the last K-tile writes bf16 in place and stores D
//   moe_add_bias                 the optional epilogue bias (moe_bias.hpp), added in fp32
//                                before the store
// (The INT4 x INT8 rescale before moe_store_tile is Int4Int8Mma::rescale.)
#pragma once

#include <type_traits>
#include <utility>

#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>
#include <cute/arch/quantize_xe.hpp>
#include <cute/arch/xe_util.hpp>

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_activation.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_bias.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_block_2d_payload.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_mx_quant.hpp"
#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/moe_scale_layout.hpp"
#include "megamoe/megamoe_helpers.hpp"   // dnscl_bf16x8_to_e2m1

namespace deepklox::moe::kernel {

using namespace cute;

// The TV layouts a reorder between two subgroup fragments works on, and its src -> dst map.
template <class SrcTensor, class DstTensor>
struct MoeReorderLayouts {
  using SL = decltype(cute::detail::subbyte_sg_tv_swizzle<typename SrcTensor::element_type>(
      project_strides(cute::declval<SrcTensor>().tv_layout())));
  using DL = decltype(cute::detail::subbyte_sg_tv_swizzle<typename DstTensor::element_type>(
      project_strides(cute::declval<DstTensor>().tv_layout())));
  using RL = decltype(coalesce(composition(right_inverse(DL{}), SL{})));   // src idx -> dst idx
};

// True when two subgroup fragments hold the tile in the same (thread, value) order.
template <class SrcTensor, class DstTensor>
CUTE_HOST_DEVICE constexpr bool moe_same_order() {
  using L = MoeReorderLayouts<SrcTensor, DstTensor>;
  using RL = typename L::RL;
  if constexpr (!is_static_v<RL> || decltype(rank(RL{}))::value != 1) {
    return false;
  } else {
    return is_constant_v<1, decltype(stride<0>(RL{}))> &&
           decltype(size(RL{}))::value == decltype(size(typename L::SL{}))::value;
  }
}

// True for an fp32 -> bf16 reorder that runs as the unit-stride (UU) Xe reorder atom.
template <class SrcTensor, class DstTensor>
CUTE_HOST_DEVICE constexpr bool moe_unit_bf16_reorder() {
  using SType = typename SrcTensor::element_type;
  using DType = typename DstTensor::element_type;
  using RL = typename MoeReorderLayouts<SrcTensor, DstTensor>::RL;
  if constexpr (!std::is_same_v<SType, float> || !std::is_same_v<DType, bfloat16_t> ||
                !is_static_v<RL>) {
    return false;
  } else {
    return cute::classify_xe_reorder<32 / sizeof_bits_v<SType>, 32 / sizeof_bits_v<DType>, RL>() ==
           cute::ReorderKind::UU;
  }
}

// fp32 accumulator -> D: reorder into the store fragment, then the 2D store. The UU bf16 reorder
// rounds by adding half an ulp and truncating, as plain reorder() does on older sycl-tla; newer
// sycl-tla's round-to-nearest-even default is slower in this store. Pins without rounding-style
// reorders, and every other reorder, take plain reorder().
template <class TiledCopyD, class Accumulator, class StoreFragment, class GTensor>
CUTE_DEVICE void moe_store_tile(TiledCopyD const &tiled_copy_d, Accumulator const &acc,
                                StoreFragment &tCrD_final, GTensor &tCgD) {
  constexpr auto kHalfUlp = cutlass::FloatRoundStyle::round_half_ulp_truncate_unguarded;
  if constexpr (moe_unit_bf16_reorder<Accumulator, StoreFragment>() &&
                requires { cute::reorder<kHalfUlp>(acc, tCrD_final); }) {
    cute::reorder<kHalfUlp>(acc, tCrD_final);
  } else {
    reorder(acc, tCrD_final);
  }
  copy(tiled_copy_d, tCrD_final, tCgD);
}

// Activation of the compact (8, M, 2N) gate/up accumulator's atom gate (m + 2n * kAccM) and its
// up atom (gate + kAccM).
template <class Activation, class Accumulator>
CUTE_DEVICE MoeAccumulatorAtom moe_gate_up_atom(Accumulator const &acc, int gate) {
  constexpr int kAtomValues = 8;
  constexpr int kAccM = decltype(size<1>(acc.shape()))::value;
  MoeAccumulatorAtom gate_values, up_values;
  CUTE_UNROLL
  for (int v = 0; v < kAtomValues; ++v) {
    gate_values[v] = acc(gate * kAtomValues + v);
    up_values[v] = acc((gate + kAccM) * kAtomValues + v);
  }
  return Activation{}(gate_values, up_values);
}

// Gate/up: stored atom (m, n) = activation(acc atom (m, 2n), acc atom (m, 2n + 1)) of the compact
// (8, M, 2N) accumulator, converted into the bf16 store fragment (its order at half N), then the
// 2D store.
template <class Activation, class TiledCopyD, class Accumulator, class StoreFragment, class GTensor>
CUTE_DEVICE void moe_store_gate_up_tile(TiledCopyD const &tiled_copy_d, Accumulator const &acc,
                                        StoreFragment &tCrD_final, GTensor &tCgD) {
  constexpr int kAtomValues = 8;
  constexpr int kAtoms = decltype(size(tCrD_final.shape()))::value / kAtomValues;
  constexpr int kAccM = decltype(size<1>(acc.shape()))::value;
  static_assert(decltype(size(acc.shape()))::value == 2 * kAtoms * kAtomValues &&
                    decltype(size<0>(acc.shape()))::value == kAtomValues &&
                    cute::is_same_v<decltype(coalesce(acc.layout())),
                                    decltype(coalesce(make_layout(acc.shape())))>,
                "moe_store_gate_up_tile: a compact (8, M, 2N) accumulator, 2x the store fragment");
  CUTE_UNROLL
  for (int output = 0; output < kAtoms; ++output) {   // stored atom m + n * kAccM
    const MoeAccumulatorAtom out = moe_gate_up_atom<Activation>(acc, output + output / kAccM * kAccM);
    CUTE_UNROLL
    for (int v = 0; v < kAtomValues; ++v) {
      tCrD_final(output * kAtomValues + v) = static_cast<bfloat16_t>(out[v]);
    }
  }
  copy(tiled_copy_d, tCrD_final, tCgD);
}

// ---------------------------------------------------------------------------
// Gate/up quantized output (moe_gemm out_scale): D = activation(gate, up), rounded to bf16, then
// MX quantized per kMxGroup columns of a row: e4m3 bytes [rows, I] or packed e2m1 [rows, I / 2]
// (low nibble the even column), and the e8m0 scales written into gemm2's padded A-scale
// surface (moe_a_scale_desc). The format is A's: e4m3 A (MXFP8, W4A8) -> MXFP8, e2m1 -> MXFP4.

// The launch's quantized output (a MoeSiluMxQuantActivation kernel).
struct MoeGateUpQuantArgs {
  uint8_t *q = nullptr;            // row 0 of the grouped output
  uint8_t *scales = nullptr;       // the padded e8m0 surface
  const int32_t *desc = nullptr;   // int32 [2, E + 1]: row starts, scale block starts
  bool ocp = false;                // MXFP4: OCP floor scale exponent
};

// Rows row0 .. row0 + 7 (those < rows) of byte columns x .. x + 15 of a row-major uint8 surface,
// held per lane as byte column x + lane: row v in byte v % 4 of lo (v < 4) / hi. block_2d: one
// 8 x 16 block store through payload (a 2D payload over the surface): its registers are row-major (lane l word k =
// row 4 k + l / 4, columns 4 (l % 4) ..), gathered by 8 shuffles. Otherwise byte stores.
CUTE_DEVICE void moe_store_u8_rows(bool block_2d, int *payload, uint8_t *q, int64_t pitch, int rows, int x,
                                   int row0, uint32_t lo, uint32_t hi, int lane) {
  if (block_2d) {
#ifdef __SYCL_DEVICE_ONLY__
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int shift = 8 * (lane / 4);
    uint32_t block[2];
    CUTE_UNROLL
    for (int k = 0; k < 2; ++k) {
      uint32_t w = 0;
      CUTE_UNROLL
      for (int b = 0; b < 4; ++b) {
        w |= ((sycl::select_from_group(sg, k == 0 ? lo : hi, 4 * (lane % 4) + b) >> shift) & 0xFFu) << (8 * b);
      }
      block[k] = w;
    }
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockX(payload, x);
    __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, row0);
    XE_STORE_2D<8, 8, 16>::copy(payload, block);
#endif
  } else {
    CUTE_UNROLL
    for (int v = 0; v < 8; ++v) {
      if (row0 + v < rows) q[(row0 + v) * pitch + x + lane] = uint8_t(((v < 4 ? lo : hi) >> (8 * (v % 4))) & 0xFFu);
    }
  }
}

// One expert's view of MoeGateUpQuantArgs.
struct MoeGateUpQuant {
  uint8_t *q = nullptr;        // the expert's first output row
  uint8_t *scales = nullptr;   // the expert's scale block
  int32_t block_elems = 0;     // to the next expert's block start
  float *stage = nullptr;      // SLM, BLK_M x BLK_N floats: moe_store_gate_up_mx_staged only
  bool ocp = false;            // MoeGateUpQuantArgs::ocp

  // Points q and scales at the expert's rows (from row_offset) and scale block; output_n is the
  // gate/up output width (N / 2).
  template <class ElementA>
  CUTE_DEVICE void select_expert(MoeGateUpQuantArgs const &args, int32_t num_experts, int32_t expert,
                                 int64_t row_offset, int32_t output_n) {
    const int32_t *block = args.desc + num_experts + 1 + expert;
    ocp = args.ocp;
    q = args.q + row_offset * (cute::is_same_v<ElementA, cutlass::float_e2m1_t> ? output_n / 2 : output_n);
    scales = args.scales + block[0];
    block_elems = block[1] - block[0];
  }
};

// The expert's last row is in this tile: zero the padding of the tile's groups, and (last N
// tile) the block's tail.
template <class Tile>
CUTE_DEVICE void moe_zero_gate_up_mx_padding(MoeGateUpQuant const &quant, int rows, int cols, int m_off,
                                             int wg_n, int local_id) {
  constexpr int kThreads = Tile::SG_NUMS_M * Tile::SG_NUMS_N * intel::_SGSize::value;
  if (rows - 1 < m_off + Tile::BLK_M) {
    const int ld = ScaleABlock::rows(rows);
    const int groups = cols / kMxGroup;
    const int first = wg_n * (Tile::BLK_N / 2) / kMxGroup;
    const int tile_groups = cute::min(Tile::BLK_N / 2 / kMxGroup, groups - first);
    const int64_t offset = int64_t(first) * ld;
    zero_scale_a_padding(quant.scales + offset, rows,
                         first + tile_groups == groups ? quant.block_elems - offset : 0, tile_groups, local_id,
                         kThreads);
  }
}

// acc: the compact (8, M, 2N) gate/up accumulator (overwritten); tCcO: the output TiledMMA's
// partition_C of the tile's D coordinates (expert-local row, column); rows / cols: D's extent
// (cols % kMxGroup == 0). Each subgroup holds whole groups (SG_N / 2 a multiple of kMxGroup).
// The tile holding the expert's last row zeroes its groups' padding rows, and the last N tile
// the block's tail. kOcp: the MXFP4 OCP scale rule (MoeGateUpQuant::ocp, chosen once per tile).
template <class QElem, class Activation, class Tile, bool kOcp, class Accumulator, class CoordTensor>
CUTE_DEVICE void moe_store_gate_up_mx(Accumulator &acc, CoordTensor const &tCcO,
                                      MoeGateUpQuant const &quant, int rows, int cols, int m_off,
                                      int wg_n, int local_id) {
  constexpr int kAtomValues = 8;
  constexpr int kAccM = decltype(size<1>(acc.shape()))::value;
  constexpr int kAtomsN = decltype(size<2>(tCcO.shape()))::value;   // 16-column output blocks
  constexpr bool kFp4 = cute::is_same_v<QElem, cutlass::float_e2m1_t>;
  static_assert(decltype(size<1>(tCcO.shape()))::value == kAccM &&
                    decltype(size(acc.shape()))::value == 2 * kAccM * kAtomsN * kAtomValues,
                "moe_store_gate_up_mx: (8, M, 2N) accumulator, (8, M, N) output");
  static_assert(cute::is_same_v<QElem, cutlass::float_e4m3_t> || kFp4, "moe_store_gate_up_mx: e4m3 or e2m1 A");
  static_assert(kAtomsN % 2 == 0, "moe_store_gate_up_mx: whole kMxGroup columns per subgroup (SG_8x4 at 256 wide)");
  auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
  const int lane = int(sg.get_local_linear_id());
  const int ld = ScaleABlock::rows(rows);
  const int64_t q_pitch = kFp4 ? cols / 2 : cols;
  // 2D block stores need a 64 B aligned base and pitch; otherwise byte stores. The payload is
  // created unconditionally: the store's asm needs it to come from one create call.
  const bool block_2d = (reinterpret_cast<uintptr_t>(quant.q) | uintptr_t(q_pitch)) % 64 == 0;
  int *payload = nullptr;
#ifdef __SYCL_DEVICE_ONLY__
  payload = moe_block_2d_payload(quant.q, int(q_pitch), rows, int(q_pitch), /*block_width=*/16,
                                 /*block_height=*/8);
#endif

  // activation -> bf16, over the gate atoms
  CUTE_UNROLL
  for (int m = 0; m < kAccM; ++m) {
    CUTE_UNROLL
    for (int n = 0; n < kAtomsN; ++n) {
      const int gate = m + 2 * n * kAccM;
      const MoeAccumulatorAtom out = moe_gate_up_atom<Activation>(acc, gate);
      CUTE_UNROLL
      for (int v = 0; v < kAtomValues; ++v) {
        acc(gate * kAtomValues + v) = float(static_cast<bfloat16_t>(out[v]));
      }
    }
  }
  auto value = [&](int m, int n, int v) -> float & { return acc((m + 2 * n * kAccM) * kAtomValues + v); };

  // Per (m, group): the 8 rows' |value| max, reduce-scattered (lanes 2 r, 2 r + 1 end with row r's),
  // its scale, then the 2 x 16 columns quantized and stored as one 16 x 8 byte block.
  static_assert(intel::_SGSize::value == 2 * kAtomValues, "moe_store_gate_up_mx: SIMD16");
  constexpr int kGroupsN = kAtomsN / 2;
  CUTE_UNROLL
  for (int m = 0; m < kAccM; ++m) {
    const int row0 = int(get<0>(tCcO(0, m, 0)));
    CUTE_UNROLL
    for (int j = 0; j < kGroupsN; ++j) {
      const int n0 = 2 * j;
      const int col0 = sycl::select_from_group(sg, int(get<1>(tCcO(0, m, n0))), 0);   // group start
      if (col0 >= cols) continue;
      MoeAccumulatorAtom a;   // a vector: the lane-dependent picks below index it in registers
      CUTE_UNROLL
      for (int v = 0; v < kAtomValues; ++v) {
        a[v] = sycl::fmax(sycl::fabs(value(m, n0, v)), sycl::fabs(value(m, n0 + 1, v)));
      }
      CUTE_UNROLL
      for (int w = kAtomValues / 2; w >= 1; w /= 2) {   // keep half the rows, take lane ^ 2 w's max of them
        const bool upper = (lane & (2 * w)) != 0;
        CUTE_UNROLL
        for (int k = 0; k < w; ++k) {
          const float send = upper ? a[k] : a[k + w];
          a[k] = sycl::fmax(upper ? a[k + w] : a[k], sycl::permute_group_by_xor(sg, send, 2 * w));
        }
      }
      const float row_max = sycl::fmax(a[0], sycl::permute_group_by_xor(sg, a[0], 1));
      const uint8_t e8m0 = kFp4 ? mxfp4_scale_e8m0(row_max, kOcp) : mxfp8_scale_e8m0(row_max);
      if (lane % 2 == 0 && row0 + lane / 2 < rows) {
        quant.scales[int64_t(col0 / kMxGroup) * ld + row0 + lane / 2] = e8m0;
      }
      const float lane_inv = mxfp8_inverse_scale(e8m0);
      float inv[kAtomValues];
      CUTE_UNROLL
      for (int v = 0; v < kAtomValues; ++v) inv[v] = sycl::select_from_group(sg, lane_inv, 2 * v);

      if constexpr (kFp4) {
        // value * inv is exact in bf16, |.| <= 6 (OCP: clamped). Lane pair (2 p, 2 p + 1) packs columns 2 p, 2 p + 1:
        // the even lane rows 0 .. 3, the odd lane rows 4 .. 7, one byte per row.
        const bool odd = lane % 2 != 0;
        uint32_t packed[2];
        CUTE_UNROLL
        for (int h = 0; h < 2; ++h) {
          intel::vector_t<uint32_t, kAtomValues> own;   // a vector, as a above
          CUTE_UNROLL
          for (int v = 0; v < kAtomValues; ++v) {
            own[v] = sycl::bit_cast<uint32_t>(mxfp4_scaled(value(m, n0 + h, v), inv[v], kOcp)) >> 16;
          }
          uint32_t theirs[2];   // the partner's rows of this lane's half, two per word
          CUTE_UNROLL
          for (int k = 0; k < 2; ++k) {
            const uint32_t send = odd ? (own[2 * k] | own[2 * k + 1] << 16) : (own[4 + 2 * k] | own[5 + 2 * k] << 16);
            theirs[k] = sycl::permute_group_by_xor(sg, send, 1);
          }
          uint32_t pair[4];   // row k of the half: even column | odd column << 16
          CUTE_UNROLL
          for (int k = 0; k < 4; ++k) {
            const uint32_t mine = odd ? own[4 + k] : own[k];
            const uint32_t other = (theirs[k / 2] >> (16 * (k % 2))) & 0xFFFFu;
            pair[k] = odd ? (other | mine << 16) : (mine | other << 16);
          }
          packed[h] = megamoe::mxfp4::dnscl_bf16x8_to_e2m1(pair[0], pair[1], pair[2], pair[3]);
        }
        // byte column lane: half lane / 8, lanes 2 (lane % 8) (rows 0 .. 3) and + 1 (rows 4 .. 7)
        const int src = 2 * (lane % 8);
        const uint32_t lo0 = sycl::select_from_group(sg, packed[0], src);
        const uint32_t lo1 = sycl::select_from_group(sg, packed[1], src);
        const uint32_t hi0 = sycl::select_from_group(sg, packed[0], src + 1);
        const uint32_t hi1 = sycl::select_from_group(sg, packed[1], src + 1);
        moe_store_u8_rows(block_2d, payload, quant.q, q_pitch, rows, col0 / 2, row0, lane < 8 ? lo0 : lo1,
                          lane < 8 ? hi0 : hi1, lane);
      } else {
        CUTE_UNROLL
        for (int h = 0; h < 2; ++h) {
          uint32_t word[2];   // rows 4 k .. 4 k + 3 of column col0 + 16 h + lane, one byte each
          CUTE_UNROLL
          for (int k = 0; k < 2; ++k) {
            const intel::float4 x{value(m, n0 + h, 4 * k), value(m, n0 + h, 4 * k + 1),
                                  value(m, n0 + h, 4 * k + 2), value(m, n0 + h, 4 * k + 3)};
            const intel::float4 s{inv[4 * k], inv[4 * k + 1], inv[4 * k + 2], inv[4 * k + 3]};
            intel::uchar4 q;
            Xe_Quantize_Optimized<float, cutlass::float_e4m3_t>::quantize(&x, &q, s);
            word[k] = uint32_t(q[0]) | uint32_t(q[1]) << 8 | uint32_t(q[2]) << 16 | uint32_t(q[3]) << 24;
          }
          moe_store_u8_rows(block_2d, payload, quant.q, q_pitch, rows, col0 + 16 * h, row0, word[0], word[1], lane);
        }
      }
    }
  }

  moe_zero_gate_up_mx_padding<Tile>(quant, rows, cols, m_off, wg_n, local_id);
}

// moe_store_gate_up_mx for subgroups narrower than one MX group's gate and up columns (SG_N < 64):
// the tile goes through quant.stage, then each subgroup quantizes whole (row, group) pairs, two
// columns a lane. acc / tCcD: the accumulator and its partition_C coordinates (row, GEMM column).
template <class QElem, class Activation, class Tile, bool kOcp, class Accumulator, class CoordTensor>
CUTE_DEVICE void moe_store_gate_up_mx_staged(Accumulator const &acc, CoordTensor const &tCcD,
                                             MoeGateUpQuant const &quant, int rows, int cols, int m_off,
                                             int wg_n, int local_id) {
  constexpr bool kFp4 = cute::is_same_v<QElem, cutlass::float_e2m1_t>;
  constexpr int kSubgroups = Tile::SG_NUMS_M * Tile::SG_NUMS_N;
  constexpr int kGroups = Tile::BLK_N / 2 / kMxGroup;
  static_assert(cute::is_same_v<QElem, cutlass::float_e4m3_t> || kFp4, "moe_store_gate_up_mx_staged: e4m3 or e2m1 A");
  static_assert(intel::_SGSize::value * 2 == kMxGroup, "moe_store_gate_up_mx_staged: SIMD16, two columns a lane");
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  auto sg = item.get_sub_group();
  const int lane = int(sg.get_local_linear_id());
  const int sg_id = int(sg.get_group_linear_id());
  const int ld = ScaleABlock::rows(rows);
  const int64_t q_pitch = kFp4 ? cols / 2 : cols;

  sycl::group_barrier(item.get_group());   // the previous tile's reads of the stage
  constexpr int kAccValues = decltype(cute::size(acc.shape()))::value;
  CUTE_UNROLL
  for (int i = 0; i < kAccValues; ++i) {
    const int r = int(get<0>(tCcD(i))) - m_off;
    const int c = int(get<1>(tCcD(i))) - wg_n * Tile::BLK_N;
    quant.stage[r * Tile::BLK_N + c] = acc(i);
  }
  sycl::group_barrier(item.get_group());

  const int row_end = cute::min(Tile::BLK_M, rows - m_off);
  for (int unit = sg_id; unit < row_end * kGroups; unit += kSubgroups) {
    const int r = unit / kGroups;
    const int g = unit % kGroups;
    const int col0 = wg_n * (Tile::BLK_N / 2) + g * kMxGroup;   // the group's first output column
    if (col0 >= cols) continue;
    // Output column o of the tile is GEMM column 32 (o / 16) + o % 16 (gate), + 16 (up).
    MoeAccumulatorAtom gate{}, up{};
    CUTE_UNROLL
    for (int h = 0; h < 2; ++h) {
      const int o = g * kMxGroup + 2 * lane + h;
      const int c = 32 * (o / 16) + o % 16;
      gate[h] = quant.stage[r * Tile::BLK_N + c];
      up[h] = quant.stage[r * Tile::BLK_N + c + 16];
    }
    const MoeAccumulatorAtom out = Activation{}(gate, up);
    const float v0 = float(static_cast<bfloat16_t>(out[0]));
    const float v1 = float(static_cast<bfloat16_t>(out[1]));
    const float amax = sycl::reduce_over_group(sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)), sycl::maximum<float>());
    const uint8_t e8m0 = kFp4 ? mxfp4_scale_e8m0(amax, kOcp) : mxfp8_scale_e8m0(amax);
    const int row = m_off + r;
    if (lane == 0) {
      quant.scales[int64_t(col0 / kMxGroup) * ld + row] = e8m0;
    }
    const float inv = mxfp8_inverse_scale(e8m0);
    uint8_t *q = quant.q + int64_t(row) * q_pitch;
    if constexpr (kFp4) {
      // value * inv is exact in bf16; the even column in the low nibble.
      const uint32_t pair = (sycl::bit_cast<uint32_t>(mxfp4_scaled(v0, inv, kOcp)) >> 16) |
                            (sycl::bit_cast<uint32_t>(mxfp4_scaled(v1, inv, kOcp)) & 0xFFFF0000u);
      q[col0 / 2 + lane] = uint8_t(megamoe::mxfp4::dnscl_bf16x8_to_e2m1(pair, 0u, 0u, 0u) & 0xFFu);
    } else {
      const intel::float4 x{v0, v1, 0.f, 0.f};
      const intel::float4 s{inv, inv, inv, inv};
      intel::uchar4 b;
      Xe_Quantize_Optimized<float, cutlass::float_e4m3_t>::quantize(&x, &b, s);
      *reinterpret_cast<uint16_t *>(q + col0 + 2 * lane) = uint16_t(b[0]) | uint16_t(b[1]) << 8;
    }
  }
  moe_zero_gate_up_mx_padding<Tile>(quant, rows, cols, m_off, wg_n, local_id);
}

// Multiply the accumulator by one scalar: a narrow B's dequantize_b bit placement undone, or an
// fp32 tensor scale.
template <class Accumulator>
CUTE_DEVICE void moe_scale_accumulator(Accumulator &acc, float scale) {
  CUTE_UNROLL
  for (int i = 0; i < decltype(size(acc.shape()))::value; ++i) acc(i) *= scale;
}

// ---------------------------------------------------------------------------
// Epilogue bias: D = A B + bias[n] in fp32, before the output rounding (sglang's
// fused_experts bias), added after the K loop.

// The bias of each of a lane's AccN accumulator N blocks, in fp32. Block i2 is 16 consecutive
// columns, lane l on column get<1>(tCcD(0, 0, i2)) = x + l (the DPAS C layout). Columns past N
// read as zero; their stores are predicated off. The type and the read are runtime branches
// (one kernel per bias kernel, not one per type):
// - block_2d: a CuTe block 2D copy of the 1 x 16 tile at column x of the expert's (1, N)
//   row (one value per lane, no per-lane gather).
// - otherwise each lane loads its own column.
template <class T, int AccN, class CoordTensor>
CUTE_DEVICE void moe_bias_columns_of(CoordTensor const &tCcD, MoeBias const &bias, int N,
                                     float (&b)[AccN]) {
  T const *row = static_cast<T const *>(bias.data);
  if (bias.block_2d) {
    Tensor mB = make_tensor(make_gmem_ptr(row), make_layout(make_shape(_1{}, N), make_stride(N, _1{})));
    auto copy_b = make_block_2d_copy(XE_LOAD_2D<sizeof_bits_v<T>, 1, 16>{}, mB);
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    auto thr_b = copy_b.get_slice(int(sg.get_local_linear_id()));
    Tensor cB = make_identity_tensor(mB.shape());
    CUTE_UNROLL
    for (int i2 = 0; i2 < AccN; ++i2) {
      const int x = sycl::select_from_group(sg, int(get<1>(tCcD(0, 0, i2))), 0);
      Tensor gB = local_tile(domain_offset(make_coord(_0{}, x), cB), Shape<_1, _16>{},
                             make_coord(_0{}, _0{}));
      Tensor tBrB = thr_b.partition_sg_fragment_D(gB);
      copy(copy_b, thr_b.partition_S(gB), tBrB);
      b[i2] = float(tBrB(0));
    }
    return;
  }
  CUTE_UNROLL
  for (int i2 = 0; i2 < AccN; ++i2) {
    const int n = int(get<1>(tCcD(0, 0, i2)));
    b[i2] = n < N ? float(row[n]) : 0.f;
  }
}

template <int AccN, class CoordTensor>
CUTE_DEVICE void moe_bias_columns(CoordTensor const &tCcD, MoeBias const &bias, int N,
                                  float (&b)[AccN]) {
#ifdef __SYCL_DEVICE_ONLY__
  if (bias.type == MoeBiasType::Bf16) {
    moe_bias_columns_of<cutlass::bfloat16_t>(tCcD, bias, N, b);
  } else if (bias.type == MoeBiasType::Fp16) {
    moe_bias_columns_of<cutlass::half_t>(tCcD, bias, N, b);
  } else {
    moe_bias_columns_of<float>(tCcD, bias, N, b);
  }
#endif
}

// acc = acc * scale + each value's N-block bias, on an fp32 (V, M, N) accumulator, in one flat
// acc(i) pass.
template <class AccTensor, class CoordTensor>
CUTE_DEVICE void moe_add_bias(AccTensor &acc, CoordTensor const &tCcD, MoeBias const &bias,
                              int N, float scale = 1.f) {
  constexpr int acc_n = decltype(size<2>(acc.shape()))::value;
  float b[acc_n];
  moe_bias_columns<acc_n>(tCcD, bias, N, b);
  CUTE_UNROLL
  for (int i = 0; i < decltype(size(acc.shape()))::value; ++i)
    acc(i) = acc(i) * scale + b[get<2>(idx2crd(i, product_each(acc.shape())))];
}

// ---------------------------------------------------------------------------
// Store atoms in row-major issue order (consecutive stores complete each 64-byte line),
// kSlots at a time through kSlots prepared block-2D payloads; between groups each payload
// moves by the static (dx, dy) from the atom it stored to the one it stores next.

// Static (row, col) offset of store atom A from atom 0 in a (V, atoms) coordinate layout.
template <int A, class GLayout>
CUTE_HOST_DEVICE constexpr auto moe_atom_offset() {
  return make_arithmetic_tuple(_0{}, _0{}) + GLayout{}(_0{}, Int<A>{});
}

template <int N>
struct MoeStoreOrder {
  int atom[N];   // issue slot -> atom
  int row[N];    // atom -> row offset from atom 0
  int col[N];    // atom -> column offset from atom 0
};

template <class GLayout, int XMode, int YMode, int... As>
CUTE_HOST_DEVICE constexpr MoeStoreOrder<int(sizeof...(As))>
moe_store_order(cute::int_sequence<As...>) {
  constexpr int N = int(sizeof...(As));
  MoeStoreOrder<N> o{{As...},
                     {int(get<YMode>(moe_atom_offset<As, GLayout>()))...},
                     {int(get<XMode>(moe_atom_offset<As, GLayout>()))...}};
  // row-major: by row offset, then column offset (insertion sort)
  for (int i = 1; i < N; ++i) {
    for (int j = i; j > 0; --j) {
      const int a = o.atom[j - 1], b = o.atom[j];
      if (!(o.row[b] < o.row[a] || (o.row[b] == o.row[a] && o.col[b] < o.col[a]))) {
        break;
      }
      o.atom[j - 1] = b;
      o.atom[j] = a;
    }
  }
  return o;
}

// The first atoms in store order (slots Js...), as the int_sequence prepare_payloads takes.
template <class GLayout, int XMode, int YMode, int NAtoms, int... Js>
CUTE_HOST_DEVICE constexpr auto moe_ring_atoms(cute::int_sequence<Js...>) {
  constexpr auto o = moe_store_order<GLayout, XMode, YMode>(cute::make_int_sequence<NAtoms>{});
  return cute::int_sequence<o.atom[Js]...>{};
}

// A static (dx, dy) as a rank-2 coordinate delta for Xe2DPreparedPayloads::advance.
template <int XMode, int YMode, int DX, int DY>
CUTE_HOST_DEVICE constexpr auto moe_xy_delta() {
  static_assert((XMode == 0 && YMode == 1) || (XMode == 1 && YMode == 0),
                "moe_xy_delta: expects a rank-2 store coordinate");
  if constexpr (XMode == 0) {
    return make_coord(Int<DX>{}, Int<DY>{});
  } else {
    return make_coord(Int<DY>{}, Int<DX>{});
  }
}

// A layout or partitioned tensor layout as (V, atoms): one store atom per column.
template <class Layout>
CUTE_HOST_DEVICE constexpr auto moe_atom_columns(Layout const &layout) {
  auto flat = flatten(layout);
  return group<1, decltype(rank(flat))::value>(flat);
}

template <int kSlots, class TiledCopyD, class FragmentAtoms, class GmemAtoms, class Prepared>
struct MoeStoreRing {
  static constexpr int kXMode = xe2d_copy_x_mode_v<TiledCopyD>;
  static constexpr int kYMode = xe2d_copy_y_mode_v<TiledCopyD>;
  static constexpr int kAtomValues = decltype(size<0>(FragmentAtoms{}))::value;
  static constexpr int kAtoms = decltype(size<1>(FragmentAtoms{}))::value;
  static constexpr int kGroups = ceil_div(kAtoms, kSlots);
  static_assert(kAtomValues == 8, "store ring: expects 8 bf16 values per lane per store atom");
  static_assert(decltype(size<1>(GmemAtoms{}))::value == kAtoms, "store ring: atom count");
  static_assert(is_static_v<FragmentAtoms> && is_static_v<GmemAtoms>,
                "store ring: store coordinates need a static layout");
  static constexpr auto kOrder = moe_store_order<GmemAtoms, kXMode, kYMode>(make_int_sequence<kAtoms>{});

  Prepared prepared;   // one payload per slot

  static constexpr int group_slots(int group) { return cute::min(kSlots, kAtoms - group * kSlots); }

  // The 8-value chunk of the store fragment that slot `slot` of group `group` stores.
  static constexpr int chunk(int group, int slot) {
    return FragmentAtoms{}(0, kOrder.atom[group * kSlots + slot]) / kAtomValues;
  }

  // Move each payload from its atom of group Group - 1 to its atom of group Group.
  template <int Group>
  CUTE_DEVICE void advance() {
    if constexpr (Group > 0) {
      constexpr int g = Group * kSlots;
      for_each(make_seq<group_slots(Group)>{}, [&](auto jj) {
        constexpr int j = decltype(jj)::value;
        constexpr int dy = kOrder.row[kOrder.atom[g + j]] - kOrder.row[kOrder.atom[g + j - kSlots]];
        constexpr int dx = kOrder.col[kOrder.atom[g + j]] - kOrder.col[kOrder.atom[g + j - kSlots]];
        prepared.template advance<j>(moe_xy_delta<kXMode, kYMode, dx, dy>());
      });
    }
  }
};

// `dst_proto` (the whole-tile store fragment) only supplies the atom layout; `tCgD` is
// thr_copy_d.partition_D(gD).
template <int kSlots, class TiledCopyD, class DstProto, class GTensor>
CUTE_DEVICE auto make_moe_store_ring(TiledCopyD const &tiled_copy_d, DstProto const &dst_proto,
                                     GTensor &tCgD) {
  auto fragment_atoms = moe_atom_columns(dst_proto.layout());
  auto gmem_atoms = make_tensor(tCgD.data(), moe_atom_columns(tCgD.layout()));
  using FragmentAtoms = decltype(fragment_atoms);
  using GmemAtoms = decltype(gmem_atoms.layout());
  constexpr int kAtoms = decltype(size<1>(FragmentAtoms{}))::value;
  auto prepared = prepare_payloads(
      tiled_copy_d, gmem_atoms,
      moe_ring_atoms<GmemAtoms, xe2d_copy_x_mode_v<TiledCopyD>, xe2d_copy_y_mode_v<TiledCopyD>, kAtoms>(
          make_int_sequence<cute::min(kSlots, kAtoms)>{}));
  return MoeStoreRing<kSlots, TiledCopyD, FragmentAtoms, GmemAtoms, decltype(prepared)>{prepared};
}

// ---------------------------------------------------------------------------
// Deferred D store: a deferring tile (the full-M tile of the Normal kernel) does not store
// D at its end. Its fp32 accumulator stays parked in the kernel's shared accumulator
// storage and the next deferring tile stores it as it starts, so the persistent loop's
// per-tile decode runs while the last DPAS chain drains instead of after the epilogue. The
// kernel flushes the parked tile before a tile of any other kind and after its last tile.
// The store goes through a ring of kMoeDeferRing bf16 buffers: a group is converted before
// any of it is stored, so the payloads stay distinct and the stores issue back to back.
inline constexpr int kMoeDeferRing = 8;

// Every tile stores D at its own end.
struct MoeNoDefer {
  static constexpr bool kPeelFirstKTile = false;
};

// The tile whose fp32 accumulator is parked in the shared accumulator storage.
template <class DTensor>
struct MoePendingStore {
  bool valid = false;
  int m_off = 0;    // M-row origin of the parked tile
  int n_tile = 0;   // N tile index of the parked tile
  DTensor D;        // (M,N) output tensor of its expert
};

// Per-work-item fp32 accumulator element count of a TiledMMA's workgroup tile.
template <class TiledMMA>
CUTE_HOST_DEVICE constexpr int moe_acc_values() {
  using Tile = decltype(select<0, 1>(TiledMMA{}.tile_mnk()));
  return decltype(size(TiledMMA{}.get_slice(0).partition_fragment_C(
      make_identity_tensor(Tile{}))))::value;
}

template <class... TiledMMAs>
CUTE_HOST_DEVICE constexpr int moe_max_acc_values() {
  int values = 0;
  ((values = cute::max(values, moe_acc_values<TiledMMAs>())), ...);
  return values;
}

// fp32 accumulator -> bf16 -> gmem through a ring of NBuf 4-GRF bf16 buffers, NBuf store
// atoms at a time, so no whole-tile bf16 image is materialised. kScale multiplies each chunk
// by `scale` and kAddBias then adds its bias as it is converted (no separate pass over the
// accumulator): the 8 values of chunk c are block (c % M, c / M) of a compact (8, M, N)
// accumulator, one column, so their bias is bias_cols[c / M] (moe_bias_columns).
template <int NBuf, bool kAddBias = false, bool kScale = false, class TiledCopyD, class AccTensor,
          class DstProto, class GTensor>
CUTE_DEVICE void moe_store_acc_ring(TiledCopyD const &tiled_copy_d, AccTensor const &acc,
                                    DstProto const &dst_proto, GTensor &tCgD,
                                    float const *bias_cols = nullptr, float scale = 1.f) {
  using DstT = typename DstProto::element_type;
  auto ring = make_moe_store_ring<NBuf>(tiled_copy_d, dst_proto, tCgD);
  using Ring = decltype(ring);
  static_assert(decltype(size(acc.shape()))::value == Ring::kAtoms * Ring::kAtomValues,
                "moe_store_acc_ring: fragment sizes differ");
  constexpr int kAccM = decltype(size<1>(acc.shape()))::value;
  static_assert(!kAddBias || (decltype(size<0>(acc.shape()))::value == Ring::kAtomValues &&
                              cute::is_same_v<decltype(coalesce(acc.layout())),
                                              decltype(coalesce(make_layout(acc.shape())))>),
                "moe_store_acc_ring: the bias needs a compact (8, M, N) accumulator");
  using SrcVec = MoeAccumulatorAtom;
  static_assert(Ring::kAtomValues == 8, "moe_store_acc_ring: one atom is 8 fp32 values");
  using DstVec = intel::vector_t<uint16_t, 8>;
  auto rS = make_tensor(recast_ptr<SrcVec>(acc.data()), make_layout(Int<Ring::kAtoms>{}));
  auto buffers = make_tensor<DstT>(Shape<Int<Ring::kAtomValues>, Int<NBuf>>{});
  auto rR = recast<DstVec>(buffers);
  using Converter = cutlass::NumericConverter<cutlass::bfloat16_t, float,
                                              cutlass::FloatRoundStyle::round_to_nearest>;
  for_each(make_seq<Ring::kGroups>{}, [&](auto gi) {
    constexpr int g = decltype(gi)::value;
    CUTE_UNROLL
    for (int j = 0; j < Ring::group_slots(g); ++j) {
      if constexpr (kAddBias || kScale) {
        SrcVec v = rS(Ring::chunk(g, j));
        if constexpr (kScale) {
          v *= scale;
        }
        if constexpr (kAddBias) {
          v += bias_cols[Ring::chunk(g, j) / kAccM];
        }
        Converter::convert(v, rR(j));
      } else {
        Converter::convert(rS(Ring::chunk(g, j)), rR(j));
      }
    }
    ring.template advance<g>();
    for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      cute::copy(tiled_copy_d, ring.prepared, Int<j>{}, buffers(_, j));
    });
  });
}

// Convert and store the accumulator parked in `acc_store` for tile (m_off, wg_n) of `D`
// computed with `mma` (the deferring kind, whose accumulator layout the storage holds).
template <class GmemTiledCopyD, class TiledMMA, class AccStore, class DTensor>
CUTE_DEVICE void moe_store_parked(TiledMMA const &mma, AccStore &acc_store, DTensor &D,
                                  int m_off, int wg_n, int local_id) {
  auto wg_tile = mma.tile_mnk();
  Tensor cD = domain_offset(make_coord(m_off, 0), make_identity_tensor(D.shape()));
  Tensor gD = local_tile(cD, wg_tile, make_coord(_0{}, wg_n, 0), Step<_1, _1, X>{});
  auto thr_mma = mma.get_slice(local_id);
  auto tiled_copy_d = get_block_2d_copy_D<GmemTiledCopyD>(mma, D);
  auto thr_copy_d = tiled_copy_d.get_slice(local_id);
  auto acc_proto = thr_mma.partition_sg_fragment_C(gD);          // layout only
  auto tCrD = make_subgroup_tensor(make_tensor(acc_store.data(), acc_proto.layout()),
                                   acc_proto.tv_layout());
  auto dst_proto = thr_copy_d.partition_sg_fragment_S(gD);
  auto tCgD = thr_copy_d.partition_D(gD);
  if constexpr (cute::is_same_v<typename DTensor::element_type, bfloat16_t> &&
                moe_same_order<decltype(tCrD), decltype(dst_proto)>()) {
    moe_store_acc_ring<kMoeDeferRing>(tiled_copy_d, tCrD, dst_proto, tCgD);
  } else {
    moe_store_tile(tiled_copy_d, tCrD, dst_proto, tCgD);
  }
}

// Kernel-lifetime deferred-store state: one fp32 accumulator storage sized for the largest
// of TiledMMAs, which every tile of the kernel accumulates in, plus the parked tile.
// DeferStore is the host's MoeStorePolicy.
template <class DTensor, class DeferStore, class... TiledMMAs>
struct MoeDeferredStore {
  using Policy = DeferStore;
  static constexpr bool kPeelFirstKTile = DeferStore::peel_first_ktile;
  static constexpr int kAccumulatorValues = moe_max_acc_values<TiledMMAs...>();
  using Accumulator = decltype(make_tensor<float>(Int<kAccumulatorValues>{}));

  Accumulator accumulator{};
  MoePendingStore<DTensor> parked{};

  // This tile's accumulator: the shared storage in the tile's own layout.
  template <class ThrMma, class GDTensor>
  CUTE_DEVICE auto accumulator_for(ThrMma const &thr_mma, GDTensor &gD) {
    auto proto = thr_mma.partition_sg_fragment_C(gD);   // layout only
    static_assert(decltype(size(proto.shape()))::value <= kAccumulatorValues,
                  "MoeDeferredStore: shared accumulator smaller than this tile's");
    return make_subgroup_tensor(make_tensor(accumulator.data(), proto.layout()), proto.tv_layout());
  }

  template <class GmemTiledCopyD, class ParkedTiledMMA>
  CUTE_DEVICE void store_parked(ParkedTiledMMA const &parked_mma) {
    const int local_id =
        int(sycl::ext::oneapi::this_work_item::get_nd_item<3>().get_local_linear_id());
    moe_store_parked<GmemTiledCopyD>(parked_mma, accumulator, parked.D, parked.m_off, parked.n_tile,
                                     local_id);
  }

  CUTE_DEVICE void park(int m_off, int n_tile, DTensor const &D) {
    parked.valid = true;
    parked.m_off = m_off;
    parked.n_tile = n_tile;
    parked.D = D;
  }

  // Store the parked tile if one is pending.
  template <class GmemTiledCopyD, class ParkedTiledMMA>
  CUTE_DEVICE void flush(ParkedTiledMMA const &parked_mma) {
    if (parked.valid) {
      store_parked<GmemTiledCopyD>(parked_mma);
      parked.valid = false;
    }
  }
};

// The tile's fp32 accumulator: its own fragment, or the deferred store's shared storage.
template <class Store, class ThrMma, class GDTensor>
CUTE_DEVICE auto moe_make_accumulator(Store &store, ThrMma const &thr_mma, GDTensor &gD) {
  if constexpr (std::is_same_v<Store, MoeNoDefer>) {
    return thr_mma.partition_sg_fragment_C(gD);
  } else {
    return store.accumulator_for(thr_mma, gD);
  }
}

// ---------------------------------------------------------------------------
// MX (MXFP4 / MXFP8) last K-tile with the bf16 output in place. The final bdpas of each 8 x 16
// accumulator block writes its bf16 result over the first half of the block's fp32
// registers (the BDPAS atom's in_place<bf16>() variant), and D is block-2D stored from
// there (XE_STORE_2D with a 32-bit source block): no fp32 -> bf16 epilogue and no bf16
// store fragment.

// Accumulator block (m, n) holding each 8-value chunk of a (V, M, N) accumulator layout.
template <int Chunks>
struct MoeChunkBlocks {
  int m[Chunks];
  int n[Chunks];
};

template <class AccLayout>
CUTE_HOST_DEVICE constexpr auto moe_chunk_blocks() {
  constexpr int M = decltype(size<1>(AccLayout{}))::value;
  constexpr int N = decltype(size<2>(AccLayout{}))::value;
  MoeChunkBlocks<M * N> t{};
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < N; ++n) {
      const int c = AccLayout{}(0, m, n) / 8;
      t.m[c] = m;
      t.n[c] = n;
    }
  }
  return t;
}

// Software scheduling fence: the finalizer moves no instruction across it.
CUTE_DEVICE void moe_sched_fence() {
#ifdef __SYCL_DEVICE_ONLY__
  asm volatile("fence_sw\n");
#endif
}

// spins turns of an empty loop: a delay that keeps no register and touches no memory.
CUTE_DEVICE void moe_spin(int32_t spins) {
  for (int32_t spin = 0; spin < spins; ++spin) moe_sched_fence();
}

// The accumulator blocks run in D-store order, kGroup blocks at a time: inner K steps
// 0..KI-2 accumulate in fp32 and step KI-1 writes bf16 in place. Group g is stored once
// group g + kLag has issued its bdpas, so no store waits on the bdpas that produce it;
// software fences keep the finalizer from moving the stores into the bdpas chain.
// kMma == false only stores (no K-tile: `acc` is cleared, and zero fp32 bits read as bf16
// zeros). `acc` is (V, M, N); A / B are the (V, M, K) / (V, N, K) MX zip operands.
template <bool kMma, class TiledMma, class ATensor, class BTensor, class AccTensor,
          class TiledCopyD, class DstProto, class GTensor>
CUTE_DEVICE void moe_last_ktile_bf16_inplace(TiledMma const &mma, ATensor const &A,
                                             BTensor const &B, AccTensor &acc,
                                             TiledCopyD const &tiled_copy_d,
                                             DstProto const &dst_proto, GTensor &tCgD) {
  constexpr int kGroup = 4;
  constexpr int kLag = 1;
  using AccT = typename AccTensor::element_type;
  using DstT = typename DstProto::element_type;
  static_assert(cute::is_same_v<AccT, float> && cute::is_same_v<DstT, bfloat16_t>,
                "moe_last_ktile_bf16_inplace: fp32 accumulator and bf16 output only");
  static_assert(moe_same_order<AccTensor, DstProto>(),
                "moe_last_ktile_bf16_inplace: accumulator and store fragment orders differ");
  auto ring = make_moe_store_ring<kGroup>(tiled_copy_d, dst_proto, tCgD);
  using Ring = decltype(ring);
  using AccL = remove_cvref_t<decltype(acc.layout())>;
  static_assert(is_static_v<AccL>, "moe_last_ktile_bf16_inplace: static accumulator layout");
  static_assert(decltype(rank(acc.layout()))::value == 3 &&
                    decltype(size<0>(acc.layout()))::value == Ring::kAtomValues &&
                    decltype(size<1>(acc.layout()) * size<2>(acc.layout()))::value == Ring::kAtoms,
                "moe_last_ktile_bf16_inplace: one accumulator block per store atom");
  // The D store op of tiled_copy_d, reading the low half of an accumulator block.
  using StoreOp = xe_store_with_src_bits_t<typename xe2d_copy_base_t<TiledCopyD>::CopyOp,
                                           sizeof_bits_v<AccT>>;
  // The last K step: bf16 D written over the fp32 accumulator block it reads.
  using InPlaceMma = decltype(MMA_Atom<typename TiledMma::Atom::MMA_Op>{}
                                  .template in_place<DstT>());
  constexpr auto kBlk = moe_chunk_blocks<AccL>();
  auto store_group = [&](auto gi) {
    constexpr int g = decltype(gi)::value;
    ring.template advance<g>();
    for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
      constexpr int j = decltype(jj)::value;
      StoreOp::copy(ring.prepared.payloads[j],
                    raw_pointer_cast(acc.data()) + Ring::chunk(g, j) * Ring::kAtomValues);
    });
  };
  if constexpr (kMma) {
    constexpr int KI = decltype(size<2>(B))::value;
    auto mma_group = [&](auto gi) {
      constexpr int g = decltype(gi)::value;
      for_each(make_seq<Ring::group_slots(g)>{}, [&](auto jj) {
        constexpr int c = Ring::chunk(g, decltype(jj)::value);
        constexpr int m = kBlk.m[c];
        constexpr int n = kBlk.n[c];
        static_assert(AccL{}(0, m, n) == c * Ring::kAtomValues, "moe_last_ktile_bf16_inplace: chunk map");
        auto acc_mn = acc(_, m, n);
        CUTE_UNROLL
        for (int k = 0; k < KI - 1; ++k) {
          cute::gemm(mma, acc_mn, A(_, m, k), B(_, n, k), acc_mn);
        }
        cute::gemm(InPlaceMma{}, acc_mn, A(_, m, KI - 1), B(_, n, KI - 1), acc_mn);
      });
    };
    for_each(make_seq<Ring::kGroups + kLag>{}, [&](auto gi) {
      constexpr int g = decltype(gi)::value;
      if constexpr (g < Ring::kGroups) {
        mma_group(Int<g>{});
        moe_sched_fence();
      }
      if constexpr (g >= kLag) {
        store_group(Int<g - kLag>{});
        moe_sched_fence();
      }
    });
  } else {
    for_each(make_seq<Ring::kGroups>{}, [&](auto gi) { store_group(gi); });
  }
}

} // namespace deepklox::moe::kernel
