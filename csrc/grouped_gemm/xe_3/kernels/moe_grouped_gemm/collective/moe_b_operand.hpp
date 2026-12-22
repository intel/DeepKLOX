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
// Operand B of the MoE greedy mainloop: how one K-tile of B gets from gmem into the
// MMA B fragment. Five paths behind one interface (MoeBOperand):
//   unprepacked:            2D copy, then reorder into the MMA fragment
//   prepacked:              plain 2D loads straight into the MMA fragment
//   prepacked narrow:       prepacked loads in B's 4-bit type, then dequantize_b
//   unprepacked narrow:     mxfp4's copy and reorder (sibling TiledMMA), then dequantize_b
// "Narrow" is a 4-bit B under an 8-bit A (W4A8, INT4 x INT8): dequantize_b widens it
// to A's type and the store multiplies the accumulator by kAccumulatorScale.
#pragma once

#include <type_traits>
#include <utility>

#include <cute/tensor.hpp>
#include <cute/arch/xe_util.hpp>

#include "grouped_gemm/xe_3/kernels/moe_grouped_gemm/collective/moe_block_2d_payload.hpp"

namespace deepklox::moe::kernel {

using namespace cute;

// Workgroup tile (BLK_*), subgroup grid (SG_NUMS_*) and subgroup tile (SG_*) of a TiledMMA.
template <class TiledMma>
struct MoeTileShape {
  using WorkgroupTile = decltype(TiledMma{}.tile_mnk());
  using SubgroupGrid = decltype(typename TiledMma::ThrLayoutVMNK{}.shape());
  static constexpr int BLK_M = remove_cvref_t<decltype(get<0>(WorkgroupTile{}))>::value;
  static constexpr int BLK_N = remove_cvref_t<decltype(get<1>(WorkgroupTile{}))>::value;
  static constexpr int BLK_K = remove_cvref_t<decltype(get<2>(WorkgroupTile{}))>::value;
  static constexpr int SG_NUMS_M = get<1>(SubgroupGrid{});
  static constexpr int SG_NUMS_N = get<2>(SubgroupGrid{});
  static constexpr int SG_NUMS_K = get<3>(SubgroupGrid{});
  static constexpr int SG_M = ceil_div(BLK_M, SG_NUMS_M);
  static constexpr int SG_N = ceil_div(BLK_N, SG_NUMS_N);
  static constexpr int SG_K = ceil_div(BLK_K, SG_NUMS_K);
};

// Prepacked B. The host (deepklox::moe::prepack_b) stores B, for every dtype, as the
// DPAS B register image: each B atom is 8 registers x 16 N lanes of dwords, a dword
// holding 32/bits consecutive K of one N, laid out
//   [K/kKAtom][N/16][8 K-dwords][16 N]
// so one 64 B row is one DPAS B register and one plain d32 load per K atom lands in the
// fragment registers with no reorder (the unprepacked loads are a d32 transpose for
// mxfp4 and a VNNI load for bf16 / fp8, each followed by a register reorder).
// Each gate must match the host prepack (runner/moe_setup_inputs.hpp includes this file rather
// than redefine the gates). On by default on Xe3 only: the pack (cute::XeVnniPack) static_asserts
// elsewhere.
// The one named home for the Xe3.5 (CRI) build target check: every other Xe3.5-specific
// compile-time gate in csrc/grouped_gemm/xe_3/kernels/moe_grouped_gemm (MOE_PREPACKED_B_DEFAULT
// below, the launch GRF size in runner/moe_launch.hpp) reads MOE_XE35 rather than its own
// SYCL_INTEL_TARGET == 35 check.
#if (SYCL_INTEL_TARGET == 35)
#define MOE_XE35 1
#else
#define MOE_XE35 0
#endif
#if MOE_XE35
#define MOE_PREPACKED_B_DEFAULT 1
#else
#define MOE_PREPACKED_B_DEFAULT 0
#endif
#ifndef MOE_PREPACKED_B_LOAD_MXFP4
#define MOE_PREPACKED_B_LOAD_MXFP4 MOE_PREPACKED_B_DEFAULT   // 4-bit: mxfp4, int4
#endif
#ifndef MOE_PREPACKED_B_LOAD_FP8
#define MOE_PREPACKED_B_LOAD_FP8 MOE_PREPACKED_B_DEFAULT     // 8-bit: fp8_tensor, fp8_block, mxfp8
#endif
#ifndef MOE_PREPACKED_B_LOAD_BF16
#define MOE_PREPACKED_B_LOAD_BF16 MOE_PREPACKED_B_DEFAULT    // 16-bit: bf16
#endif

// bf16 K-atom groups. A bf16 atom is only 16 K, so at SG_N=32 a per-atom message is
// 1 KB. Instead G atoms of one 16-wide N block are stored back to back,
//   [K/(G*kKAtom)][N/16][G atoms][8 K-dwords][16 N]
// so a subgroup's B for one K group is one contiguous run, loaded in messages of <= 32
// rows (2 KB). G=1 is the layout above. Must match the host (prepack_b, runner/moe_setup_inputs.hpp).
#ifndef MOE_PREPACKED_B_ATOM_GROUP_BF16
#define MOE_PREPACKED_B_ATOM_GROUP_BF16 2
#endif
#ifndef MOE_PREPACKED_B_ATOM_GROUP_FP8
#define MOE_PREPACKED_B_ATOM_GROUP_FP8 2
#endif

template <class ElementB>
inline constexpr int kPrepackedBAtomGroupFor =
    sizeof_bits_v<ElementB> == 16  ? int(MOE_PREPACKED_B_ATOM_GROUP_BF16)
    : sizeof_bits_v<ElementB> == 8 ? int(MOE_PREPACKED_B_ATOM_GROUP_FP8)
                                   : 1;

template <class ElementB>
inline constexpr bool kPrepackedBFor =
    sizeof_bits_v<ElementB> == 4    ? bool(MOE_PREPACKED_B_LOAD_MXFP4)
    : sizeof_bits_v<ElementB> == 8  ? bool(MOE_PREPACKED_B_LOAD_FP8)
    : sizeof_bits_v<ElementB> == 16 ? bool(MOE_PREPACKED_B_LOAD_BF16)
                                    : false;

// K extent of one expert's B as stored: a prepacked B pads K to whole atom groups
// (zeros past K), so its expert stride and loader extents use the padded K. Equal to K
// unless K has a tail; the host passes it to the kernel (weights_k).
template <class ElementB>
CUTE_HOST_DEVICE constexpr int stored_b_k(int k) {
  if constexpr (kPrepackedBFor<ElementB>) {
    return cute::XeVnniPack<sizeof_bits_v<ElementB>, kPrepackedBAtomGroupFor<ElementB>>::padded_k(k);
  } else {
    return k;
  }
}

template <class ElementB, int SubgroupN, int TileK, int SubgroupsM>
struct PrepackedBLoader {
  static constexpr int kBits            = sizeof_bits_v<ElementB>;
  static constexpr int kAtomGroup       = kPrepackedBAtomGroupFor<ElementB>;
  // The packed format, shared with the host prepack (deepklox::moe::prepack_b).
  using Pack                            = cute::XeVnniPack<kBits, kAtomGroup>;
  static constexpr int kKAtom           = Pack::kAtomK;        // K per DPAS atom
  static constexpr int kRowBytes        = Pack::kRowBytes;     // one DPAS B register
  static constexpr int kNBlock          = Pack::kLanes;        // N lanes per register
  static constexpr int kRowsPerBlock    = Pack::kRowsPerAtom;  // K-dwords per atom
  static constexpr int kNBlocks         = SubgroupN / kNBlock;
  static constexpr int kAtomsPerTile    = TileK / kKAtom;
  static constexpr int kGroupsPerTile   = kAtomsPerTile / kAtomGroup;
  // One K group of this SG: all its N blocks x kAtomGroup atoms, contiguous.
  static constexpr int kRowsPerGroup    = kNBlocks * kAtomGroup * kRowsPerBlock;
  // Largest multiple of 8 rows <= 32 that splits the group evenly (one Load type).
  static constexpr int kRowsPerMessage  =
      kRowsPerGroup % 32 == 0 ? 32 : kRowsPerGroup % 24 == 0 ? 24
      : kRowsPerGroup % 16 == 0 ? 16 : 8;
  static constexpr int kMessagesPerGroup = kRowsPerGroup / kRowsPerMessage;
  static constexpr int kMessagesPerTile  = kGroupsPerTile * kMessagesPerGroup;
  static constexpr int kBytesPerLanePerMessage = kRowsPerMessage * 4;
  static_assert(SubgroupN % kNBlock == 0, "prepacked B: SG_N must be a multiple of 16");
  static_assert(TileK % kKAtom == 0, "prepacked B: BLK_K must be a multiple of the DPAS atom K");
  static_assert(kAtomsPerTile % kAtomGroup == 0,
                "prepacked B: BLK_K must hold a whole number of K-atom groups");
  static_assert(kRowsPerMessage <= 32, "prepacked B: message taller than 32 rows");

  // Load through the fragment's own storage type (uint8 per lane for fp4/fp8, uint16 for
  // bf16), as cute's copy_unpack does: an int32_t view makes IGC convert the dword-per-lane
  // result into the narrower vector layout with gather movs.
  using Storage  = cute::uint_bit_t<cute::max(8, kBits)>;
  using Load     = XE_LOAD_2D<32, kRowsPerMessage, kNBlock>;
  using Prefetch = XE_PREFETCH_2D<32, kRowsPerMessage, kNBlock>;

  using RowLayout = decltype(Pack::row_layout(0, 0));

  int *payload        = nullptr;
  RowLayout rows;            // this expert's B, (N block, K atom) -> surface row
  int first_n_block   = 0;   // this SG's first 16-wide N block
  int subgroup_m      = 0;

  CUTE_DEVICE
  PrepackedBLoader(void const *b_base, int N, int K, int n_coord, int sg_m)
      : rows(Pack::row_layout(N, K)), first_n_block(n_coord / kNBlock), subgroup_m(sg_m) {
#ifdef __SYCL_DEVICE_ONLY__
    // Surface: 64 B rows, N*K*bits/512 of them, pitch 64 B. Rows past the end (a
    // K-tile past K) read as zero; N-tail rows belong to the next K group but only
    // feed output columns >= N, which the D store drops.
    const int height = static_cast<int>(Pack::rows(N, K));
    payload = moe_block_2d_payload(b_base, kRowBytes, height, kRowBytes, kNBlock, kRowsPerMessage);
#endif
  }

  // The MMA B fragment, re-strided to the message order [K group][N block][atom][V]
  // (identity when kAtomGroup == 1). cute::gemm indexes the fragment by coordinate,
  // so only the register placement changes.
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const &frag) {
    if constexpr (kAtomGroup == 1) {
      return frag;
    } else {
      auto value_layout = layout<0>(frag.layout());
      constexpr int V = decltype(size(value_layout))::value;
      static_assert(decltype(cosize(value_layout))::value == V,
                    "prepacked B: fragment atom values must be compact");
      static_assert(decltype(size<1>(frag.layout()))::value == kNBlocks &&
                        decltype(size<2>(frag.layout()))::value == kAtomsPerTile,
                    "prepacked B: fragment must be (atom values, N blocks, K atoms)");
      auto n_layout = make_layout(Int<kNBlocks>{}, Int<V * kAtomGroup>{});
      auto k_layout = [&] {
        if constexpr (kGroupsPerTile == 1) {
          return make_layout(Int<kAtomGroup>{}, Int<V>{});
        } else {
          return make_layout(make_shape(Int<kAtomGroup>{}, Int<kGroupsPerTile>{}),
                             make_stride(Int<V>{}, Int<V * kAtomGroup * kNBlocks>{}));
        }
      }();
      return make_subgroup_tensor(
          make_tensor<typename Fragment::element_type>(
              make_layout(value_layout, n_layout, k_layout)),
          frag.tv_layout());
    }
  }

  // Surface row of message m (of kMessagesPerTile) in K tile k_tile. The SG's N
  // blocks of one K group are contiguous rows, so a group's messages follow its
  // first row.
  CUTE_DEVICE int message_row(int k_tile, int m) const {
    const int group = k_tile * kGroupsPerTile + m / kMessagesPerGroup;
    return Pack::row(rows, first_n_block, group) +
           (m % kMessagesPerGroup) * kRowsPerMessage;
  }

  template <class Fragment>
  CUTE_DEVICE void load(int k_tile, Fragment &frag) const {
#ifdef __SYCL_DEVICE_ONLY__
    // .shape(): size() is not defined on a SubgroupTensor.
    static_assert(decltype(size(frag.shape()))::value * sizeof_bits_v<typename Fragment::value_type> ==
                      kMessagesPerTile * kRowsPerMessage * 32,
                  "prepacked B: fragment size must equal SG_N x BLK_K per subgroup");
    constexpr int kStoragePerMessage = kBytesPerLanePerMessage / sizeof(Storage);
    Storage *dst = reinterpret_cast<Storage *>(raw_pointer_cast(frag.data()));
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, message_row(k_tile, m));
      Load::copy(payload, dst + m * kStoragePerMessage);
    }
#endif
  }

  // Cooperative: the SubgroupsM M-subgroups sharing this N slice split the messages.
  CUTE_DEVICE void prefetch(int k_tile) const {
#ifdef __SYCL_DEVICE_ONLY__
    CUTE_UNROLL
    for (int m = 0; m < kMessagesPerTile; ++m) {
      if (m % SubgroupsM != subgroup_m) {
        continue;
      }
      __builtin_IB_subgroup_setBlock2DAddressPayloadBlockY(payload, message_row(k_tile, m));
      Prefetch::copy(payload);
    }
#endif
  }
};

// Stand-in when a dtype's prepack is off, so the loader (and its asserts) is never built.
struct NoPrepackedBLoader {
  CUTE_DEVICE NoPrepackedBLoader(void const *, int, int, int, int) {}
  template <class Fragment>
  CUTE_DEVICE static auto make_fragment(Fragment const &frag) { return frag; }
};

template <class BTensor, int SG_N, int BLK_K, int SG_NUMS_M>
using PrepackedBLoaderFor = cute::conditional_t<
    kPrepackedBFor<std::remove_cv_t<typename BTensor::value_type>>,
    PrepackedBLoader<std::remove_cv_t<typename BTensor::value_type>, SG_N, BLK_K, SG_NUMS_M>,
    NoPrepackedBLoader>;

// The TiledMMA whose B fragment B is loaded into: for an unprepacked narrow B a sibling of
// TiledMma (same tile and subgroup layout) with the DPAS atom of B's own type, so B's load
// and reorder are mxfp4's; otherwise TiledMma itself.
template <class ElementB, class TiledMma, bool kConvert>
struct WeightTiledMmaFor { using type = TiledMma; };

template <class ElementB, class Atom, class AtomLayout, class Permutation>
struct WeightTiledMmaFor<ElementB, TiledMMA<Atom, AtomLayout, Permutation>, true> {
  using TileShape = decltype(TiledMMA<Atom, AtomLayout, Permutation>{}.tile_mnk());
  using type = typename TiledMMAHelper<MMA_Atom<XE_BDPAS_TT<8, float, ElementB>>,
                                       Layout<TileShape>, AtomLayout>::TiledMMA;
};

// Factor the store multiplies the accumulator by to undo dequantize_b's bit placement.
template <class ElementB, class ElementMma, bool kNarrow>
inline constexpr float kMoeAccumulatorScale = 1.0f;
template <class ElementB, class ElementMma>
inline constexpr float kMoeAccumulatorScale<ElementB, ElementMma, true> =
    Xe_Dequantize_B<ElementB, ElementMma>::AccumulatorScale;

// Operand B of one tile: construct (allocates the fragments), then per K-tile
// load(k), prefetch(k), to_mma(), and fragment() is the MMA B operand.
// ElementMma is the type the MMA reads B as (A's type).
template <class GmemTiledCopyB, class ElementMma, class TiledMma, class BTensor, class GBTensor>
struct MoeBOperand {
  static constexpr int SG_N = MoeTileShape<TiledMma>::SG_N;
  static constexpr int BLK_K = MoeTileShape<TiledMma>::BLK_K;
  using ElementB = std::remove_cv_t<typename BTensor::value_type>;
  static constexpr bool kPrepacked = kPrepackedBFor<ElementB>;
  static constexpr bool kNarrow = sizeof_bits_v<ElementB> < sizeof_bits_v<ElementMma>;
  static constexpr bool kNarrowUnprepacked = kNarrow && !kPrepacked;
  static_assert(!std::is_integral_v<ElementMma> || (kNarrow && kPrepacked),
                "INT4 x INT8 needs the prepacked int4 B (MOE_PREPACKED_B_LOAD_MXFP4=1)");
  static constexpr float kAccumulatorScale = kMoeAccumulatorScale<ElementB, ElementMma, kNarrow>;
  // 4-bit DPAS B atoms are 16 N x 64 K.
  static constexpr int kNarrowNBlocks = SG_N / 16;
  static constexpr int kNarrowKAtoms = BLK_K / 64;

  using Loader = PrepackedBLoaderFor<BTensor, SG_N, BLK_K, MoeTileShape<TiledMma>::SG_NUMS_M>;
  using LoadMma = typename WeightTiledMmaFor<ElementB, TiledMma, kNarrowUnprepacked>::type;
  using TiledCopy = decltype(get_block_2d_copy_B<GmemTiledCopyB>(std::declval<LoadMma const &>(),
                                                                 std::declval<BTensor const &>()));
  using ThrCopy = decltype(std::declval<TiledCopy &>().get_slice(std::size_t{}));
  using TiledPrefetch = decltype(make_block_2d_prefetch(std::declval<TiledCopy const &>()));
  using ThrPrefetch = decltype(std::declval<TiledPrefetch &>().get_slice(std::size_t{}));
  using GmemTiles = decltype(std::declval<ThrCopy &>().partition_S(std::declval<GBTensor &>()));
  using PrefetchTiles = decltype(std::declval<ThrPrefetch &>().partition_S(std::declval<GBTensor &>()));
  using LoadFragment = decltype(std::declval<ThrCopy &>().partition_sg_fragment_D(
      std::declval<GBTensor &>()(_, _, 0)));
  using ThrMma = decltype(std::declval<TiledMma const &>().get_slice(std::size_t{}));
  using MmaFragment = decltype(Loader::make_fragment(
      std::declval<ThrMma &>().partition_sg_fragment_B(std::declval<GBTensor &>()(_, _, 0))));
  // Unprepacked narrow only: B in its own type, in LoadMma's fragment.
  using WeightFragment = cute::conditional_t<
      kNarrowUnprepacked,
      decltype(std::declval<LoadMma const &>().get_slice(std::size_t{}).partition_sg_fragment_B(
          std::declval<GBTensor &>()(_, _, 0))),
      int>;

  Loader loader;
  TiledCopy tiled_copy;
  TiledPrefetch tiled_prefetch;
  GmemTiles tBgB;
  PrefetchTiles pBgB;
  LoadFragment tBrB;
  WeightFragment tCrB_weight;
  MmaFragment tCrB;

  CUTE_DEVICE MoeBOperand(TiledMma const &mma, BTensor const &B, GBTensor &gB,
                          std::size_t local_id, int n_coord, int subgroup_m)
      : loader(raw_pointer_cast(B.data()), int(size<0>(B)), int(size<1>(B)), n_coord, subgroup_m),
        tiled_copy(get_block_2d_copy_B<GmemTiledCopyB>(load_mma(mma), B)),
        tiled_prefetch(make_block_2d_prefetch(tiled_copy)),
        tBgB(tiled_copy.get_slice(local_id).partition_S(gB)),
        pBgB(tiled_prefetch.get_slice(local_id).partition_S(gB)),
        tBrB(tiled_copy.get_slice(local_id).partition_sg_fragment_D(gB(_, _, 0))),
        tCrB_weight(make_weight_fragment(local_id, gB)),
        tCrB(Loader::make_fragment(mma.get_slice(local_id).partition_sg_fragment_B(gB(_, _, 0)))) {}

  CUTE_DEVICE void load(int k_tile) {
    if constexpr (kPrepacked && kNarrow) {
      loader.load(k_tile, tBrB);
    } else if constexpr (kPrepacked) {
      loader.load(k_tile, tCrB);   // lands in the MMA fragment
    } else {
      copy(tiled_copy, tBgB(_, _, _, k_tile), tBrB);
    }
  }

  CUTE_DEVICE void prefetch(int k_tile) {
    if constexpr (kPrepacked) {
      loader.prefetch(k_tile);
    } else {
      cute::prefetch(tiled_prefetch, pBgB(_, _, _, k_tile));
    }
  }

  // The loaded K-tile into MMA order. dequantize_b is the in-lane 4-bit -> 8-bit
  // conversion (cute's generic e2m1 -> e4m3 reorder recurses, which SYCL cannot call).
  CUTE_DEVICE void to_mma() {
    if constexpr (kPrepacked && kNarrow) {
      dequantize_b<kNarrowNBlocks, kNarrowKAtoms>(tBrB, tCrB);
    } else if constexpr (kNarrow) {
      reorder(tBrB, tCrB_weight);
      dequantize_b<kNarrowNBlocks, kNarrowKAtoms, false>(tCrB_weight, tCrB);
    } else if constexpr (!kPrepacked) {
      reorder(tBrB, tCrB);
    }
  }

  CUTE_DEVICE MmaFragment &fragment() { return tCrB; }

private:
  CUTE_DEVICE static LoadMma load_mma(TiledMma const &mma) {
    if constexpr (kNarrowUnprepacked) {
      return LoadMma{};
    } else {
      return mma;
    }
  }

  CUTE_DEVICE static WeightFragment make_weight_fragment(std::size_t local_id, GBTensor &gB) {
    if constexpr (kNarrowUnprepacked) {
      return LoadMma{}.get_slice(local_id).partition_sg_fragment_B(gB(_, _, 0));
    } else {
      return 0;
    }
  }
};

} // namespace deepklox::moe::kernel
