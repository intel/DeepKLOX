/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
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
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/

#pragma once

#include <sycl/sycl.hpp>
#include "cutlass/cutlass.h"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_epilogue.hpp"
#include "cutlass/epilogue/collective/detail.hpp"
#include "cutlass/detail/layout.hpp"

#include "cute/algorithm/reorder.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"

#include "mha/xe_3/utils/mha_copy_slm.hpp"

namespace cutlass::bsa64::collective {

using namespace cute;

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_,        // Shape of output tile, may be larger than P*V GEMM
          class TensorO_,           // 2D slice of global output tensor
          class TiledCopyO_ = void, // Optional TiledCopy for storing O
          class TensorLSE_ = void,  // Optional tensor for storing intermediate exp sums and max logits (split-KV)
          XeStoreCachePolicy StoreCachePolicy_ = XeStoreCachePolicy::kDefault>
class BSAFwdEpilogue {

public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(take<1,4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D = decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_,_),0)));
  using ElementO = typename TensorO_::value_type;

  using TensorLSE = TensorLSE_;
  // Lazily derive the element type: conditional_t eagerly instantiates
  // both branches, so `typename void::value_type` (non-split path, TensorLSE_ = void)
  // would be a hard error. Wrap the non-void case in a helper that is only
  // instantiated when TensorLSE_ is an actual tensor type.
  template <class T, bool = is_void_v<T>>
  struct LSETraits { using Element = void; };
  template <class T>
  struct LSETraits<T, false> {
    using Element  = typename T::value_type;
  };
  using ElementLSE  = typename LSETraits<TensorLSE_>::Element;

  using FragA = typename CollectiveMainloop::FragA;
  using FragARow = typename CollectiveMainloop::FragARow;
  using ElementA = typename FragA::value_type;

  // Split k-reduced tiles between participating subgroups.
  // Assumption: the A tile is contiguous.
  using ReduceK = decltype(size<3>(typename TiledMMAPV::ThrLayoutVMNK{}));

  static auto reduce_sg_v_helper() {
    constexpr auto v_total_sg = get<1>(SGTileShapeA{}) / intel::_SGSize{};
    constexpr auto v_avail_sg = ReduceK{} / ReduceSGQ{};
    return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg) : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout = decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO = decltype(shape_div(take<0,2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
    make_layout(select<1,0>(SGTileShapeO{}),
                Stride<E<1>, E<0>>{})
  ));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_base_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D<StoreCachePolicy_>(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled<StoreCachePolicy_>(
        TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  static auto default_tiled_copy_O_helper() {
    auto default_copy = default_tiled_copy_O_base_helper();
    // For 16-bit outputs, pack two values into each d32 block2D(d32.16x8nn).
    // This increases bytes per message and avoids the slower d16 store(d16.16x8nn).
    using DefaultStoreOp = typename decltype(default_copy)::CopyOp;
    if constexpr (sizeof_bits_v<ElementO> == 16 && DefaultStoreOp::AtomWidth <= 16 &&
                  is_void_v<TensorLSE_>) {
      static_assert(DefaultStoreOp::CopyBits == 16 && DefaultStoreOp::AtomWidth % 2 == 0);
      using D32StoreOp = XE_STORE_2D<32, DefaultStoreOp::AtomHeight,
                                    DefaultStoreOp::AtomWidth, StoreCachePolicy_>;
      if constexpr (ReduceK{} == _1{}) {
        return make_block_2d_copy_CD(D32StoreOp{}, TiledMMAPV{}, TensorO2D{});
      } else {
        return make_block_2d_copy_CD_subtiled<ElementO>(
          D32StoreOp{}, TiledMMAPV{}, atuple_coshape(ReduceFragA{}.tv_layout()),
          ReduceSGLayout{}, TensorO2D{}.stride()).with(TensorO2D{});
      }
    } else {
      return default_copy;
    }
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Stateless design -- no arguments or parameters.
  struct Arguments {};
  struct Params {};

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe block load infrastructure.
  using AlignedSGTileA_Q = C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) * intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA,   AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data, a_max_data;
  };

  using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK, SharedStorageNone>;

private:
  SharedStorage &shared;

public:
  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    return {};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  BSAFwdEpilogue(Params const&, SharedStorage& shared_) : shared(shared_) {}

  template <typename QVCoord, typename FragSPRow, typename TensorScaleV2D>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,        // Global O tensor: (q,v)
             FragA          & tArA,     // O accumulator:   (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,   // Softmax row-wise partial sum (per-lane, deferred hreduce)
             QVCoord          blk_qv,   // WG tile indices: (q,v)
             int              thr_id,   // Work-item ID
             float            v_scale,
             TensorScaleV2D const& sage_scale_v) {

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);
    (void) rA_max;

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      // Fully-masked rows only arise with causal masking (seq_len_kv < seq_len_qo);
      // emit 0 instead of 0/0 = NaN to match the reference.
      if constexpr (CollectiveMainloop::CausalMask) {
        if (rA_sum(i) == ElementA(0)) {
          rA_sum(i) = ElementA(0);
          continue;
        }
      }
      if constexpr (CollectiveMainloop::PerTensorScale ||
                    (CollectiveMainloop::F8kvF16mma && !CollectiveMainloop::BlockScale))
        rA_sum(i) = ElementA(v_scale) / rA_sum(i);
      else
        rA_sum(i) = ElementA(1) / rA_sum(i);
    }

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* Rescale + reorder */
    if constexpr (CollectiveMainloop::SageScale) {
      constexpr int kNPV = decltype(get<1>(TileShapePV{}))::value;
      constexpr int kVTiles = CollectiveMainloop::VTiles;
      constexpr int kPerVTile = decltype(rA.size())::value / kVTiles;
      auto tAcA = TiledMMAPV{}.get_slice(thr_id).partition_C(
          make_identity_tensor(select<0, 1>(TileShapePV{})));
      int const d_base = get<1>(blk_qv) * kNPV * kVTiles;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); ++i) {
        int const vv = i / kPerVTile;
        int const d = d_base + vv * kNPV + get<1>(tAcA(i % kPerVTile));
        rA(i) *= broadcast<0>(rA_sum, rA, i) *
                 ElementA(sage_scale_v(d, 0));
      }
    } else {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++)
        rA(i) *= broadcast<0>(rA_sum, rA, i);
    }
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  // Split-KV version: computes the locally-normalized output for one KV split
  // and stores its softmax statistics (exp sum + max logit). With multiple
  // splits, a subsequent reduction kernel merges these partial outputs with a
  // numerically stable log-sum-exp rescale. Assumes decode with GQA query heads
  // (and, when seq_len_qo > 1, query positions) packed into the Q tile.
  template <typename QVCoord, typename FragSPRow, typename StatsTensor>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,               // Global partial O tensor: (q,v)
             FragA          & tArA,            // O accumulator:   (q,v)
             FragARow       & tA_max,          // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,          // Softmax row-wise partial sum
             QVCoord          blk_qv,          // WG tile indices: (q,v)
             int              thr_id,          // Work-item ID
             StatsTensor     const& exp_sums,    // Global exp sum tensor:   (q,partition)
             StatsTensor     const& max_logits,  // Global max logits tensor:(q,partition)
             int              partition_id,      // Partition computed by this WG
             int              num_packed_rows,  // Total packed Q rows (seq_len_qo * head_group_q)
             float            v_scale = 1.0f) { // Per-tensor V dequant scale (fp8 path)

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});

    // Reduce k-blocks of A, A_max and A_sum across WG, if needed.
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Tile output and recover each thread's actual output coordinates. */
    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    // Match the output fragment ordering before using output coordinates. rA
    // and tOrO do not necessarily enumerate their values in the same order.
    auto rA_sum_expanded = make_subgroup_tensor(
      make_fragment_like<ElementLSE>(rA.tensor()), rA.tv_layout());
    auto rA_max_expanded = make_subgroup_tensor(
      make_fragment_like<ElementLSE>(rA.tensor()), rA.tv_layout());
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++) {
      rA_sum_expanded(i) = static_cast<ElementLSE>(broadcast<0>(rA_sum, rA, i));
      rA_max_expanded(i) = static_cast<ElementLSE>(broadcast<0>(rA_max, rA, i));
    }

    auto tOrSum = make_subgroup_tensor(
      make_fragment_like<ElementLSE>(tOrO.tensor()), tOrO.tv_layout());
    auto tOrMax = make_subgroup_tensor(
      make_fragment_like<ElementLSE>(tOrO.tensor()), tOrO.tv_layout());
    if constexpr (ReduceK{} == _1{} || get<0>(SGTileShapeO{}) == _1{}) {
      copy(rA_sum_expanded, tOrSum);
      copy(rA_max_expanded, tOrMax);
    } else {
      cute::reorder(rA_sum_expanded, tOrSum);
      cute::reorder(rA_max_expanded, tOrMax);
    }

    // Store one copy of the softmax statistics per packed Q row, selecting the
    // unique output fragment at V coordinate zero.
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < tOrSum.size(); i++) {
      auto coord = tOgO(i);
      int stats_row = int(get<0>(coord));
      if (int(get<1>(coord)) == 0 && stats_row < num_packed_rows) {
        exp_sums(stats_row, partition_id) = tOrSum(i);
        max_logits(stats_row, partition_id) = tOrMax(i);
      }
    }

    /* Complete local softmax normalization; the reduce kernel multiplies the sum back. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++) {
      // Sparse KV partitions may contain no selected blocks for this row.
      if (rA_sum(i) == ElementA(0)) {
        rA_sum(i) = ElementA(0);
        continue;
      }
      if constexpr (CollectiveMainloop::PerTensorScale ||
                    (CollectiveMainloop::F8kvF16mma && !CollectiveMainloop::BlockScale))
        rA_sum(i) = ElementA(v_scale) / rA_sum(i);
      else
        rA_sum(i) = ElementA(1) / rA_sum(i);
    }

    /* Rescale + reorder */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);
    cute::reorder(rA, tOrO);
    auto prepared_o = prepare_payloads(copy_o, tOgO);
    copy(copy_o, prepared_o, tOrO);
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow, typename FragSPRow>
  CUTLASS_DEVICE
  decltype(auto)
  reduce_A(FragA        & tArA,     // O accumulator:   (q,v)
           FragARow     & tA_max,   // Softmax row-wise max accumulator
           FragSPRow    & tA_sum,   // Softmax row-wise partial sum (per-lane)
           int            thr_id) { // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1,3>(TiledMMAPV{}.get_thr_layout_vmnk()).get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups */
      auto shape_A     = append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{}/ReduceK{});
      auto shape_A_row = make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{}, SGPerWG{}/ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2,4>(flat_divide(make_ordered_layout(shape_A, Step<_1,_0,_2,_3>{}), SGTileShapeO{}));
      auto sA_row_stride = make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                                       AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(append(SGTileShapeO{}, shape(ReduceSGLayout{})),
                                   append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto basis1 = make_basis_like(take<0,1>(SGTileShapeO{}));
      auto sA_row_coords = make_layout(
          append(take<0,1>(SGTileShapeO{}), shape(ReduceSGLayout{})),
          append(basis1, make_stride(get<0>(product_each(zip(take<0,1>(SGTileShapeO{}), basis1))), _0{})));

      auto sA     = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),     sA_layout);      // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile), sA_row_coords);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile), sA_row_coords);
      copy_block_r2s(tArA, sA(_,_,_,k_blk,a_tile), sA_coords);

      bool active = (k_blk      < size(ReduceSGLayout{}))
                 || (ReduceK{} == size(ReduceSGLayout{}));    // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_,k_blk,kr,a_tile), sA_row_coords(_,0), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_max(i) = sycl::max(rA_max(i), rA_kmax[kr](i));
        }

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_max.size(); i++)
            rA_kmax[kr](i) = sycl::native::exp2(rA_kmax[kr](i) - rA_max(i));
        }
      }

      /* Wait for A/A_sum data to be available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);

      if (active) {
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce. */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_,k_blk,kr,a_tile), sA_row_coords(_,0), rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(sA(_,_,k_blk,kr,a_tile), sA_coords(_,_,0), rA_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_read.size(); i++) {
            rA(i) += rA_read(i) * broadcast<0>(rA_kmax[kr], rA, i);
          }
        }
      }
      return std::make_tuple(rA, rA_max, rA_sum, active);
    }
  }
};


} // namespace cutlass::bsa64::collective
