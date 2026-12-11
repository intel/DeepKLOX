/***************************************************************************************************
 * Copyright (C) 2025 - 2026 Intel Corporation, All rights reserved.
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

#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"

#include "mha/xe_3/utils/mha_copy_slm.hpp"

namespace cutlass::fmha::collective {

using namespace cute;

// SageAttention-local fork of the sycl-tla FMHA forward epilogue.
//
// Adapted from sycl-tla's FMHA forward epilogue to add an optional
// log-sum-exp (softmax denominator) output, under the name
// SageAttnFMHAFwdEpilogue. Will remove it once the change is upstream.

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_,        // Shape of output tile, may be larger than P*V GEMM
          class TensorO_,           // 2D slice of global output tensor
          class TiledCopyO_ = void> // Optional TiledCopy for loading O
class SageAttnFMHAFwdEpilogue {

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

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // This epilogue always supports the optional LSE output (lse_ptr == nullptr skips it).
  static constexpr bool EnableLSE = true;

  // LSE output configuration (optional, null = skip).
  struct Arguments {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
    float const* v_mean = nullptr;  // [B, Hkv, D] V sequence mean
  };
  struct Params {
    float* lse_ptr = nullptr;
    int seq_len_qo = 0;
    int num_heads_q = 0;
    float const* v_mean = nullptr;
  };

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
  float* lse_ptr = nullptr;
  int num_heads_q_param = 0;
  int seq_len_qo_param = 0;

public:
  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    return {args.lse_ptr, args.seq_len_qo, args.num_heads_q, args.v_mean};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

  CUTLASS_HOST_DEVICE
  SageAttnFMHAFwdEpilogue(Params const& params_, SharedStorage& shared_)
    : shared(shared_),
      lse_ptr(params_.lse_ptr),
      num_heads_q_param(params_.num_heads_q),
      seq_len_qo_param(params_.seq_len_qo) {}

  template <typename QVCoord, typename FragSPRow>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,        // Global O tensor: (q,v)
             FragA          & tArA,     // O accumulator:   (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,   // Softmax row sum, or per-lane partial sum
             QVCoord          blk_qv,   // WG tile indices: (q,v)
             int              thr_id,   // Work-item ID
             int              head_q,   // Query-head index (for LSE output)
             int              idx_b,    // Batch index (for LSE output)
             float const*     v_mean = nullptr) {  // [D] V sequence mean for this (batch, kv-head)

    using namespace cute;
    using ElementA = typename FragA::element_type;

    // Mainloops that defer the cross-lane sum reduction out of the K loop hand
    // back a per-lane vertical partial; finish the horizontal reduction here.
    auto tA_sum_full = [&]() {
      if constexpr (cute::is_same_v<cute::remove_cvref_t<FragSPRow>, FragARow>)
        return tA_sum;
      else
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
    }();

    // Reduce k-blocks of A and A_sum across WG, if needed.
    auto [rA, rA_sum, rA_max, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active) return;

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());          // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv);     // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    /* ---- Write LSE output if requested ----
     * The softmax uses exp2 throughout, so LSE = row max + log2(row sum) of
     * the reduced statistics. Expand the per-row values over the accumulator
     * layout, move them into the O copy layout, then store one value per Q
     * row, selected by the O coordinates (the V==0 element of each row).
     * Row ownership must come from tOgO: the previous sg_id/q_per_sg mapping
     * had every lane of a subgroup write every row of that subgroup from its
     * own single fragment element, so all rows of a group ended up holding
     * whichever lane won the write race. */
    if (lse_ptr) {
      auto rLse_expanded = make_subgroup_tensor(
          make_fragment_like<float>(rA.tensor()), rA.tv_layout());
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        float const row_max = static_cast<float>(broadcast<0>(rA_max, rA, i));
        float const row_sum = static_cast<float>(broadcast<0>(rA_sum, rA, i));
        rLse_expanded(i) = row_max + sycl::log2(row_sum);
      }

      auto tOrLse = make_subgroup_tensor(
          make_fragment_like<float>(tOrO.tensor()), tOrO.tv_layout());
      // A packed low-bit output store has a different value/thread layout
      // from the FP32 accumulator; LSE stays FP32 but must follow the output
      // coordinates used by tOgO.
      if constexpr (sizeof_bits_v<ElementO> == 32 &&
                    (ReduceK{} == _1{} || get<0>(SGTileShapeO{}) == _1{})) {
        copy(rLse_expanded, tOrLse);
      } else {
        cute::reorder(rLse_expanded, tOrLse);
      }

      int const total_q_global = size<0>(O.shape());
      int64_t const lse_base =
          (int64_t)idx_b * (int64_t)num_heads_q_param * (int64_t)total_q_global +
          (int64_t)head_q * (int64_t)total_q_global;
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < tOrLse.size(); i++) {
        auto coord = tOgO(i);
        int const q_row = int(get<0>(coord));
        if (int(get<1>(coord)) == 0 && q_row < total_q_global) {
          lse_ptr[lse_base + q_row] = tOrLse(i);
        }
      }
    }

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      rA_sum(i) = ElementA(1) / rA_sum(i);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      rA(i) *= broadcast<0>(rA_sum, rA, i);

    /* V smooth: re-add the V sequence mean. Must happen after the sum divide,
       since the identity is O/sum + mu rather than (O + mu)/sum. */
    if (v_mean != nullptr) {
      using FragACol = decltype(reduce<0>(cute::remove_cvref_t<decltype(rA)>{}, sycl::plus<void>{}));
      FragACol v_mean_col;
      int const head_size_vo = int(size<1>(O.shape()));
      int v = int(get<1>(blk_qv)) * int(size<1>(TileShapeO{})) + (thr_id % intel::sg_size);
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < v_mean_col.size(); i++, v += intel::sg_size)
        v_mean_col(i) = ElementA(v < head_size_vo ? v_mean[v] : 0.f);

      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++)
        rA(i) += broadcast<1>(v_mean_col, rA, i);
    }

    /* Reorder tile and write out */
    reorder(rA, tOrO);
    copy(copy_o, tOrO, tOgO);
  }

  // Reduce k-blocks of A and A_sum across WG, if needed.
  // Note that each k block has its own scale factor based on A_max,
  //   so A/A_sum contributions need to be rescaled to match.
  template <typename FragA, typename FragARow>
  CUTLASS_DEVICE
  decltype(auto)
  reduce_A(FragA        & tArA,     // O accumulator:   (q,v)
           FragARow     & tA_max,   // Softmax row-wise max accumulator
           FragARow     & tA_sum,   // Softmax row-wise sum accumulator
           int            thr_id) { // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_sum, tA_max, true);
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

      auto sA     = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),     sA_layout);      // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data), sA_row_layout);  // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_,_,k_blk,a_tile));
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_,_,k_blk,a_tile));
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
          copy_block_s2r(sA_max(_,k_blk,kr,a_tile), rA_kmax[kr]);
        }

        rA_max = rA_kmax[0];
        for (int kr = 1; kr < ReduceK{}; kr++)
          cute::transform(rA_max, rA_kmax[kr], rA_max, cute::max_fn{});

        /* Calculate scale factors for aligning per-block maxima. */
        for (int kr = 0; kr < ReduceK{}; kr++) {
          cute::transform(rA_max, rA_kmax[kr], rA_kmax[kr], [](auto gmax, auto kmax) {
            return sycl::native::exp2(kmax - gmax);
          });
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
          copy_block_s2r(sA_sum(_,k_blk,kr,a_tile), rA_sum_read);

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
      return std::make_tuple(rA, rA_sum, rA_max, active);
    }
  }
};


} // namespace cutlass::fmha::collective
