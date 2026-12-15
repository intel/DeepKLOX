/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Pure-MXFP4 FMHA forward epilogue for DeepKloX sageattn_v3 (PureSparseFwdEpilogue;
 * 16-lane partial-sum row reduce, k-block
 * SLM reduce when ReduceK > 1, v_scale/sum normalization, block-2D store).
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

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_,        // Shape of output tile, may be larger than P*V GEMM
          class TensorO_,           // 2D slice of global output tensor
          class TiledCopyO_ = void, // Optional TiledCopy for loading O
          XeStoreCachePolicy StoreCachePolicy_ = XeStoreCachePolicy::kDefault>
class PureSparseFwdEpilogue {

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

  // The store cache policy is a template parameter (mirroring the
  // v3_hybrid epilogue). The CRI O-stores use
  // lsc_store_block2d.ugm.uc.wb.uc, so the bridge
  // instantiates this epilogue with kUC_WB_UC to match (see
  // sageattn_v3_pure_fwd.cpp); kDefault emits the unmodified message.
  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D<StoreCachePolicy_>(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled<StoreCachePolicy_>(TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{}, TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO = conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  /* Optional LSE (log-sum-exp) store.
   *
   * When Arguments::lse_ptr is non-null, operator() additionally writes one
   * float per (batch, head_q, q) row: the row log-sum-exp of the qk-scaled
   * logits in the log2 domain,
   *     lse[b, h, i] = log2( sum_j exp2(qk_scale * q_i . k_j) )
   * with qk_scale = softmax_scale * log2(e) (the mainloop folds log2(e) into
   * params.scale, so exp2(qk_scale*s) == exp(s/sqrt(D)) for the natural-log
   * reference), i.e. exactly the quantity ring attention uses to merge partial
   * outputs, matching torch.logsumexp(logits, -1)/ln(2).
   *
   * Derivation from the pure mainloop's online-P state (READ-ONLY file;
   * this documents the reconstruction, not a change there):
   *   * The persistent running maximum tA_max is maintained in the true log2
   *     exponent domain: new_max = max(old_max, qk_scale * block_score_max).
   *     The max-bias normalization shifts tA_max ONLY for the exp2 producer
   *     inside a single softmax step
   *     (tA_max(0) = new_max - maxbias_reciprocal_exponent) and restores the
   *     un-biased value at the end of the step (tA_max(0) = new_max). So the
   *     value handed to this epilogue is the true row maximum
   *     m = max_j(qk_scale * s'_j).
   *   * The denominator is the dequantized-P ones-dot (native-denominator scheme): the
   *     XMX bdpas over the packed E2M1 probabilities times their UE8M0 group
   *     scale, i.e. sum_j (payload_j * scale) = sum_j P_j where P_j =
   *     exp2(qk_scale*s'_j - m). The maxbias shift is exactly the reciprocal of
   *     that group scale, so it cancels; the FP32 fallback path shows the same
   *     cancellation (the row-sum fixup multiplies by
   *     maxbias_denominator_fix = scale). denominator_acc is carried across K
   *     blocks with exp2(old_max - new_max) alignment (Denom::rescale), so
   *     it is uniformly in the FINAL-max basis. The handoff scales it by 1/16
   *     to preserve the epilogue's sixteen-lane-horizontal-sum ABI
   *     (denominator_acc[...] * 0.0625f), so the rA_sum below is the full row
   *     sum sum_j exp2(qk_scale*s'_j - m).
   *   * Therefore  lse = m + log2(sum_j exp2(qk_scale*s'_j - m))
   *                  = rA_max + log2(rA_sum),
   *     with NO Schraudolph offset constant -- unlike the hybrid, whose P
   *     payloads embed the Schraudolph magic bias in tS and therefore subtract
   *     kSchraudolphLseOffset. The only residual is the E2M1 P-quantization
   *     error (max-code relative error ~6% -> log2 <= ~0.09, plus a smaller
   *     ALU-exp rounding term), the same order as the hybrid's LSE error; this
   *     is validated numerically against torch.logsumexp in
   *     tests/test_sageattn_v3.py.
   *
   * Rows at or beyond the logical sequence length are not written. */
  struct Arguments {
    float* lse_ptr = nullptr;
    int sequence = 0;   // logical seq_len_qo
    int heads = 0;      // num_heads_q (LSE row stride for the batch)
  };
  struct Params {
    float* lse_ptr = nullptr;
    int sequence = 0;
    int heads = 0;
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

public:
  static constexpr
  Params to_underlying_arguments(Arguments const &args, void * /* workspace */) {
    return Params{args.lse_ptr, args.sequence, args.heads};
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const&) {
    return true;
  }

private:
  // LSE store state, copied from Params (all zero when LSE is disabled).
  float *lse_ptr = nullptr;
  int lse_seq_len_qo = 0;
  int lse_num_heads_q = 0;

public:
  CUTLASS_HOST_DEVICE
  PureSparseFwdEpilogue(Params const& params_, SharedStorage& shared_)
      : shared(shared_),
        lse_ptr(params_.lse_ptr),
        lse_seq_len_qo(params_.sequence),
        lse_num_heads_q(params_.heads) {}

  template <bool SumIsReduced = false, typename QVCoord, typename FragSPRow>
  CUTLASS_DEVICE
  void
  operator()(TensorO2D const& O,        // Global O tensor: (q,v)
             FragA          & tArA,     // O accumulator:   (q,v)
             FragARow       & tA_max,   // Softmax row-wise max accumulator
             FragSPRow      & tA_sum,   // Softmax row-wise partial sum (per-lane, deferred hreduce)
             QVCoord          blk_qv,   // WG tile indices: (q,v)
             int              thr_id,   // Work-item ID
             float            v_scale = 1.0f, // Per-tensor V dequant scale (fp8 path)
             int              head_q = 0,     // Q head of this WG (LSE store)
             int              idx_b = 0,      // Batch of this WG (LSE store)
             const int*       head_map = nullptr) {  // slot -> original head (scatter)

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = [&]() -> decltype(auto) {
      if constexpr (SumIsReduced)
        return (tA_sum);
      else
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
    }();

    // Reduce k-blocks of A, A_max and A_sum across WG, if needed.
    auto [rA, rA_max, rA_sum, active] = reduce_A(tArA, tA_max, tA_sum_full, thr_id);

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

    /* Optional LSE store, before the sums are inverted below. Per the header
     * comment of this class: the true max m is maintained in tA_max in the
     * log2 exponent domain (the MAXBIAS fold is transient per panel), and the
     * reduced denominator rA_sum is sum_j exp2(qk_scale*s_ij - m), so
     *   lse = m + log2(sum) = rA_max + log2(rA_sum)
     * with no offset constant. The block-2D copy keeps the fragment,
     * accumulator and coordinate tensors (tOrO, rA, tOgO) in one
     * index space -- the property the O store below already relies on -- so
     * no reorder is needed here either. */
    if (lse_ptr != nullptr) {
      // Match the O-pointer's slot -> original-head remap so LSE lands in the
      // correct head's row of the packed [heads, S] array.
      int const o_head = head_map ? head_map[head_q] : head_q;
      int64_t const lse_base =
          int64_t(idx_b) * lse_num_heads_q * lse_seq_len_qo +
          int64_t(o_head) * lse_seq_len_qo;
      /* The v==0 fragment index of each row carries the store; the
       * transcendental must stay in the per-index form (a thread may own
       * more than one Q row in general fragment layouts). sycl::native::log2
       * is the hardware approximation (a few instructions): the accurate
       * sycl::log2 inlines ~2K instructions per unrolled store site and
       * measured +33 KB of kernel text, while its extra accuracy (~ulp) is
       * orders below the E2M1 P-quantization term this LSE carries anyway. */
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        auto coord = tOgO(i);
        // q_row is subgroup-uniform; without the broadcast IGC emits a SIMD16
        // scatter with a 2-GRF a64 address, which IGC 2.39 misencodes
        // (invalid Src1Length -> GPU hang) when allocated at r510-r511.
        int const q_row = group_broadcast(sg, int(get<0>(coord)), 0);
        if (int(get<1>(coord)) == 0 && q_row < lse_seq_len_qo) {
          lse_ptr[lse_base + q_row] =
              float(broadcast<0>(rA_max, rA, i)) +
              sycl::native::log2(float(broadcast<0>(rA_sum, rA, i)));
        }
      }
    }

    /* Complete softmax, dividing out sums. */
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA_sum.size(); i++)
      if constexpr (CollectiveMainloop::PerTensorScale)
        rA_sum(i) = ElementA(v_scale) / rA_sum(i);
      else
        rA_sum(i) = ElementA(1) / rA_sum(i);

    /* Fused rescale + reorder*/
    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < rA.size(); i++)
      tOrO(i) = static_cast<ElementO>(rA(i) * broadcast<0>(rA_sum, rA, i));
    copy(copy_o, tOrO, tOgO);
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


} // namespace cutlass::fmha::collective
