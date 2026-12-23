// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Forward epilogue of the transposed-QK dense Sage V3 FMHA
// (sage_v3_tqk_mainloop.hpp): optional log2 LSE store and the normalized O
// store, either from the F2-layout accumulator or, for BF16 output without LSE,
// directly from the mainloop's transposed registers (store_rows).
#pragma once

#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cutlass/cutlass.h"
#include "mha/xe_3/utils/mha_copy_slm.hpp"

namespace cutlass::fmha::collective {

using namespace cute;

// K-loop hook of the transposed-QK mainloop: the direct row store (used when
// `direct`, i.e. Epilogue::can_store_rows).
template <class Epilogue, class TensorO2D> struct TqkMainloopHook {
  Epilogue *epilogue;
  TensorO2D O;
  bool direct;
  CUTLASS_DEVICE void operator()(int) const {}
  template <class OT>
  CUTLASS_DEVICE void store_rows(OT const &ot, float l, int row) const {
    epilogue->store_rows(O, ot, l, row);
  }
};

template <class CollectiveMainloop, // Attention mainloop
          class TileShapeO_, // Shape of output tile, may be larger than P*V
                             // GEMM
          class TensorO_,    // 2D slice of global output tensor
          class TiledCopyO_ = void, // Optional TiledCopy for loading O
          XeStoreCachePolicy StoreCachePolicy_ = XeStoreCachePolicy::kDefault>
class TqkFwdEpilogue {

public:
  //
  // Type Aliases
  //
  using TiledMMAPV = typename CollectiveMainloop::TiledMMAPV;
  using TileShapePV = decltype(TiledMMAPV{}.tile_mnk());
  using TileShapeO = TileShapeO_;
  using SGPerWG = decltype(product(
      take<1, 4>(shape(typename TiledMMAPV::ThrLayoutVMNK{}))));

  using TensorO = TensorO_;
  using TensorO2D =
      decltype(TensorO_{}(append<rank_v<TensorO_>>(make_coord(_, _), 0)));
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
    return Int<(v_total_sg > v_avail_sg) ? cute::gcd(v_total_sg, v_avail_sg)
                                         : v_total_sg>{};
  }

  using SGTileShapeA = decltype(atuple_coshape(FragA{}.tv_layout()));
  using ReduceSGQ = decltype(cute::gcd(get<0>(SGTileShapeA{}), ReduceK{}));
  using ReduceSGV = decltype(reduce_sg_v_helper());
  using ReduceSGLayout =
      decltype(make_identity_layout(Shape<ReduceSGQ, ReduceSGV>{}));

  using SGTileShapeO =
      decltype(shape_div(take<0, 2>(SGTileShapeA{}), shape(ReduceSGLayout{})));

  using ReduceFragA = decltype(make_subgroup_tensor<ElementA>(
      make_layout(select<1, 0>(SGTileShapeO{}), Stride<E<1>, E<0>>{})));
  using ReduceFragARow = decltype(reduce<1>(ReduceFragA{}, sycl::plus<void>{}));

  static auto default_tiled_copy_O_helper() {
    if constexpr (ReduceK{} == _1{})
      return make_block_2d_copy_D<StoreCachePolicy_>(TiledMMAPV{}, TensorO2D{});
    else
      return make_block_2d_copy_D_subtiled<StoreCachePolicy_>(
          TiledMMAPV{}, ReduceFragA{}.tv_layout(), ReduceSGLayout{},
          TensorO2D{});
  }

  using DefaultTiledCopyO = decltype(default_tiled_copy_O_helper());
  using TiledCopyO =
      conditional_t<is_void_v<TiledCopyO_>, DefaultTiledCopyO, TiledCopyO_>;

  // Optional LSE store: when Arguments::lse_ptr is non-null, one float per
  // (head_q, q) row, the log2 of the sum of exp2(qk_scale * q_i . k_j) = rA_max
  // + log2(rA_sum). Rows at or beyond the logical sequence length are not
  // written.
  struct Arguments {
    float *lse_ptr = nullptr;
    int sequence = 0; // logical seq_len_qo
    int heads = 0;    // num_heads_q (LSE row stride for the batch)
  };
  using Params = Arguments;

  // Shared memory storage
  // Note sum/max tiles are padded to 16 elements, due to limitations in CuTe
  // block load infrastructure.
  using AlignedSGTileA_Q =
      C<((size<0>(SGTileShapeA{}) + intel::sg_size - 1) / intel::sg_size) *
        intel::sg_size>;

  struct SharedStorageNone {};
  struct SharedStorageReduceK {
    cute::array<ElementA, size(SGTileShapeA{}) * SGPerWG{}> a_data;
    cute::array<ElementA, AlignedSGTileA_Q{} * SGPerWG{}> a_sum_data,
        a_max_data;
  };

  using SharedStorage = conditional_t<(ReduceK{} > _1{}), SharedStorageReduceK,
                                      SharedStorageNone>;

private:
  SharedStorage &shared;

public:
  static constexpr Params to_underlying_arguments(Arguments const &args,
                                                  void * /* workspace */) {
    return args;
  }

  CUTLASS_HOST_DEVICE static bool can_implement(Arguments const &) {
    return true;
  }

private:
  // LSE store state, copied from Params (all zero when LSE is disabled).
  float *lse_ptr = nullptr;
  int lse_seq_len_qo = 0;
  int lse_num_heads_q = 0;

public:
  CUTLASS_HOST_DEVICE
  TqkFwdEpilogue(Params const &params_, SharedStorage &shared_)
      : shared(shared_), lse_ptr(params_.lse_ptr),
        lse_seq_len_qo(params_.sequence), lse_num_heads_q(params_.heads) {}

  // Transposed-QK hand-off without the F2 transpose: lane = row, ot[m] element
  // r = O[row][8m + r], l = row sum. Usable when the tile needs no LSE /
  // k-reduce and O rows are dword-aligned BF16 with unit d stride.
  CUTLASS_DEVICE bool can_store_rows(TensorO2D const &O) const {
    if constexpr (ReduceK{} != _1{} ||
                  !std::is_same_v<ElementO, cutlass::bfloat16_t>) {
      return false;
    } else {
      return lse_ptr == nullptr &&
             (reinterpret_cast<uintptr_t>(raw_pointer_cast(O.data())) & 3) ==
                 0 &&
             (int64_t(stride<0>(O)) & 1) == 0;
    }
  }
  // Each lane stores its row's 128 outputs (O / l rounded to BF16, as
  // operator()) in 8 32-B vector stores.
  template <class OT>
  CUTLASS_DEVICE void store_rows(TensorO2D const &O, OT const &ot, float l,
                                 int row) const {
    if (row >= int(size<0>(O)))
      return;
    float const inv = ElementA(1) / l;
    auto *dst = reinterpret_cast<uint32_t *>(
        raw_pointer_cast(O.data()) + int64_t(row) * int64_t(stride<0>(O)));
    CUTLASS_PRAGMA_UNROLL
    for (int c = 0; c < 8; ++c) {
      sycl::vec<uint32_t, 8> w;
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        auto const &a = ot[2 * c + j / 4];
        uint32_t const lo =
            static_cast<cutlass::bfloat16_t>(a[(2 * j) % 8] * inv).storage;
        uint32_t const hi =
            static_cast<cutlass::bfloat16_t>(a[(2 * j) % 8 + 1] * inv).storage;
        w[j] = lo | (hi << 16);
      }
      *reinterpret_cast<sycl::vec<uint32_t, 8> *>(dst + 8 * c) = w;
    }
  }

  template <bool SumIsReduced = false, typename QVCoord, typename FragSPRow>
  CUTLASS_DEVICE void
  operator()(TensorO2D const &O, // Global O tensor: (q,v)
             FragA &tArA,        // O accumulator:   (q,v)
             FragARow &tA_max,   // Softmax row-wise max accumulator
             FragSPRow &tA_sum,  // Softmax row-wise partial sum (per-lane,
                                 // deferred hreduce)
             QVCoord blk_qv,     // WG tile indices: (q,v)
             int thr_id,         // Work-item ID
             int head_q = 0,     // Q head of this WG (LSE store)
             int idx_b = 0) {    // Batch of this WG (LSE store)

    using namespace cute;
    using ElementA = typename FragA::element_type;
    auto tA_sum_full = [&]() -> decltype(auto) {
      if constexpr (SumIsReduced)
        return (tA_sum);
      else
        return reduce<0, ReduceMode::Horizontal>(tA_sum, sycl::plus<void>{});
    }();

    // Reduce k-blocks of A, A_max and A_sum across WG, if needed.
    auto [rA, rA_max, rA_sum, active] =
        reduce_A(tArA, tA_max, tA_sum_full, thr_id);

    /* Some subgroups may not have any work to do; if so, quit early. */
    if (!active)
      return;

    /* Tile output */
    Tensor cO = make_identity_tensor(O.shape());      // (q,v)
    Tensor gO = local_tile(cO, TileShapeO{}, blk_qv); // (q,v)

    /* Prepare slices */
    TiledCopyO copy_o{O};
    auto thr_copy_o = copy_o.get_slice(thr_id);

    auto tOrO = thr_copy_o.partition_sg_fragment_S(gO);
    auto tOgO = thr_copy_o.partition_D(gO);

    // LSE store, before the sums are inverted below.
    if (lse_ptr != nullptr) {
      int64_t const lse_base =
          int64_t(idx_b) * lse_num_heads_q * lse_seq_len_qo +
          int64_t(head_q) * lse_seq_len_qo;
      // The d == 0 fragment index of each row carries the store.
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < rA.size(); i++) {
        auto coord = tOgO(i);
        int const q_row = int(get<0>(coord));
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
  CUTLASS_DEVICE decltype(auto)
  reduce_A(FragA &tArA,       // O accumulator:   (q,v)
           FragARow &tA_max,  // Softmax row-wise max accumulator
           FragSPRow &tA_sum, // Softmax row-wise partial sum (per-lane)
           int thr_id) {      // Work-item ID

    using namespace sycl::ext::oneapi::this_work_item;

    if constexpr (ReduceK{} == _1{}) {
      return std::make_tuple(tArA, tA_max, tA_sum, true);
    } else {
      /* Identify A tile ID and k block for this subgroup. */
      auto thr_vak = group<1, 3>(TiledMMAPV{}.get_thr_layout_vmnk())
                         .get_flat_coord(assert_uniform(thr_id));
      auto a_tile = get<1>(thr_vak);
      auto k_blk = get<2>(thr_vak);

      /* Set up SLM tensors and partition A tiles among participating subgroups
       */
      auto shape_A =
          append(append(SGTileShapeA{}, ReduceK{}), SGPerWG{} / ReduceK{});
      auto shape_A_row =
          make_shape(get<0>(SGTileShapeO{}), shape(ReduceSGLayout{}), ReduceK{},
                     SGPerWG{} / ReduceK{});

      /* Physical layouts, with subtile modes broken out */
      auto sA_layout = group<2, 4>(
          flat_divide(make_ordered_layout(shape_A, Step<_1, _0, _2, _3>{}),
                      SGTileShapeO{}));
      auto sA_row_stride =
          make_stride(_1{}, make_stride(get<0>(shape_A_row), _0{}),
                      AlignedSGTileA_Q{}, AlignedSGTileA_Q{} * ReduceK{});
      auto sA_row_layout = make_layout(shape_A_row, sA_row_stride);

      /* Coordinate layouts, with subtile modes broken out */
      auto basis2 = make_basis_like(SGTileShapeO{});
      auto sA_coords = make_layout(
          append(SGTileShapeO{}, shape(ReduceSGLayout{})),
          append(basis2, product_each(zip(SGTileShapeO{}, basis2))));

      auto basis1 = make_basis_like(take<0, 1>(SGTileShapeO{}));
      auto sA_row_coords = make_layout(
          append(take<0, 1>(SGTileShapeO{}), shape(ReduceSGLayout{})),
          append(basis1, make_stride(get<0>(product_each(zip(
                                         take<0, 1>(SGTileShapeO{}), basis1))),
                                     _0{})));

      auto sA = make_tensor(make_smem_ptr<ElementA>(&shared.a_data),
                            sA_layout); // (q,v,rblk_dst,rblk_src,a_tile)
      auto sA_max = make_tensor(make_smem_ptr<ElementA>(&shared.a_max_data),
                                sA_row_layout); // (q,rblk_dst,rblk_src,a_tile)
      auto sA_sum = make_tensor(make_smem_ptr<ElementA>(&shared.a_sum_data),
                                sA_row_layout); // (q,rblk_dst,rblk_src,a_tile)

      /* Write my contributions to SLM. */
      copy_block_r2s(tA_max, sA_max(_, _, k_blk, a_tile), sA_row_coords);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);
      copy_block_r2s(tA_sum, sA_sum(_, _, k_blk, a_tile), sA_row_coords);
      copy_block_r2s(tArA, sA(_, _, _, k_blk, a_tile), sA_coords);

      bool active = (k_blk < size(ReduceSGLayout{})) ||
                    (ReduceK{} == size(ReduceSGLayout{})); // help compiler out

      /* Wait for maxima to be available, signal other data available */
      barrier_wait(ScopeWorkgroup, SemanticsAcquire | SemanticsWGMemory);
      barrier_arrive(ScopeWorkgroup, SemanticsRelease | SemanticsWGMemory);

      ReduceFragA rA;
      ReduceFragARow rA_sum, rA_max, rA_kmax[ReduceK{}];

      if (active) {
        /* Read A_max back from SLM and reduce. */
        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          copy_block_s2r(sA_max(_, k_blk, kr, a_tile), sA_row_coords(_, 0),
                         rA_kmax[kr]);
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
        /* Read A/A_sum back from SLM, align scaling to new maxima, and reduce.
         */
        clear(rA_sum);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragARow rA_sum_read;
          copy_block_s2r(sA_sum(_, k_blk, kr, a_tile), sA_row_coords(_, 0),
                         rA_sum_read);

          CUTLASS_PRAGMA_UNROLL
          for (int i = 0; i < rA_sum_read.size(); i++) {
            rA_sum(i) += rA_sum_read(i) * rA_kmax[kr](i);
          }
        }

        clear(rA);

        CUTLASS_PRAGMA_UNROLL
        for (int kr = 0; kr < ReduceK{}; kr++) {
          ReduceFragA rA_read;
          copy_block_s2r(sA(_, _, k_blk, kr, a_tile), sA_coords(_, _, 0),
                         rA_read);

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
