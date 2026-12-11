/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <cstdint>
#include <cstdlib>
#include <limits>

#include <sycl/sycl.hpp>
#include "../../register_policy.h"
#include "../../sycl_launch.h"
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/xe_mma_blockscaled_scale_traits.hpp"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/numeric_types.h"
#include "cutlass/platform/platform.h"
#include "cutlass/subbyte_reference.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/copy_traits_xe_load_store.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"
#include "cute/util/xe_split_barrier.hpp"

#include "../../namespace_config.h"
#include "../../utils.h"
#include "../mqa_logits_fp4.h"

using namespace cute;

namespace cutlass::gemm::collective {
  template <class ElementScale, class CopyOp, int SgMN, int SubgroupSize, class ScaleFragment, class ScaleTensor>
  CUTLASS_DEVICE static void
  fill_scalar_bdpas_scale_fragment(ScaleFragment &fragment,
                                   ScaleTensor const &scale_tensor,
                                   int mn_coord,
                                   int k_scale_base,
                                   int l_coord,
                                   int mn_extent,
                                   int k_scale_extent,
                                   int lane_id) {
    constexpr int AtomHeight = CopyOp::AtomHeight;
    constexpr int AtomWidth = CopyOp::AtomWidth;
    constexpr int BlockWidth = CopyOp::AtomWidth / CopyOp::BlockCount;
    constexpr int BlockSize = AtomHeight * BlockWidth;
    constexpr int ScaleTraitsSize = AtomHeight * AtomWidth / SubgroupSize;
    constexpr int ScaleTraitsNum = cute::ceil_div(SgMN, AtomWidth);

    CUTLASS_PRAGMA_UNROLL
    for (int tile = 0; tile < ScaleTraitsNum; ++tile) {
      CUTLASS_PRAGMA_UNROLL
      for (int v = 0; v < ScaleTraitsSize; ++v) {
        int const linear = lane_id + SubgroupSize * v;
        int const block = linear / BlockSize;
        int const block_offset = linear - block * BlockSize;
        int const mn_abs = mn_coord + tile * AtomWidth + block * BlockWidth + (block_offset % BlockWidth);
        int const k_scale_idx = k_scale_base + (block_offset / BlockWidth);
        bool const in_bounds = (mn_abs < mn_extent) && (k_scale_idx < k_scale_extent);
        fragment(v, tile, 0) = in_bounds ? scale_tensor(mn_abs, k_scale_idx, l_coord) : ElementScale(0);
      }
    }
  }
} // namespace cutlass::gemm::collective

namespace {

class mxfp4_policy_base {
 public:
  using WGTile = Shape<_256, _256, _32>;
  using SGLayout = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;
  using GmemTiledCopyA = void;
  using GmemTiledCopyB = void;
  using GmemTiledCopyD = void;
};

class w4a16_policy_m_32 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_32, _64, _64>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};

// Native 4-head paged decode: NextN tokens x 4 heads packed into the smallest
// BDPAS M tile (8/16/32) covering them, one 64-token page per work-group.
template <int NextN>
class w4a16_policy_h4_n64_k128 : public mxfp4_policy_base {
public:
  static constexpr int kM = NextN * 4 <= 8 ? 8 : (NextN * 4 <= 16 ? 16 : 32);
  using WGTile = Shape<Int<kM>, _64, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};

// Paged block_size=128 variant of w4a16_policy_m_32: N doubles 64->128 to
// match a 128-token page, and SGLayout's N-subgroup count doubles 4->8 in
// lockstep (sg_n stays 64/4=16 == 128/8=16). This keeps the per-work-item
// accumulator/scale-fragment footprint identical to the block_size=64 policy
// (no extra GRF pressure) and preserves threads_per_wg == kBlockKV, which the
// paged kernel relies on to map ThreadIdxY directly to the kv-column index.
class w4a16_policy_m_32_n_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_32, _128, _64>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};

class w4a16_policy_m_32_n_64_k_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_32, _64, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};

class w4a16_policy_m_32_n_128_k_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_32, _128, _128>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};

class w4a16_policy_m_64_n_64_k_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_64, _64, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};

class w4a16_policy_m_64_n_128_k_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_64, _128, _128>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};

// Head-merged policy (M 32->64): used by paged fp4 (N capped at block_size=64).
class w4a16_policy_m_64 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_64, _64, _64>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};

// Head-merged + wide-N policy (M 32->64, N 64->256): used by non-paged fp4.
// 128 threads (SGLayout 1x8x1), 2 kv columns per work-item.
class w4a16_policy_n_256 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_64, _256, _64>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};

// H64 policy with an N128/K128 tile and four N-subgroups.
class w4a16_policy_h64_n_128 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_64, _128, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


// H32 policy with an N256/K128 tile and four N-subgroups.
class w4a16_policy_h32_n_256 : public mxfp4_policy_base {
 public:
  using WGTile = Shape<_32, _256, _128>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


using ElementType  = cutlass::mx_float4_t<float_e2m1_t>;
using ElementInput = typename ElementType::DataType;
using ElementScale = typename ElementType::ScaleFactorType;

// ============================================================================
// Non-Paged Prefill Kernel (mqa_logits_fp4_xe3p)
// ============================================================================
template <typename MqaPolicy_ = w4a16_policy_h64_n_128>
class mqa_logits_fp4_xe3p_kernel_t {
 public:
  using MMAOperation = XE_BDPAS_TT<8, float, ElementInput>;
  // The default H64 policy is head-merged N128/K128; resident specializations
  // may select the exact H32 N256/K128 policy.
  using MqaPolicy    = MqaPolicy_;
  using WGTile       = typename MqaPolicy::WGTile;
  using SGLayout     = typename MqaPolicy::SGLayout;

  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;

  static constexpr int64_t kBlockHeads    = get<0>(typename MqaPolicy::WGTile{});  // 64
  static constexpr int64_t kBlockKV       = get<1>(typename MqaPolicy::WGTile{});  // 512
  static constexpr int64_t mma_k_tile     = get<2>(typename MqaPolicy::WGTile{});  // 128
  static constexpr int64_t kScaleGroup    = 32;
  static constexpr int64_t threads_per_wg = size(MMA{});
  static constexpr int64_t subgroup_size  = 16;
  static constexpr int64_t sg_nums_m = get<1>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_nums_n = get<2>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_nums_k = get<3>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_m = ceil_div(kBlockHeads, sg_nums_m);
  static constexpr int64_t sg_n = ceil_div(kBlockKV,    sg_nums_n);
  static constexpr int64_t sg_k = ceil_div(mma_k_tile,  sg_nums_k);
  static constexpr int64_t mma_k = get<2>(typename MMA::Shape_MNK{});
  // int-typed mirrors for CUTLASS scale-copy templates (they take `int`).
  static constexpr int i_sg_m = static_cast<int>(sg_m);
  static constexpr int i_sg_n = static_cast<int>(sg_n);
  static constexpr int i_sg_k = static_cast<int>(sg_k);
  static constexpr int i_scale_group = static_cast<int>(kScaleGroup);

  using ScaleCopyA = typename cutlass::gemm::collective::ScaleCopyTraits<
      ElementScale, ceil_div(sg_k, kScaleGroup), sg_m>::Type;
  using ScaleCopyB = typename cutlass::gemm::collective::ScaleCopyTraits<
      ElementScale, ceil_div(sg_k, kScaleGroup), sg_n>::Type;

  static constexpr int64_t scale_fragment_size_a =
      ScaleCopyA::AtomHeight * ScaleCopyA::AtomWidth / subgroup_size;
  static constexpr int64_t scale_fragment_size_b =
      ScaleCopyB::AtomHeight * ScaleCopyB::AtomWidth / subgroup_size;
  static constexpr int64_t scale_fragment_count_a =
      ceil_div(sg_m, ScaleCopyA::AtomWidth);
  static constexpr int64_t scale_fragment_count_b =
      ceil_div(sg_n, ScaleCopyB::AtomWidth);

  using ScaleBlockShapeA = Shape<
      Int<ScaleCopyA::AtomHeight>,
      Int<ScaleCopyA::AtomWidth / ScaleCopyA::BlockCount>>;
  using ScaleBlockShapeB = Shape<
      Int<ScaleCopyB::AtomHeight>,
      Int<ScaleCopyB::AtomWidth / ScaleCopyB::BlockCount>>;

  class Params {
   public:
    const ElementInput* q_ptr;   // [seq_len, heads, index_dim] packed FP4
    // MN-major repacked q scales: [seq_len, num_scale_k, heads_padded] UE8M0.
    const ElementScale* q_sf_ptr;
    const ElementInput* kv_ptr;  // [seq_len_kv, index_dim] packed FP4
    // MN-major repacked kv scales: [num_scale_k, nkv_padded] UE8M0.
    const ElementScale* kv_sf_ptr;
    const float*        weights_ptr; // [seq_len, heads]
    const int32_t*      ks_ptr;      // [seq_len]
    const int32_t*      ke_ptr;      // [seq_len]
    float*              out_ptr;     // [seq_len, seq_len_kv]
    int64_t seq_len;
    int64_t heads;
    int64_t index_dim;
    int64_t seq_len_kv;
    int64_t heads_padded;  // round_up(heads, 64): MN-major q scale pitch
    int64_t nkv_padded;    // round_up(seq_len_kv, 64): MN-major kv scale pitch
  };

  template <class ScaleFragment, class ScaleTensor, class CopyOp, int64_t SgMN>
  CUTLASS_DEVICE static void fill_scale_fragment(
      ScaleFragment& fragment,
      ScaleTensor const& scale_tensor,
      int64_t mn_coord,
      int64_t k_scale_base,
      int64_t mn_extent,
      int64_t k_scale_extent,
      int lane_id) {
    cutlass::gemm::collective::fill_scalar_bdpas_scale_fragment<
        ElementScale, CopyOp, SgMN, subgroup_size>(
        fragment,
        scale_tensor,
        mn_coord,
        k_scale_base,
        0,
        mn_extent,
        k_scale_extent,
        lane_id);
  }

  CUTLASS_DEVICE
  void operator()(const Params& p, char* smem_buf) const {
    const int64_t num_scale_k = p.index_dim / kScaleGroup;

    auto kv_tensor = make_tensor(
        p.kv_ptr,
        make_layout(
            make_shape(p.seq_len_kv, p.index_dim),
            make_stride(p.index_dim, _1{})));

    auto weights_tensor = make_tensor(
        p.weights_ptr,
        make_layout(
            make_shape(p.seq_len, p.heads),
            make_stride(p.heads, _1{})));
    auto ks_tensor = make_tensor(
        p.ks_ptr, make_layout(make_shape(p.seq_len), make_stride(_1{})));
    auto ke_tensor = make_tensor(
        p.ke_ptr, make_layout(make_shape(p.seq_len), make_stride(_1{})));
    auto out_tensor = make_tensor(
        p.out_ptr,
        make_layout(
            make_shape(p.seq_len, p.seq_len_kv),
            make_stride(p.seq_len_kv, _1{})));

    // WG scheduling swizzle: kv_block is the fast-varying grid.x, q_token the
    // slow grid.y. Consecutive workgroups (X-fastest linear dispatch) then share
    // the same Q token while sweeping all kv_blocks, keeping that token's Q
    // resident in L1/L2 so it is loaded from HBM once instead of grid.y times.
    // (KV is only ~1MB total and stays L2-resident regardless.)
    const auto kv_super_block_idx = int(BlockIdxX());
    const auto q_token_idx        = int(BlockIdxY());
    const auto local_id          = int(ThreadIdxY());

    // Explicit byte offset avoids subbyte pointer arithmetic ambiguity when
    // slicing packed FP4 tensors for Q tokens beyond index 0.
    const uint8_t* q_token_base_u8 =
        reinterpret_cast<const uint8_t*>(p.q_ptr) +
        static_cast<int64_t>(q_token_idx) * p.heads * (p.index_dim / 2);
    auto curr_q_tensor = make_tensor(
        reinterpret_cast<const ElementInput*>(q_token_base_u8),
        make_layout(
            make_shape(p.heads, p.index_dim),
            make_stride(p.index_dim, _1{})));

    // MN-major scale tensors (M/N leftmost unit stride) so the main loop can use
    // the CUTLASS hardware 2D block-load path instead of per-lane scalar gather.
    const ElementScale* q_sf_mn_base =
        p.q_sf_ptr + q_token_idx * num_scale_k * p.heads_padded;
    auto q_sf_mn_tensor = make_tensor(
        q_sf_mn_base,
        make_layout(
            make_shape(p.heads, num_scale_k, Int<1>{}),
            make_stride(_1{}, p.heads_padded, Int<0>{})));
    auto kv_sf_mn_tensor = make_tensor(
        p.kv_sf_ptr,
        make_layout(
            make_shape(p.seq_len_kv, num_scale_k, Int<1>{}),
            make_stride(_1{}, p.nkv_padded, Int<0>{})));

    Tensor curr_weights_tensor = weights_tensor(q_token_idx, _);
    Tensor curr_out_tensor     = out_tensor(q_token_idx, _);
    int32_t ks = ks_tensor(q_token_idx);
    int32_t ke = ke_tensor(q_token_idx);

    const int64_t kv_super_start = kv_super_block_idx * kBlockKV;
    if (kv_super_start >= p.seq_len_kv) return;
    const int64_t kv_super_end = cute::min(kv_super_start + kBlockKV, p.seq_len_kv);

    // Invalid output is initialized by the launcher when cleaning is requested.
    if (ks >= ke || ke <= kv_super_start || ks >= kv_super_end) {
      return;
    }

    auto mma     = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);

    Tensor cQ  = make_identity_tensor(curr_q_tensor.shape());
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    Tensor gQ  = local_tile(cQ,  select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV0 = local_tile(cKV, select<1, 2>(wg_tile),
        make_coord(kv_super_block_idx, _));

    auto copy_q  = make_block_2d_copy_A(mma, curr_q_tensor);
    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_q  = copy_q.get_slice(local_id);
    auto thr_copy_kv = copy_kv.get_slice(local_id);

    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
    Tensor tAgA = thr_copy_q.partition_S(gQ);

    auto tCrB = thr_mma.partition_sg_fragment_B(gKV0(_, _, 0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV0(_, _, 0));
    Tensor tBgB0 = thr_copy_kv.partition_S(gKV0);

    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));

    // Coordinate tensor: maps each C fragment element (i,j,k) to its global
    // (head_local, kv_col_local) within the WGTile. Needed because wide-N gives
    // each work-item multiple kv columns (MMA N-repeat = size<2>(tCrC)).
    Tensor cC   = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);

    auto prefetch_q  = make_block_2d_prefetch(copy_q);
    auto thr_prefetch_q  = prefetch_q.get_slice(local_id);
    auto pAgA = thr_prefetch_q.partition_S(gQ);

    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);
    auto pBgB0 = thr_prefetch_kv.partition_S(gKV0);

    // Hardware 2D block-load of MXFP4 scales (replaces per-lane scalar gather).
    // Each subgroup independently 2D-loads its own scale slice, addressed via the
    // copy iterator's coord (set per M/N tile below).
    const int64_t k_tile_count_sc = ceil_div(p.index_dim, mma_k_tile);
    auto scale_copy_q = cutlass::gemm::collective::make_scaled_copy<
        void, ElementScale, i_sg_m, i_sg_k, i_scale_group>(
        q_sf_mn_tensor, 0, 0, static_cast<int>(k_tile_count_sc));
    auto tiled_copy_q_sf = get<0>(scale_copy_q);
    auto copy_iter_q_sf  = get<1>(scale_copy_q);
    auto frag_q_sf       = get<2>(scale_copy_q);
    auto scale_copy_kv = cutlass::gemm::collective::make_scaled_copy<
        void, ElementScale, i_sg_n, i_sg_k, i_scale_group>(
        kv_sf_mn_tensor, 0, 0, static_cast<int>(k_tile_count_sc));
    auto tiled_copy_kv_sf = get<0>(scale_copy_kv);
    auto copy_iter_kv_sf  = get<1>(scale_copy_kv);
    auto frag_kv_sf       = get<2>(scale_copy_kv);
    using scale_a_vec_t = intel::vector_t<ElementScale, decltype(size(frag_q_sf))::value>;
    using scale_b_vec_t = intel::vector_t<ElementScale, decltype(size(frag_kv_sf))::value>;

    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrB.shape()))::value,
        mma_k,
        kScaleGroup,
        ScaleBlockShapeA,
        ScaleBlockShapeB>();
    auto scale_m_offsets  = get<0>(scale_offsets);
    auto scale_n_offsets  = get<1>(scale_offsets);
    auto scale_ak_offsets = get<2>(scale_offsets);
    auto scale_bk_offsets = get<3>(scale_offsets);

    float* weights_smem = reinterpret_cast<float*>(smem_buf);

    const int prefetch_dist    = 3;
    const int64_t head_tile_count = ceil_div(p.heads, kBlockHeads);
    const int64_t k_tile_count    = ceil_div(p.index_dim, mma_k_tile);
    const SPIRVScope barrier_scope = ScopeWorkgroup;

    const int subgroup_id = static_cast<int>(local_id / subgroup_size);

    // KV (N) scale coord is invariant across head/k tiles; set the copy iterator
    // base once. M (head) coord is set per head_tile below.
    const int64_t n_coord_sc = kv_super_start + (subgroup_id % sg_nums_n) * sg_n;
    copy_iter_kv_sf.data().coord_ = {static_cast<int>(n_coord_sc), 0, 0};

    // Wide-N: each work-item owns size<2>(tCrC) kv columns. Accumulate one
    // output per owned column across all head tiles.
    constexpr int kNCols = decltype(size<2>(tCrC))::value;
    float output[kNCols];
    CUTE_UNROLL
    for (int k = 0; k < kNCols; k++) output[k] = 0.0f;

    for (int64_t head_tile = 0; head_tile < head_tile_count; head_tile++) {
      int64_t k_tile_prefetch = 0;
      clear(tCrC);

      // Prepare one independent hardware payload per data/prefetch atom
      // at K=0, then advance coordinates instead of rebuilding them per load.
      auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, head_tile, 0));
      auto prepared_kv = prepare_payloads(copy_kv, tBgB0(_, _, _, 0));
      auto prepared_prefetch_q = prepare_payloads(prefetch_q, pAgA(_, _, _, head_tile, 0));
      auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB0(_, _, _, 0));
      constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

      // MXFP scale copies also derive from Xe2DLoadTraitsBase. Their K axis
      // counts scale groups, not packed data bytes or logical K elements.
      copy_iter_q_sf.data().coord_ = {static_cast<int>(head_tile * kBlockHeads), 0, 0};
      auto prepared_q_sf = prepare_payloads(tiled_copy_q_sf, copy_iter_q_sf(_, _, _, 0));
      auto prepared_kv_sf = prepare_payloads(tiled_copy_kv_sf, copy_iter_kv_sf(_, _, _, 0));
      constexpr auto scale_k_payload_step =
          make_coord(_0{}, Int<ceil_div(sg_k, kScaleGroup)>{}, _0{});

      // Load weights for this head tile into SLM
      barrier_arrive(barrier_scope);
      barrier_wait(barrier_scope);

      if (local_id < kBlockHeads) {
        const int64_t head_idx = head_tile * kBlockHeads + local_id;
        weights_smem[local_id] =
            head_idx < p.heads ? curr_weights_tensor(head_idx) : 0.0f;
      }

      barrier_arrive(barrier_scope);
      barrier_wait(barrier_scope);

      // Prefetch initial tiles
      CUTE_UNROLL
      for (; k_tile_prefetch < prefetch_dist && k_tile_prefetch < k_tile_count;
           k_tile_prefetch++) {
        prefetch(prefetch_q, prepared_prefetch_q);
        prefetch(prefetch_kv, prepared_prefetch_kv);
        prepared_prefetch_q += k_payload_step;
        prepared_prefetch_kv += k_payload_step;
      }

      // Main k_tile loop
      for (int64_t k_tile = 0; k_tile < k_tile_count;
           k_tile++, k_tile_prefetch++) {
        barrier_arrive(barrier_scope);

        // Hardware 2D block-load of MXFP4 scales (MN-major scratch buffers).
        copy(tiled_copy_q_sf, prepared_q_sf, frag_q_sf);
        prepared_q_sf += scale_k_payload_step;

        if (k_tile_prefetch < k_tile_count) {
          prefetch(prefetch_q, prepared_prefetch_q);
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_q += k_payload_step;
          prepared_prefetch_kv += k_payload_step;
        }

        copy(tiled_copy_kv_sf, prepared_kv_sf, frag_kv_sf);
        prepared_kv_sf += scale_k_payload_step;

        copy(copy_q, prepared_q, tArA);
        copy(copy_kv, prepared_kv, tBrB);
        prepared_q += k_payload_step;
        prepared_kv += k_payload_step;
        reorder(tBrB, tCrB);
        reorder(tArA, tCrA);

        Tensor scale_a_view = make_tensor(
            recast<scale_a_vec_t>(frag_q_sf).data(),
            make_layout(
                Shape<_1, decltype(size<1>(tCrA.shape())), _1>{},
                Stride<_1, _0, _0>{}));
        Tensor scale_b_view = make_tensor(
            recast<scale_b_vec_t>(frag_kv_sf).data(),
            make_layout(
                Shape<_1, decltype(size<1>(tCrB.shape())), _1>{},
                Stride<_1, _0, _0>{}));

        gemm(
            mma,
            make_zip_tensor(tCrA, scale_a_view, scale_m_offsets, scale_ak_offsets),
            make_zip_tensor(tCrB, scale_b_view, scale_n_offsets, scale_bk_offsets),
            tCrC);

        barrier_wait(barrier_scope);
      }

      // Cache this wi's per-head weights into registers ONCE. The head index
      // depends only on (i, j), not on the kv column k, so the same weights are
      // reused across all kNCols columns; loading them once turns the per-column
      // SLM reads into one read per head. Kept column-outer (output[k] are the
      // only live accumulators, same register pressure).
      constexpr int kEpiM0 = decltype(size<0>(tCrC))::value;
      constexpr int kEpiM1 = decltype(size<1>(tCrC))::value;
      float w_reg[kEpiM0][kEpiM1];
      CUTE_UNROLL
      for (int i = 0; i < kEpiM0; i++) {
        CUTE_UNROLL
        for (int j = 0; j < kEpiM1; j++) {
          w_reg[i][j] = weights_smem[get<0>(tCcC(i, j, 0))];
        }
      }

      // Epilogue: ReLU -> weight -> accumulate (per owned kv column).
      CUTE_UNROLL
      for (int k = 0; k < kNCols; k++) {
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; i++) {
          CUTE_UNROLL
          for (int j = 0; j < kEpiM1; j++) {
            float v = tCrC(i, j, k) > 0.0f ? tCrC(i, j, k) : 0.0f;
            output[k] += v * w_reg[i][j];
          }
        }
      }
    }

    // Each thread writes each of its owned KV positions.
    CUTE_UNROLL
    for (int k = 0; k < kNCols; k++) {
      const int64_t col_local = get<1>(tCcC(0, 0, k));
      const int64_t kv_index  = kv_super_start + col_local;
      if (kv_index < p.seq_len_kv && kv_index >= ks && kv_index < ke) {
        curr_out_tensor(kv_index) = output[k];
      }
    }
  }
};

// H32/H64 D128 nonpaged specialization: one packed K128 Q fragment per
// subgroup, resident across the N sweep. The exact M policy avoids padded
// Q-head reads.
template <typename MqaPolicy, bool kStreamOut = false>
class mqa_logits_fp4_resident_q_kernel_t
    : public mqa_logits_fp4_xe3p_kernel_t<MqaPolicy> {
 public:
  using Baseline = mqa_logits_fp4_xe3p_kernel_t<MqaPolicy>;
  // The host constructs the default baseline's Params. Keep that exact common
  // type across policy specializations; only the compile-time MMA tile differs.
  using Params = typename mqa_logits_fp4_xe3p_kernel_t<>::Params;
  using MMA = typename Baseline::MMA;
  using ScaleBlockShapeA = typename Baseline::ScaleBlockShapeA;
  using ScaleBlockShapeB = typename Baseline::ScaleBlockShapeB;
  using Baseline::i_scale_group;
  using Baseline::i_sg_k;
  using Baseline::i_sg_m;
  using Baseline::i_sg_n;
  using Baseline::kBlockHeads;
  using Baseline::kBlockKV;
  using Baseline::kScaleGroup;
  using Baseline::mma_k;
  using Baseline::mma_k_tile;
  using Baseline::sg_nums_k;
  using Baseline::sg_nums_m;
  using Baseline::sg_nums_n;
  using Baseline::sg_n;
  using Baseline::subgroup_size;
  using Baseline::threads_per_wg;
  static_assert(
      ((kBlockHeads == 64 && kBlockKV == 128) ||
       (kBlockHeads == 32 && kBlockKV == 256)) &&
      mma_k_tile == 128);
  static_assert(sg_nums_m == 1 && sg_nums_n == 4 && sg_nums_k == 1);
  static_assert(threads_per_wg == 64 && mma_k == 64 && kScaleGroup == 32);

  CUTLASS_DEVICE
  void operator()(const Params& p, char* /*smem_buf*/) const {
    const int64_t q_token_idx = BlockIdxX();
    const int64_t kv_splits = GridDimY();
    // Swizzle KV split per 32-WG group so 4 XeCores share one KV split in L1/L2
    // while consecutive groups spread across the L2 in parallel.
    const int64_t kv_split_idx =
        (kv_splits > 1) ? ((int64_t(BlockIdxY()) + (q_token_idx >> 5)) % kv_splits) : 0;
    const int local_id = int(ThreadIdxY());
    float* row_out = p.out_ptr + q_token_idx * p.seq_len_kv;
    int64_t valid_begin = cute::max(int64_t(p.ks_ptr[q_token_idx]), int64_t(0));
    int64_t valid_end = cute::min(int64_t(p.ke_ptr[q_token_idx]), p.seq_len_kv);
    if (kv_splits > 1) {
      const int64_t total_tiles = ceil_div(p.seq_len_kv, kBlockKV);
      const int64_t tiles_per_split = ceil_div(total_tiles, kv_splits);
      const int64_t split_begin = kv_split_idx * tiles_per_split * kBlockKV;
      const int64_t split_end = cute::min(split_begin + tiles_per_split * kBlockKV, p.seq_len_kv);
      valid_begin = cute::max(valid_begin, split_begin);
      valid_end = cute::min(valid_end, split_end);
    }

    // The launcher handles optional -inf initialization; no clean flag in kernel.
    if (valid_begin >= valid_end) return;

    const int64_t first_n = (valid_begin / kBlockKV) * kBlockKV;

    // Packed pointer offsets are bytes: token t starts at t*heads*(D/2).
    const uint8_t* q_token_base_u8 = reinterpret_cast<const uint8_t*>(p.q_ptr) +
        q_token_idx * p.heads * (p.index_dim / 2);
    auto curr_q_tensor = make_tensor(
        reinterpret_cast<const ElementInput*>(q_token_base_u8),
        make_layout(make_shape(p.heads, p.index_dim), make_stride(p.index_dim, _1{})));
    auto kv_tensor = make_tensor(
        p.kv_ptr,
        make_layout(make_shape(p.seq_len_kv, p.index_dim), make_stride(p.index_dim, _1{})));
    const int64_t num_scale_k = p.index_dim / kScaleGroup;
    auto kv_sf_mn_tensor = make_tensor(
        p.kv_sf_ptr,
        make_layout(make_shape(p.seq_len_kv, num_scale_k, _1{}),
                    make_stride(_1{}, p.nkv_padded, _0{})));

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    const int lane_id = local_id % subgroup_size;
    const int subgroup_id = local_id / subgroup_size;
    Tensor cQ = make_identity_tensor(curr_q_tensor.shape());
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(first_n / kBlockKV, _));

    // One owning fragment covers D128 with two native K64 BDPAS steps.
    auto tCrA0 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    static_assert(decltype(size<2>(tCrA0.shape()))::value == 2);
    constexpr int kMBlocks32 = kBlockHeads / 32;
    static_assert(kBlockHeads % 32 == 0);
    auto frag_q_sf0 = make_tensor<ElementScale>(
        Layout<Shape<Int<Baseline::scale_fragment_size_a>, Int<Baseline::scale_fragment_count_a>, _1>>{});
    {
      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
      copy(copy_q, prepared_q, tArA);
      // Direct coalesced uint32_t loads from raw packed [seq_len, heads] int32 q_scale.
      const uint32_t* q_sf_u32 =
          reinterpret_cast<const uint32_t*>(p.q_sf_ptr) + q_token_idx * kBlockHeads;
      CUTE_UNROLL
      for (int mb = 0; mb < kMBlocks32; ++mb) {
        const uint32_t qa0 = q_sf_u32[mb * 32 + lane_id];
        const uint32_t qa1 = q_sf_u32[mb * 32 + 16 + lane_id];
        CUTE_UNROLL
        for (int kg = 0; kg < 4; ++kg) {
          frag_q_sf0(mb * 8 + 2 * kg, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa0 >> (kg * 8)));
          frag_q_sf0(mb * 8 + 2 * kg + 1, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa1 >> (kg * 8)));
        }
      }
      reorder(tArA, tCrA0);
    } // The raw Q copy fragment is dead before the N loop.

    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
    Tensor tBgB = thr_copy_kv.partition_S(gKV);
    auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));

    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);
    Tensor pBgB = thr_prefetch_kv.partition_S(gKV);
    // This payload is prepared independently, not copied from the demand
    // payload (payload copies would alias hardware address-payload handles).
    auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
    constexpr auto next_n_step = make_coord(Int<kBlockKV>{}, _0{});
    // One K128 tile covers D128. Only N advances.
    prefetch(prefetch_kv, prepared_prefetch_kv);

    auto scale_copy_kv = cutlass::gemm::collective::make_scaled_copy<
        void, ElementScale, i_sg_n, i_sg_k, i_scale_group>(kv_sf_mn_tensor, 0, 0, 1);
    auto tiled_copy_kv_sf = get<0>(scale_copy_kv);
    auto copy_iter_kv_sf = get<1>(scale_copy_kv);
    auto frag_kv_sf = get<2>(scale_copy_kv);
    copy_iter_kv_sf.data().coord_ = {
        static_cast<int>(first_n + (subgroup_id % sg_nums_n) * sg_n), 0, 0};
    auto prepared_kv_sf = prepare_payloads(tiled_copy_kv_sf, copy_iter_kv_sf(_, _, _, 0));
    constexpr auto next_scale_n_step = make_coord(Int<kBlockKV>{}, _0{}, _0{});
    using scale_a_vec_t = intel::vector_t<ElementScale, decltype(size(frag_q_sf0))::value>;
    using scale_b_vec_t = intel::vector_t<ElementScale, decltype(size(frag_kv_sf))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA0.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrB.shape()))::value,
        mma_k, kScaleGroup, ScaleBlockShapeA, ScaleBlockShapeB>();
    auto scale_m_offsets = get<0>(scale_offsets);
    auto scale_n_offsets = get<1>(scale_offsets);
    auto scale_ak_offsets = get<2>(scale_offsets);
    auto scale_bk_offsets = get<3>(scale_offsets);
    Tensor scale_a_view0 = make_tensor(
        recast<scale_a_vec_t>(frag_q_sf0).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrA0.shape())), _1>{}, Stride<_1, _0, _0>{}));
    Tensor scale_b_view = make_tensor(
        recast<scale_b_vec_t>(frag_kv_sf).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{}, Stride<_1, _0, _0>{}));

    Tensor tCrC0 = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor tCrC1 = make_fragment_like(tCrC0);
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int kNCols = decltype(size<2>(tCrC0))::value;
    constexpr int kEpiM0 = decltype(size<0>(tCrC0))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC0))::value;
    static_assert(kNCols == kBlockKV / (sg_nums_n * subgroup_size));
    static_assert(kEpiM0 * kEpiM1 == kBlockHeads);

    // Load row weights directly into registers after Q copy temporaries die.
    // Reuse across all N tiles; no SLM staging or workgroup barrier is needed.
    float w_reg[kEpiM0][kEpiM1];
    CUTE_UNROLL
    for (int i = 0; i < kEpiM0; ++i) {
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        w_reg[i][j] = p.weights_ptr[
            q_token_idx * p.heads + get<0>(tCcC(i, j, 0))];
      }
    }

    constexpr int32_t kBlockKV32 = static_cast<int32_t>(kBlockKV);
    const int32_t valid_begin32 = static_cast<int32_t>(valid_begin);
    const int32_t valid_end32 = static_cast<int32_t>(valid_end);
    const int32_t first_n32 = static_cast<int32_t>(first_n);
    const int32_t full_begin32 = (valid_begin32 == first_n32) ? first_n32 : first_n32 + kBlockKV32;
    const int32_t full_end32 = (valid_end32 / kBlockKV32) * kBlockKV32;

    int32_t col_off[kNCols];
    float* out_col[kNCols];
    CUTE_UNROLL
    for (int k = 0; k < kNCols; ++k) {
      col_off[k] = static_cast<int32_t>(get<1>(tCcC(0, 0, k)));
      out_col[k] = row_out + static_cast<int64_t>(first_n32) + col_off[k];
    }

    auto issue_compute = [&](int32_t n, auto& c_dst, auto has_next_tag, int32_t step_limit32) {
      constexpr bool kAlwaysHasNext = decltype(has_next_tag)::value;
      const bool has_next_n = kAlwaysHasNext || ((n + kBlockKV32) < step_limit32);

      if (has_next_n) {
        prepared_prefetch_kv += next_n_step;
        prefetch(prefetch_kv, prepared_prefetch_kv);
      }
      copy(tiled_copy_kv_sf, prepared_kv_sf, frag_kv_sf);
      copy(copy_kv, prepared_kv, tBrB);
      reorder(tBrB, tCrB);
      gemm(mma.without_acc(),
           make_zip_tensor(tCrA0, scale_a_view0, scale_m_offsets, scale_ak_offsets),
           make_zip_tensor(tCrB, scale_b_view, scale_n_offsets, scale_bk_offsets),
           c_dst);
      if (has_next_n) {
        prepared_kv += next_n_step;
        prepared_kv_sf += next_scale_n_step;
      }
    };

    auto issue_epilogue = [&](int32_t n, auto const& c_src, auto is_full_tag) {
      constexpr bool kIsFull = decltype(is_full_tag)::value;
      CUTE_UNROLL
      for (int k = 0; k < kNCols; ++k) {
        float acc0 = 0.0f, acc1 = 0.0f;
        CUTE_UNROLL
        for (int j = 0; j < kEpiM1; ++j) {
          CUTE_UNROLL
          for (int i = 0; i < kEpiM0; i += 2) {
            acc0 = sycl::fma(sycl::fmax(c_src(i + 0, j, k), 0.0f), w_reg[i + 0][j], acc0);
            acc1 = sycl::fma(sycl::fmax(c_src(i + 1, j, k), 0.0f), w_reg[i + 1][j], acc1);
          }
        }
        const float output = acc0 + acc1;
        if constexpr (kIsFull) {
          if constexpr (kStreamOut) {
            cute::XE_STORE<float, float, cute::XeStoreCachePolicy::kUC_UC_UC>::copy(
                output, *out_col[k]);
          } else {
            *out_col[k] = output;
          }
        } else {
          const int32_t kv_index = n + col_off[k];
          if (kv_index >= valid_begin32 && kv_index < valid_end32) {
            *out_col[k] = output;
          }
        }
        out_col[k] += kBlockKV32;
      }
    };

    auto seek_kv = [&](int32_t delta_kv, int32_t delta_out) {
      prepared_kv += make_coord(delta_kv, _0{});
      prepared_prefetch_kv += make_coord(delta_kv, _0{});
      prepared_kv_sf += make_coord(delta_kv, _0{}, _0{});
      CUTE_UNROLL
      for (int k = 0; k < kNCols; ++k) {
        out_col[k] += delta_out;
      }
    };

    // Runs tCrC0/tCrC1 ping-pong over full tiles [r_begin, r_end).
    // Precondition: prepared_* and out_col point to r_begin.
    // Postcondition: prepared_* point to r_end - kBlockKV32; out_col points to r_end.
    auto run_full_range = [&](int32_t r_begin, int32_t r_end) {
      issue_compute(r_begin, tCrC0, cute::false_type{}, r_end);
      int32_t n = r_begin + kBlockKV32;
      for (; n + kBlockKV32 < r_end; n += 2 * kBlockKV32) {
        issue_compute(n, tCrC1, cute::true_type{}, r_end);
        issue_epilogue(n - kBlockKV32, tCrC0, cute::true_type{});
        issue_compute(n + kBlockKV32, tCrC0, cute::false_type{}, r_end);
        issue_epilogue(n, tCrC1, cute::true_type{});
      }
      if (n < r_end) {
        issue_compute(n, tCrC1, cute::false_type{}, r_end);
        issue_epilogue(n - kBlockKV32, tCrC0, cute::true_type{});
        issue_epilogue(n, tCrC1, cute::true_type{});
      } else {
        issue_epilogue(r_end - kBlockKV32, tCrC0, cute::true_type{});
      }
    };

    if (first_n32 < full_begin32) {
      issue_compute(first_n32, tCrC0, cute::false_type{}, valid_end32);
      issue_epilogue(first_n32, tCrC0, cute::false_type{});
    }
    if (full_begin32 < full_end32) {
      const int32_t full_tiles = (full_end32 - full_begin32) / kBlockKV32;
      (void)full_tiles;
      run_full_range(full_begin32, full_end32);
      if (full_end32 < valid_end32) {
        seek_kv(kBlockKV32, 0);
        prefetch(prefetch_kv, prepared_prefetch_kv);
      }
    }
    if (full_end32 < valid_end32 && full_end32 >= full_begin32) {
      issue_compute(full_end32, tCrC0, cute::false_type{}, valid_end32);
      issue_epilogue(full_end32, tCrC0, cute::false_type{});
    }
  }
};

// H4 D128 nonpaged specialization: pack 16 query tokens x 4 heads into the
// 64-row BDPAS M tile so one K tile load serves 16 tokens. No SLM, no barriers:
// every subgroup owns all 64 rows for its 32 KV columns. Each work-group sweeps
// up to NTiles KV tiles, keeping Q, scales, weights and intervals resident and
// reusing one accumulator tile; only tiles inside the union of its tokens'
// [ks, ke) windows are computed. Separate demand/prefetch payloads own their
// descriptors.
template <int NTiles>
class mqa_logits_fp4_h4_chunked_kernel_t
    : public mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_h64_n_128> {
 public:
  using Baseline = mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_h64_n_128>;
  using Params = typename Baseline::Params;
  using Baseline::kBlockHeads;
  using Baseline::kBlockKV;
  using Baseline::kScaleGroup;
  using Baseline::mma_k;
  using Baseline::sg_nums_n;
  using Baseline::sg_n;
  using Baseline::subgroup_size;
  using Baseline::threads_per_wg;
  static constexpr int kHeads = 4;
  static constexpr int kTokens = kBlockHeads / kHeads;  // 16
  static constexpr int kNTiles = NTiles;
  static_assert(kBlockHeads == 64 && kBlockKV == 128 && mma_k_tile == 128);
  static_assert(NTiles >= 1);

  struct QScaleView {
    const ElementScale* base;  // repacked [token, kg, heads_padded]
    int64_t hp;
    CUTLASS_DEVICE ElementScale operator()(int m, int kg, int) const {
      return base[static_cast<int64_t>(m >> 2) * 4 * hp + kg * hp + (m & 3)];
    }
  };

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
    const int64_t chunk_begin = int64_t(BlockIdxX()) * kBlockKV * NTiles;
    const int64_t chunk_end =
        cute::min(chunk_begin + kBlockKV * NTiles, p.seq_len_kv);
    const int64_t q_base = int64_t(BlockIdxY()) * kTokens;
    const int n_tokens = int(cute::min(int64_t(kTokens), p.seq_len - q_base));
    const int local_id = int(ThreadIdxY());
    const int lane_id = static_cast<int>(local_id % subgroup_size);
    const int subgroup_id = static_cast<int>(local_id / subgroup_size);
    int32_t vb[kTokens], ve[kTokens];
    int64_t valid_begin = chunk_end, valid_end = chunk_begin;
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      int32_t b = 0, e = 0;
      if (t < n_tokens) {
        b = cute::max(p.ks_ptr[q_base + t], 0);
        e = int32_t(cute::min(int64_t(p.ke_ptr[q_base + t]), p.seq_len_kv));
      }
      vb[t] = b;
      ve[t] = e;
      if (b < e && e > chunk_begin && b < chunk_end) {
        valid_begin =
            cute::min(valid_begin, cute::max(int64_t(b), chunk_begin));
        valid_end = cute::max(valid_end, cute::min(int64_t(e), chunk_end));
      }
    }
    if (valid_begin >= valid_end)
      return;
    const int64_t first_n = (valid_begin / kBlockKV) * kBlockKV;
    const int64_t rows = int64_t(n_tokens) * kHeads;
    const uint8_t *q_base_u8 = reinterpret_cast<const uint8_t *>(p.q_ptr) +
                               q_base * kHeads * (p.index_dim / 2);
    auto q_tensor =
        make_tensor(reinterpret_cast<const ElementInput *>(q_base_u8),
                    make_layout(make_shape(rows, p.index_dim),
                                make_stride(p.index_dim, _1{})));
    auto kv_tensor =
        make_tensor(p.kv_ptr, make_layout(make_shape(p.seq_len_kv, p.index_dim),
                                          make_stride(p.index_dim, _1{})));
    auto kv_sf_mn_tensor = make_tensor(
        p.kv_sf_ptr, make_layout(make_shape(p.seq_len_kv, int64_t(4), _1{}),
                                 make_stride(_1{}, p.nkv_padded, _0{})));
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile),
                            make_coord(first_n / kBlockKV, _));
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      auto copy_q = make_block_2d_copy_A(mma, q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
      copy(copy_q, prepared_q, tArA);
      reorder(tArA, tCrA);
    }
    auto scale_a_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_a>, Int<scale_fragment_count_a>,
                     _1>>{});
    QScaleView qsv{p.q_sf_ptr + q_base * 4 * p.heads_padded, p.heads_padded};
    cutlass::gemm::collective::fill_scalar_bdpas_scale_fragment<
        ElementScale, ScaleCopyA, i_sg_m, subgroup_size>(
        scale_a_fragment, qsv, 0, 0, 0, int(rows), 4, lane_id);

    float w_reg[kTokens][kHeads];
    CUTE_UNROLL
    for (int t = 0; t < kTokens; ++t) {
      CUTE_UNROLL
      for (int h = 0; h < kHeads; ++h) {
        w_reg[t][h] =
            t < n_tokens ? p.weights_ptr[(q_base + t) * kHeads + h] : 0.0f;
      }
    }
    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
    Tensor tBgB = thr_copy_kv.partition_S(gKV);
    auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);
    Tensor pBgB = thr_prefetch_kv.partition_S(gKV);
    auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
    constexpr auto next_n_step = make_coord(Int<kBlockKV>{}, _0{});
    auto scale_copy_kv =
        cutlass::gemm::collective::make_scaled_copy<void, ElementScale, i_sg_n,
                                                    i_sg_k, i_scale_group>(
            kv_sf_mn_tensor, 0, 0, 1);
    auto tiled_copy_kv_sf = get<0>(scale_copy_kv);
    auto copy_iter_kv_sf = get<1>(scale_copy_kv);
    auto frag_kv_sf = get<2>(scale_copy_kv);
    copy_iter_kv_sf.data().coord_ = {
        static_cast<int>(first_n + (subgroup_id % sg_nums_n) * sg_n), 0, 0};
    auto prepared_kv_sf =
        prepare_payloads(tiled_copy_kv_sf, copy_iter_kv_sf(_, _, _, 0));
    constexpr auto next_scale_n_step = make_coord(Int<kBlockKV>{}, _0{}, _0{});
    using scale_a_vec_t =
        intel::vector_t<ElementScale, decltype(size(scale_a_fragment))::value>;
    using scale_b_vec_t =
        intel::vector_t<ElementScale, decltype(size(frag_kv_sf))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrB.shape()))::value, mma_k, kScaleGroup,
        ScaleBlockShapeA, ScaleBlockShapeB>();
    Tensor scale_a_view = make_tensor(
        recast<scale_a_vec_t>(scale_a_fragment).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrA.shape())), _1>{},
                    Stride<_1, _0, _0>{}));
    Tensor scale_b_view = make_tensor(
        recast<scale_b_vec_t>(frag_kv_sf).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{},
                    Stride<_1, _0, _0>{}));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int kNCols = decltype(size<2>(tCrC))::value;
    constexpr int kEpiM0 = decltype(size<0>(tCrC))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC))::value;
    static_assert(static_cast<int64_t>(kEpiM0) * kEpiM1 == kBlockHeads && kEpiM0 % kHeads == 0);
    float *out_base = p.out_ptr + q_base * p.seq_len_kv;
    for (int64_t n = first_n; n < valid_end; n += kBlockKV) {
      const bool has_next = n + kBlockKV < valid_end;
      if (has_next) {
        prepared_prefetch_kv += next_n_step;
        prefetch(prefetch_kv, prepared_prefetch_kv);
      }
      copy(tiled_copy_kv_sf, prepared_kv_sf, frag_kv_sf);
      copy(copy_kv, prepared_kv, tBrB);
      reorder(tBrB, tCrB);
      clear(tCrC);
      gemm(mma,
           make_zip_tensor(tCrA, scale_a_view, get<0>(scale_offsets),
                           get<2>(scale_offsets)),
           make_zip_tensor(tCrB, scale_b_view, get<1>(scale_offsets),
                           get<3>(scale_offsets)),
           tCrC);
      if (has_next) {
        prepared_kv += next_n_step;
        prepared_kv_sf += next_scale_n_step;
      }
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        CUTE_UNROLL
        for (int tt = 0; tt < kEpiM0 / kHeads; ++tt) {
          const int t = (j * kEpiM0) / kHeads + tt;
          if (t < n_tokens) {
            CUTE_UNROLL
            for (int k = 0; k < kNCols; ++k) {
              float o = 0.0f;
              CUTE_UNROLL
              for (int h = 0; h < kHeads; ++h) {
                float v = tCrC(tt * kHeads + h, j, k);
                o += (v > 0.0f ? v : 0.0f) * w_reg[t][h];
              }
              const int64_t col = n + get<1>(tCcC(0, 0, k));
              if (col >= vb[t] && col < ve[t]) {
                out_base[int64_t(t) * p.seq_len_kv + col] = o;
              }
            }
          }
        }
      }
    }
  }
};

template <typename MqaPolicyT = w4a16_policy_m_32>
class paged_mqa_logits_fp4_xe3p_kernel_t {
 public:
  using ElementType = cutlass::mx_float4_t<float_e2m1_t>;
  using ElementInput = typename ElementType::DataType;
  using ElementScale = typename ElementType::ScaleFactorType;
  using MMAOperation = XE_BDPAS_TT<8, float, ElementInput>;
  // Head tile 32 (experiment): halves sg_m=32 => accumulator 64->32 GRF,
  // scale_a fragment and weight-SLM also halve. Trades 2x KV reloads (Q total
  // unchanged) for a chance to fit GRF128 without spilling. (was m_64.)
  // N (kBlockKV) tracks the runtime page/block_size (one WG maps to exactly
  // one physical KV page); see w4a16_policy_m_32_n_128 for block_size=128.
  using MqaPolicy = MqaPolicyT;
  using WGTile = typename MqaPolicy::WGTile;
  using SGLayout = typename MqaPolicy::SGLayout;

  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;

  static constexpr int64_t kBlockHeads = get<0>(typename MqaPolicy::WGTile{});
  static constexpr int64_t kBlockKV = get<1>(typename MqaPolicy::WGTile{});
  static constexpr int64_t mma_k_tile = get<2>(typename MqaPolicy::WGTile{});
  static constexpr int64_t kScaleGroup = 32;
  static_assert(mma_k_tile % kScaleGroup == 0);
  static constexpr int64_t threads_per_wg = size(MMA{});
  static constexpr int64_t subgroup_size = 16;
  static constexpr int64_t sg_nums_m = get<1>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_nums_n = get<2>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_nums_k = get<3>(typename MMA::ThrLayoutVMNK{}.shape());
  static constexpr int64_t sg_m = ceil_div(kBlockHeads, sg_nums_m);
  static constexpr int64_t sg_n = ceil_div(kBlockKV, sg_nums_n);
  static constexpr int64_t sg_k = ceil_div(mma_k_tile, sg_nums_k);
  static constexpr int64_t mma_k = get<2>(typename MMA::Shape_MNK{});
  using ScaleCopyA = typename cutlass::gemm::collective::ScaleCopyTraits<
      ElementScale,
      ceil_div(sg_k, kScaleGroup),
      sg_m>::Type;
  using ScaleCopyB = typename cutlass::gemm::collective::ScaleCopyTraits<
      ElementScale,
      ceil_div(sg_k, kScaleGroup),
      sg_n>::Type;
  static constexpr int64_t scale_fragment_size_a =
      ScaleCopyA::AtomHeight * ScaleCopyA::AtomWidth / subgroup_size;
  static constexpr int64_t scale_fragment_size_b =
      ScaleCopyB::AtomHeight * ScaleCopyB::AtomWidth / subgroup_size;
  static constexpr int64_t scale_fragment_count_a = ceil_div(sg_m, ScaleCopyA::AtomWidth);
  static constexpr int64_t scale_fragment_count_b = ceil_div(sg_n, ScaleCopyB::AtomWidth);
  using ScaleBlockShapeA = Shape<
      Int<ScaleCopyA::AtomHeight>,
      Int<ScaleCopyA::AtomWidth / ScaleCopyA::BlockCount>>;
  using ScaleBlockShapeB = Shape<
      Int<ScaleCopyB::AtomHeight>,
      Int<ScaleCopyB::AtomWidth / ScaleCopyB::BlockCount>>;

  class Params {
   public:
    const uint8_t* q_ptr;
    const uint8_t* q_scales_ptr;
    const uint8_t* kv_ptr;
    const uint8_t* kv_scales_ptr;
    const float* weights_ptr;
    const int32_t* context_ptr;
    const int32_t* block_tables_ptr;
    float* out_ptr;
    int64_t batch_size;
    int64_t next_n;
    int64_t heads;
    int64_t index_dim;
    int64_t num_blocks;
    int64_t block_size;
    int64_t max_blocks;
    int64_t max_model_len;
    int64_t q_packed_dim;
    int64_t q_scale_groups;
    int64_t packed_dim;
    int64_t scale_groups;
    int64_t q_stride0;
    int64_t q_scale_stride0;
    int64_t kv_stride0;
    int64_t scale_stride0;
    int32_t pages_per_wg;
  };

  template <class ScaleFragment, class ScaleTensor, class CopyOp, int64_t SgMN>
  CUTLASS_DEVICE static void fill_scale_fragment(
      ScaleFragment& fragment,
      ScaleTensor const& scale_tensor,
      int64_t mn_coord,
      int64_t k_scale_base,
      int64_t mn_extent,
      int64_t k_scale_extent,
      int lane_id) {
    cutlass::gemm::collective::fill_scalar_bdpas_scale_fragment<
        ElementScale,
        CopyOp,
        SgMN,
        subgroup_size>(
            fragment,
            scale_tensor,
            mn_coord,
            k_scale_base,
            0,
            mn_extent,
            k_scale_extent,
            lane_id);
  }

  CUTLASS_DEVICE
  void operator()(const Params& p, char* smem_buf) const {
    float* weights_smem = reinterpret_cast<float*>(smem_buf);
    auto weights_tensor = make_tensor(
        p.weights_ptr,
        make_layout(
            make_shape(p.batch_size, p.next_n, p.heads),
            make_stride(p.next_n * p.heads, p.heads, _1{})));
    auto context_tensor = make_tensor(
        p.context_ptr,
        make_layout(make_shape(p.batch_size), make_stride(_1{})));
    auto block_tables_tensor = make_tensor(
        p.block_tables_ptr,
        make_layout(
            make_shape(p.batch_size, p.max_blocks),
            make_stride(p.max_blocks, _1{})));
    auto out_tensor = make_tensor(
        p.out_ptr,
        make_layout(
            make_shape(p.batch_size, p.next_n, p.max_model_len),
            make_stride(p.next_n * p.max_model_len, p.max_model_len, _1{})));

    const auto batch_idx = int(BlockIdxX());
    const auto logical_block_idx = int(BlockIdxY());
    const auto local_id = int(ThreadIdxY());

    const int32_t context_len = context_tensor(batch_idx);
    const int64_t block_start = static_cast<int64_t>(logical_block_idx) * p.block_size;
    const int64_t kv_index = block_start + local_id;

    if (block_start >= p.max_model_len) {
      return;
    }

    if (logical_block_idx >= p.max_blocks) {
      return;
    }

    if (block_start >= context_len) {
      return;
    }

    const int32_t physical_block = block_tables_tensor(batch_idx, logical_block_idx);
    if (physical_block < 0 || physical_block >= p.num_blocks) {
      return;
    }

    const int64_t block_end = cute::min(
        block_start + p.block_size, static_cast<int64_t>(context_len));
    const int64_t actual_block_size = block_end - block_start;
    const bool valid_kv = local_id < actual_block_size && kv_index < p.max_model_len;

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();

    // Coordinate (identity) tensors used for fragment sizing and copy partitioning.
    // Shapes match the logical (heads, index_dim) / (block_size, index_dim) extents.
    Tensor cQ  = make_identity_tensor(make_shape(p.heads, p.index_dim));
    Tensor cKV = make_identity_tensor(make_shape(p.block_size, p.index_dim));
    Tensor gQ  = local_tile(cQ,  select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(0, _));

    auto thr_mma = mma.get_slice(local_id);
    const int lane_id = static_cast<int>(local_id % subgroup_size);
    const int subgroup_id = static_cast<int>(local_id / subgroup_size);
    const int64_t subgroup_n_coord = (subgroup_id % sg_nums_n) * sg_n;
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));

    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    auto scale_a_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_a>, Int<scale_fragment_count_a>, _1>>{});
    auto scale_b_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_b>, Int<scale_fragment_count_b>, _1>>{});
    using scale_a_vec_t = intel::vector_t<ElementScale, decltype(size(scale_a_fragment))::value>;
    using scale_b_vec_t = intel::vector_t<ElementScale, decltype(size(scale_b_fragment))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrA.shape()))::value,
        mma_k,
        kScaleGroup,
        ScaleBlockShapeA,
        ScaleBlockShapeB>();
    auto scale_m_offsets = get<0>(scale_offsets);
    auto scale_n_offsets = get<1>(scale_offsets);
    auto scale_ak_offsets = get<2>(scale_offsets);
    auto scale_bk_offsets = get<3>(scale_offsets);
    const SPIRVScope barrier_scope = ScopeWorkgroup;

    auto curr_kv_scale_tensor = make_tensor(
        reinterpret_cast<const ElementScale*>(p.kv_scales_ptr + physical_block * p.scale_stride0),
        make_layout(
            make_shape(p.block_size, p.scale_groups, 1),
            make_stride(p.scale_groups, _1{}, _0{})));

    const uint8_t* kv_base = p.kv_ptr + static_cast<int64_t>(physical_block) * p.kv_stride0;
    auto curr_kv_tensor = make_tensor(
      reinterpret_cast<const ElementInput*>(kv_base),
      make_layout(
        make_shape(p.block_size, p.index_dim),
        make_stride(p.index_dim, _1{})));
    auto copy_kv = make_block_2d_copy_B(mma, curr_kv_tensor);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
    Tensor tBgB = thr_copy_kv.partition_S(gKV);

    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);
    auto pBgB = thr_prefetch_kv.partition_S(gKV);
    constexpr int prefetch_dist = 3;

    for (int64_t q_token_id = 0; q_token_id < p.next_n; q_token_id++) {
      const int64_t q_offset = static_cast<int64_t>(context_len) - p.next_n + q_token_id;
      if (q_offset < block_start) {
        continue;
      }

      auto curr_q_scale_tensor = make_tensor(
          reinterpret_cast<const ElementScale*>(
              p.q_scales_ptr + batch_idx * p.q_scale_stride0 +
              q_token_id * p.heads * p.q_scale_groups),
          make_layout(
              make_shape(p.heads, p.q_scale_groups, 1),
              make_stride(p.q_scale_groups, _1{}, _0{})));
      Tensor curr_weights_tensor = weights_tensor(batch_idx, q_token_id, _);
      Tensor curr_out_tensor = out_tensor(batch_idx, q_token_id, _);

      float output = 0.0f;
      const int64_t head_tile_count = ceil_div(p.heads, kBlockHeads);
      const int64_t k_tile_count = ceil_div(p.index_dim, mma_k_tile);

      // Block 2D copy for Q (A matrix) for this token.
      // Outer strides are in float_e2m1_t element units (sizeof=1 = bytes), matching
      // actual byte offsets. Inner head-to-head stride = index_dim so that:
      //   pitch = index_dim * 4 / 8 = q_packed_dim bytes  (correct packed-4bit pitch)
      auto q_full_tensor = make_tensor(
          reinterpret_cast<const ElementInput*>(p.q_ptr),
          make_layout(
              make_shape(p.batch_size, p.next_n, p.heads, p.index_dim),
              make_stride(p.q_stride0, p.heads * p.q_packed_dim, p.index_dim, _1{})));
      auto curr_q_tensor = q_full_tensor(batch_idx, q_token_id, _, _);
      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prefetch_q = make_block_2d_prefetch(copy_q);
      auto thr_prefetch_q = prefetch_q.get_slice(local_id);
      auto pAgA = thr_prefetch_q.partition_S(gQ);

      for (int64_t head_tile = 0; head_tile < head_tile_count; ++head_tile) {
        int64_t k_tile_prefetch = 0;
        clear(tCrC);

        // Independent payload sets restart at K=0 for this token/head/page.
        // Keep paged scale gathers unchanged: their layout is not MN-major.
        auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, head_tile, 0));
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
        auto prepared_prefetch_q = prepare_payloads(prefetch_q, pAgA(_, _, _, head_tile, 0));
        auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
        constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

        // Full barriers on both sides: the previous token/head tile's epilogue
        // must finish reading weights_smem before it is overwritten.
        barrier_arrive(barrier_scope);
        barrier_wait(barrier_scope);
        if (local_id < kBlockHeads) {
          const int64_t head_idx = head_tile * kBlockHeads + local_id;
          weights_smem[local_id] =
              head_idx < p.heads ? curr_weights_tensor(head_idx) : 0.0f;
        }
        barrier_arrive(barrier_scope);
        barrier_wait(barrier_scope);

        CUTE_UNROLL
        for (; k_tile_prefetch < k_tile_count && k_tile_prefetch < prefetch_dist; ++k_tile_prefetch) {
          prefetch(prefetch_q, prepared_prefetch_q);
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_q += k_payload_step;
          prepared_prefetch_kv += k_payload_step;
        }

        for (int64_t k_tile = 0; k_tile < k_tile_count; ++k_tile, ++k_tile_prefetch) {
          const int64_t scale_group = k_tile * (mma_k_tile / kScaleGroup);
          barrier_arrive(barrier_scope);

          if (k_tile_prefetch < k_tile_count) {
            prefetch(prefetch_q, prepared_prefetch_q);
            prefetch(prefetch_kv, prepared_prefetch_kv);
            prepared_prefetch_q += k_payload_step;
            prepared_prefetch_kv += k_payload_step;
          }

          fill_scale_fragment<
              decltype(scale_b_fragment),
              decltype(curr_kv_scale_tensor),
              ScaleCopyB,
              sg_n>(
              scale_b_fragment,
              curr_kv_scale_tensor,
              subgroup_n_coord,
              scale_group,
              actual_block_size,
              p.scale_groups,
              lane_id);

          copy(copy_kv, prepared_kv, tBrB);
          prepared_kv += k_payload_step;
          reorder(tBrB, tCrB);

          fill_scale_fragment<
              decltype(scale_a_fragment),
              decltype(curr_q_scale_tensor),
              ScaleCopyA,
              sg_m>(
              scale_a_fragment,
              curr_q_scale_tensor,
              head_tile * kBlockHeads,
              scale_group,
              p.heads,
              p.q_scale_groups,
              lane_id);

          copy(copy_q, prepared_q, tArA);
          prepared_q += k_payload_step;
          reorder(tArA, tCrA);

          Tensor scale_a_view = make_tensor(
              recast<scale_a_vec_t>(scale_a_fragment).data(),
              make_layout(Shape<_1, decltype(size<1>(tCrA.shape())), _1>{}, Stride<_1, _0, _0>{}));
          Tensor scale_b_view = make_tensor(
              recast<scale_b_vec_t>(scale_b_fragment).data(),
              make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{}, Stride<_1, _0, _0>{}));

          gemm(
              mma,
              make_zip_tensor(tCrA, scale_a_view, scale_m_offsets, scale_ak_offsets),
              make_zip_tensor(tCrB, scale_b_view, scale_n_offsets, scale_bk_offsets),
              tCrC);
          barrier_wait(barrier_scope);
        }

        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCrC); i++) {
          for (int j = 0; j < size<1>(tCrC); j++) {
            int wei_index = j * size<0>(tCrC) + i;
            float v = tCrC(i, j, 0);
            v = v > 0.0f ? v : 0.0f;
            output += v * weights_smem[wei_index];
          }
        }

      }

      if (valid_kv && kv_index <= q_offset) {
        curr_out_tensor(kv_index) = output;
      }
    }
  }
};

// An invalid logical page still owns its in-bounds output columns. Each lane
// writes one unique column per token without touching Q or the physical page.
template <int NextN, class Params>
CUTLASS_DEVICE void fill_invalid_h4_page(const Params &p, int batch_idx,
                                       int64_t block_start, int local_id) {
  const int64_t col = block_start + local_id;
  if (col < p.max_model_len) {
    CUTE_UNROLL
    for (int t = 0; t < NextN; ++t)
      p.out_ptr[(int64_t(batch_idx) * NextN + t) * p.max_model_len + col] =
          -std::numeric_limits<float>::infinity();
  }
}

// Pack NextN tokens x 4 heads into one M tile (M8/M16/M32). Rows past
// NextN * 4 are zero-filled by the Q surface and skipped by the reduction.
// Each subgroup owns complete head reductions for its columns, so weights and
// partial sums stay in registers (no SLM, no barriers).
template <int NextN, bool CleanOutput>
class paged_mqa_logits_fp4_h4_kernel_t
    : public paged_mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_h4_n64_k128<NextN>> {
public:
  using Base = paged_mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_h4_n64_k128<NextN>>;
  using typename Base::Params;
  using typename Base::MMA;
  using typename Base::ElementInput;
  using typename Base::ElementScale;
  using typename Base::ScaleCopyA;
  using typename Base::ScaleCopyB;
  using typename Base::ScaleBlockShapeA;
  using typename Base::ScaleBlockShapeB;
  using Base::kBlockKV;
  using Base::kScaleGroup;
  using Base::mma_k;
  using Base::scale_fragment_count_a;
  using Base::scale_fragment_count_b;
  using Base::scale_fragment_size_a;
  using Base::scale_fragment_size_b;
  using Base::sg_m;
  using Base::sg_n;
  using Base::subgroup_size;
  using Base::threads_per_wg;

  static constexpr int kHeads = 4;
  static constexpr int kRows = NextN * kHeads;
  static_assert(NextN >= 1 && kRows <= 32);
  // fill_invalid_h4_page writes one output column per work-item.
  static_assert(threads_per_wg == kBlockKV);

  CUTLASS_DEVICE
  void operator()(const Params &p, char * /*smem_buf*/) const {
    const int batch_idx = int(BlockIdxX());
    const int logical_block_idx = int(BlockIdxY());
    const int local_id = int(ThreadIdxY());
    const int lane_id = local_id % subgroup_size;
    const int subgroup_id = local_id / subgroup_size;
    const int64_t block_start = int64_t(logical_block_idx) * kBlockKV;
    if (block_start >= p.max_model_len)
      return;
    const int32_t context_len = p.context_ptr[batch_idx];
    if (logical_block_idx >= p.max_blocks || block_start >= context_len) {
      if constexpr (CleanOutput)
        fill_invalid_h4_page<NextN>(p, batch_idx, block_start, local_id);
      return;
    }
    const int32_t physical_block =
        p.block_tables_ptr[int64_t(batch_idx) * p.max_blocks +
                           logical_block_idx];
    if (physical_block < 0 || physical_block >= p.num_blocks) {
      if constexpr (CleanOutput)
        fill_invalid_h4_page<NextN>(p, batch_idx, block_start, local_id);
      return;
    }
    const int64_t valid_rows =
        cute::min(int64_t(kBlockKV), int64_t(context_len) - block_start);

    auto q_tensor = make_tensor(
        reinterpret_cast<const ElementInput *>(p.q_ptr + int64_t(batch_idx) *
                                                             p.q_stride0),
        make_layout(make_shape(Int<kRows>{}, _128{}), make_stride(_128{}, _1{})));
    auto kv_tensor = make_tensor(
        reinterpret_cast<const ElementInput *>(
            p.kv_ptr + int64_t(physical_block) * p.kv_stride0),
        make_layout(make_shape(_64{}, _128{}), make_stride(_128{}, _1{})));
    auto q_sf_tensor = make_tensor(
        reinterpret_cast<const ElementScale *>(
            p.q_scales_ptr + int64_t(batch_idx) * p.q_scale_stride0),
        make_layout(make_shape(Int<kRows>{}, _4{}, _1{}),
                    make_stride(_4{}, _1{}, _0{})));
    auto kv_sf_tensor = make_tensor(
        reinterpret_cast<const ElementScale *>(
            p.kv_scales_ptr + int64_t(physical_block) * p.scale_stride0),
        make_layout(make_shape(_64{}, _4{}, _1{}),
                    make_stride(_4{}, _1{}, _0{})));

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(q_tensor.shape());
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(0, _));
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    {
      auto copy_q = make_block_2d_copy_A(mma, q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
      auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
      auto thr_copy_kv = copy_kv.get_slice(local_id);
      auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
      Tensor tBgB = thr_copy_kv.partition_S(gKV);
      auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
      copy(copy_q, prepared_q, tArA);
      copy(copy_kv, prepared_kv, tBrB);
      reorder(tArA, tCrA);
      reorder(tBrB, tCrB);
    }
    auto scale_a_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_a>, Int<scale_fragment_count_a>,
                     _1>>{});
    auto scale_b_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_b>, Int<scale_fragment_count_b>,
                     _1>>{});
    Base::template fill_scale_fragment<decltype(scale_a_fragment),
                                       decltype(q_sf_tensor), ScaleCopyA, sg_m>(
        scale_a_fragment, q_sf_tensor, 0, 0, kRows, 4, lane_id);
    Base::template fill_scale_fragment<decltype(scale_b_fragment),
                                       decltype(kv_sf_tensor), ScaleCopyB, sg_n>(
        scale_b_fragment, kv_sf_tensor, subgroup_id * sg_n, 0, valid_rows, 4,
        lane_id);
    using scale_a_vec_t =
        intel::vector_t<ElementScale, decltype(size(scale_a_fragment))::value>;
    using scale_b_vec_t =
        intel::vector_t<ElementScale, decltype(size(scale_b_fragment))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrA.shape()))::value, mma_k, kScaleGroup,
        ScaleBlockShapeA, ScaleBlockShapeB>();
    Tensor scale_a_view = make_tensor(
        recast<scale_a_vec_t>(scale_a_fragment).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrA.shape())), _1>{},
                    Stride<_1, _0, _0>{}));
    Tensor scale_b_view = make_tensor(
        recast<scale_b_vec_t>(scale_b_fragment).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{},
                    Stride<_1, _0, _0>{}));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    clear(tCrC);
    gemm(mma,
         make_zip_tensor(tCrA, scale_a_view, get<0>(scale_offsets),
                         get<2>(scale_offsets)),
         make_zip_tensor(tCrB, scale_b_view, get<1>(scale_offsets),
                         get<3>(scale_offsets)),
         tCrC);

    // C row m = j * kEpiM0 + i holds (token, head) = (m / 4, m % 4). The
    // mapping is static after unrolling, so padded rows cost nothing.
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    constexpr int kEpiM0 = decltype(size<0>(tCrC))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC))::value;
    constexpr int kNCols = decltype(size<2>(tCrC))::value;
    static_assert(kEpiM0 * kEpiM1 == w4a16_policy_h4_n64_k128<NextN>::kM);
    float w[NextN][kHeads];
    CUTE_UNROLL
    for (int t = 0; t < NextN; ++t)
      CUTE_UNROLL
      for (int h = 0; h < kHeads; ++h)
        w[t][h] = p.weights_ptr[(int64_t(batch_idx) * NextN + t) * kHeads + h];
    CUTE_UNROLL
    for (int k = 0; k < kNCols; ++k) {
      float output[NextN];
      CUTE_UNROLL
      for (int t = 0; t < NextN; ++t)
        output[t] = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; ++i) {
          const int m = j * kEpiM0 + i;
          if (m < kRows) {
            const float v = tCrC(i, j, k);
            output[m / kHeads] += (v > 0.0f ? v : 0.0f) * w[m / kHeads][m % kHeads];
          }
        }
      }
      const int64_t col = block_start + get<1>(tCcC(0, 0, k));
      if (col < p.max_model_len) {
        CUTE_UNROLL
        for (int t = 0; t < NextN; ++t) {
          const int64_t offset =
              (int64_t(batch_idx) * NextN + t) * p.max_model_len + col;
          const bool valid = col <= int64_t(context_len) - NextN + t;
          if constexpr (CleanOutput)
            p.out_ptr[offset] =
                valid ? output[t] : -std::numeric_limits<float>::infinity();
          else if (valid)
            p.out_ptr[offset] = output[t];
        }
      }
    }
  }
};

// Resident-Q multi-page decode kernel for heads in {32, 64}, index_dim=128,
// next_n=1, block_size in {64, 128} with 4-byte aligned packed UE8M0 scales.
template <typename MqaPolicyT>
class paged_mqa_logits_fp4_h32_k128_kernel_t
    : public paged_mqa_logits_fp4_xe3p_kernel_t<MqaPolicyT> {
 public:
  using Base = paged_mqa_logits_fp4_xe3p_kernel_t<MqaPolicyT>;
  using typename Base::Params;
  using typename Base::MMA;
  using typename Base::ElementInput;
  using typename Base::ElementScale;
  using typename Base::ScaleCopyA;
  using typename Base::ScaleCopyB;
  using typename Base::ScaleBlockShapeA;
  using typename Base::ScaleBlockShapeB;
  using Base::kBlockHeads;
  using Base::kBlockKV;
  using Base::kScaleGroup;
  using Base::mma_k;
  using Base::mma_k_tile;
  using Base::scale_fragment_count_a;
  using Base::scale_fragment_count_b;
  using Base::scale_fragment_size_a;
  using Base::scale_fragment_size_b;
  using Base::sg_m;
  using Base::sg_n;
  using Base::subgroup_size;
  using Base::threads_per_wg;

  static constexpr int kHeadBlocks32 = kBlockHeads / 32;
  static_assert((kBlockHeads == 32 || kBlockHeads == 64) && mma_k_tile == 128);
  static_assert(sg_m == kBlockHeads && sg_n == 16 && threads_per_wg == kBlockKV);
  static_assert(scale_fragment_size_a == 8 * kHeadBlocks32 && scale_fragment_count_a == 1);
  static_assert(scale_fragment_size_b == 8 && scale_fragment_count_b == 1);

  CUTLASS_DEVICE
  void operator()(const Params& p, char* /*smem_buf*/) const {
    const int chunk_idx = int(BlockIdxX());
    const int batch_idx = int(BlockIdxY());
    const int local_id = int(ThreadIdxY());
    const int lane_id = local_id % subgroup_size;

    const int32_t context_len = p.context_ptr[batch_idx];
    const int64_t valid_len = cute::min(static_cast<int64_t>(context_len), p.max_model_len);
    const int64_t total_valid_blocks =
        cute::min(p.max_blocks, ceil_div(valid_len, kBlockKV));
    const int64_t first_block = static_cast<int64_t>(chunk_idx) * p.pages_per_wg;
    if (first_block >= total_valid_blocks) {
      return;
    }
    const int64_t end_block =
        cute::min(first_block + p.pages_per_wg, total_valid_blocks);

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);

    Tensor cQ = make_identity_tensor(make_shape(Int<kBlockHeads>{}, _128{}));
    Tensor cKV = make_identity_tensor(make_shape(Int<kBlockKV>{}, _128{}));
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(0, _));

    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      auto curr_q_tensor = make_tensor(
          reinterpret_cast<const ElementInput*>(
              p.q_ptr + static_cast<int64_t>(batch_idx) * p.q_stride0),
          make_layout(make_shape(Int<kBlockHeads>{}, _128{}), make_stride(_128{}, _1{})));
      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
      copy(copy_q, prepared_q, tArA);
      reorder(tArA, tCrA);
    }

    auto scale_a_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_a>, Int<scale_fragment_count_a>, _1>>{});
    {
      const uint32_t* q_sf_u32 = reinterpret_cast<const uint32_t*>(
          p.q_scales_ptr + static_cast<int64_t>(batch_idx) * p.q_scale_stride0);
      CUTE_UNROLL
      for (int hb = 0; hb < kHeadBlocks32; ++hb) {
        const uint32_t qa0 = q_sf_u32[hb * 32 + lane_id];
        const uint32_t qa1 = q_sf_u32[hb * 32 + lane_id + 16];
        CUTE_UNROLL
        for (int kg = 0; kg < 4; ++kg) {
          scale_a_fragment(hb * 8 + 2 * kg, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa0 >> (kg * 8)));
          scale_a_fragment(hb * 8 + 2 * kg + 1, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa1 >> (kg * 8)));
        }
      }
    }

    auto scale_b_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_b>, Int<scale_fragment_count_b>, _1>>{});
    CUTE_UNROLL
    for (int kg = 0; kg < 4; ++kg) {
      scale_b_fragment(2 * kg + 1, 0, 0) = ElementScale(0);
    }

    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);

    constexpr int kEpiM0 = decltype(size<0>(tCrC))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC))::value;
    float w_reg[kEpiM0][kEpiM1];
    const float* w_base = p.weights_ptr + static_cast<int64_t>(batch_idx) * kBlockHeads;
    CUTE_UNROLL
    for (int i = 0; i < kEpiM0; ++i) {
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        w_reg[i][j] = w_base[get<0>(tCcC(i, j, 0))];
      }
    }

    using scale_a_vec_t = intel::vector_t<ElementScale, decltype(size(scale_a_fragment))::value>;
    using scale_b_vec_t = intel::vector_t<ElementScale, decltype(size(scale_b_fragment))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA.shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrA.shape()))::value,
        mma_k,
        kScaleGroup,
        ScaleBlockShapeA,
        ScaleBlockShapeB>();
    auto scale_m_offsets = get<0>(scale_offsets);
    auto scale_n_offsets = get<1>(scale_offsets);
    auto scale_ak_offsets = get<2>(scale_offsets);
    auto scale_bk_offsets = get<3>(scale_offsets);

    Tensor scale_a_view = make_tensor(
        recast<scale_a_vec_t>(scale_a_fragment).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrA.shape())), _1>{}, Stride<_1, _0, _0>{}));
    Tensor scale_b_view = make_tensor(
        recast<scale_b_vec_t>(scale_b_fragment).data(),
        make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{}, Stride<_1, _0, _0>{}));

    const int32_t* bt_row =
        p.block_tables_ptr + static_cast<int64_t>(batch_idx) * p.max_blocks;
    float* out_row =
        p.out_ptr + static_cast<int64_t>(batch_idx) * p.max_model_len;

    for (int64_t logical_block = first_block; logical_block < end_block; ++logical_block) {
      const int32_t physical_block = bt_row[logical_block];
      if (physical_block < 0 || physical_block >= p.num_blocks) {
        continue;
      }

      const int64_t block_start = logical_block * kBlockKV;
      const int64_t kv_index = block_start + local_id;
      const bool valid_kv = kv_index < valid_len;

      const uint8_t* kv_base =
          p.kv_ptr + static_cast<int64_t>(physical_block) * p.kv_stride0;
      auto curr_kv_tensor = make_tensor(
          reinterpret_cast<const ElementInput*>(kv_base),
          make_layout(make_shape(Int<kBlockKV>{}, _128{}), make_stride(_128{}, _1{})));
      auto copy_kv = make_block_2d_copy_B(mma, curr_kv_tensor);
      auto thr_copy_kv = copy_kv.get_slice(local_id);
      auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
      Tensor tBgB = thr_copy_kv.partition_S(gKV);
      auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
      copy(copy_kv, prepared_kv, tBrB);

      const uint32_t qb0 = valid_kv
          ? reinterpret_cast<const uint32_t*>(
                p.kv_scales_ptr +
                static_cast<int64_t>(physical_block) * p.scale_stride0)[local_id]
          : 0u;
      CUTE_UNROLL
      for (int kg = 0; kg < 4; ++kg) {
        scale_b_fragment(2 * kg, 0, 0) =
            sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qb0 >> (kg * 8)));
      }

      reorder(tBrB, tCrB);
      gemm(
          mma.without_acc(),
          make_zip_tensor(tCrA, scale_a_view, scale_m_offsets, scale_ak_offsets),
          make_zip_tensor(tCrB, scale_b_view, scale_n_offsets, scale_bk_offsets),
          tCrC);

      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; i += 4) {
          acc0 = sycl::fma(sycl::fmax(tCrC(i + 0, j, 0), 0.0f), w_reg[i + 0][j], acc0);
          acc1 = sycl::fma(sycl::fmax(tCrC(i + 1, j, 0), 0.0f), w_reg[i + 1][j], acc1);
          acc2 = sycl::fma(sycl::fmax(tCrC(i + 2, j, 0), 0.0f), w_reg[i + 2][j], acc2);
          acc3 = sycl::fma(sycl::fmax(tCrC(i + 3, j, 0), 0.0f), w_reg[i + 3][j], acc3);
        }
      }
      const float output = (acc0 + acc1) + (acc2 + acc3);

      if (valid_kv) {
        out_row[kv_index] = output;
      }
    }
  }
};

// Q-resident multi-page speculative decode kernel for heads=32, index_dim=128,
// 2 <= next_n <= kMaxTokens, block_size in {64, 128}.
// Loads all next_n Q tokens and scales once into registers, then streams
// pages_per_wg KV pages (loading each KV page once) with zero Q reloads.
template <typename MqaPolicyT, int kMaxTokens>
class paged_mqa_logits_fp4_qres_spec_kernel_t
    : public paged_mqa_logits_fp4_xe3p_kernel_t<MqaPolicyT> {
 public:
  using Base = paged_mqa_logits_fp4_xe3p_kernel_t<MqaPolicyT>;
  using typename Base::Params;
  using typename Base::MMA;
  using typename Base::ElementInput;
  using typename Base::ElementScale;
  using typename Base::ScaleBlockShapeA;
  using typename Base::ScaleBlockShapeB;
  using Base::kBlockHeads;
  using Base::kBlockKV;
  using Base::kScaleGroup;
  using Base::mma_k;
  using Base::mma_k_tile;
  using Base::scale_fragment_count_a;
  using Base::scale_fragment_count_b;
  using Base::scale_fragment_size_a;
  using Base::scale_fragment_size_b;
  using Base::sg_m;
  using Base::sg_n;
  using Base::subgroup_size;
  using Base::threads_per_wg;

  static_assert(kBlockHeads == 32 && mma_k_tile == 128);
  static_assert(sg_m == 32 && sg_n == 16 && threads_per_wg == kBlockKV);
  static_assert(scale_fragment_size_a == 8 && scale_fragment_count_a == 1);
  static_assert(scale_fragment_size_b == 8 && scale_fragment_count_b == 1);

  CUTLASS_DEVICE
  void operator()(const Params& p, char* smem_buf) const {
    const int chunk_idx = int(BlockIdxX());
    const int batch_idx = int(BlockIdxY());
    const int local_id = int(ThreadIdxY());
    const int lane_id = local_id % subgroup_size;
    const int next_n_i = static_cast<int>(p.next_n);

    const int32_t context_len = p.context_ptr[batch_idx];
    const int64_t valid_len = cute::min(static_cast<int64_t>(context_len), p.max_model_len);
    const int64_t total_valid_blocks =
        cute::min(p.max_blocks, ceil_div(valid_len, kBlockKV));
    const int64_t first_block = static_cast<int64_t>(chunk_idx) * p.pages_per_wg;
    if (first_block >= total_valid_blocks) {
      return;
    }
    const int64_t end_block =
        cute::min(first_block + p.pages_per_wg, total_valid_blocks);

    // Cache weights [next_n, 32] in SLM (<= 768 B for kMaxTokens=6) to avoid
    // private-memory allocation from runtime-indexed weight arrays.
    float* w_smem = reinterpret_cast<float*>(smem_buf);
    const float* w_batch_ptr =
        p.weights_ptr + static_cast<int64_t>(batch_idx) * p.next_n * 32;
    const int total_weights = next_n_i * 32;
    for (int idx = local_id; idx < total_weights; idx += threads_per_wg) {
      w_smem[idx] = w_batch_ptr[idx];
    }

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);

    Tensor cQ = make_identity_tensor(make_shape(_32{}, _128{}));
    Tensor cKV = make_identity_tensor(make_shape(Int<kBlockKV>{}, _128{}));
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(0, _));

    using FragA = decltype(thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0)));
    using ScaleFragA = decltype(make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_a>, Int<scale_fragment_count_a>, _1>>{}));

    FragA tCrA[kMaxTokens];
    ScaleFragA scale_a_frag[kMaxTokens];

    const uint8_t* q_batch_ptr = p.q_ptr + static_cast<int64_t>(batch_idx) * p.q_stride0;
    const uint8_t* q_sf_batch_ptr =
        p.q_scales_ptr + static_cast<int64_t>(batch_idx) * p.q_scale_stride0;

    CUTE_UNROLL
    for (int t = 0; t < kMaxTokens; ++t) {
      if (t < next_n_i) {
        auto curr_q_tensor = make_tensor(
            reinterpret_cast<const ElementInput*>(
                q_batch_ptr + static_cast<int64_t>(t) * (32 * 64)),
            make_layout(make_shape(_32{}, _128{}), make_stride(_128{}, _1{})));
        auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
        auto thr_copy_q = copy_q.get_slice(local_id);
        auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
        Tensor tAgA = thr_copy_q.partition_S(gQ);
        auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
        copy(copy_q, prepared_q, tArA);
        reorder(tArA, tCrA[t]);

        const uint32_t* q_sf_u32 = reinterpret_cast<const uint32_t*>(
            q_sf_batch_ptr + static_cast<int64_t>(t) * (32 * 4));
        const uint32_t qa0 = q_sf_u32[lane_id];
        const uint32_t qa1 = q_sf_u32[lane_id + 16];
        CUTE_UNROLL
        for (int kg = 0; kg < 4; ++kg) {
          scale_a_frag[t](2 * kg, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa0 >> (kg * 8)));
          scale_a_frag[t](2 * kg + 1, 0, 0) =
              sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qa1 >> (kg * 8)));
        }
      }
    }

    barrier_arrive(ScopeWorkgroup);
    barrier_wait(ScopeWorkgroup);

    auto scale_b_fragment = make_tensor<ElementScale>(
        Layout<Shape<Int<scale_fragment_size_b>, Int<scale_fragment_count_b>, _1>>{});
    CUTE_UNROLL
    for (int kg = 0; kg < 4; ++kg) {
      scale_b_fragment(2 * kg + 1, 0, 0) = ElementScale(0);
    }

    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    Tensor tCrC0 = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor tCrC1 = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);

    using scale_a_vec_t = intel::vector_t<ElementScale, decltype(size(scale_a_frag[0]))::value>;
    using scale_b_vec_t = intel::vector_t<ElementScale, decltype(size(scale_b_fragment))::value>;
    auto scale_offsets = cutlass::gemm::collective::make_scaled_offsets<
        decltype(size<1>(tCrA[0].shape()))::value,
        decltype(size<1>(tCrB.shape()))::value,
        decltype(size<2>(tCrA[0].shape()))::value,
        mma_k,
        kScaleGroup,
        ScaleBlockShapeA,
        ScaleBlockShapeB>();
    auto scale_m_offsets = get<0>(scale_offsets);
    auto scale_n_offsets = get<1>(scale_offsets);
    auto scale_ak_offsets = get<2>(scale_offsets);
    auto scale_bk_offsets = get<3>(scale_offsets);

    constexpr int kEpiM0 = decltype(size<0>(tCrC0))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC0))::value;
    const int32_t* bt_row =
        p.block_tables_ptr + static_cast<int64_t>(batch_idx) * p.max_blocks;
    float* out_batch_base =
        p.out_ptr + static_cast<int64_t>(batch_idx) * p.next_n * p.max_model_len;

    auto prefetch_page = [&](int64_t logical_blk) {
      if (logical_blk >= end_block) return;
      const int32_t next_phys = bt_row[logical_blk];
      if (next_phys < 0 || next_phys >= p.num_blocks) return;
      const uint8_t* next_kv_base =
          p.kv_ptr + static_cast<int64_t>(next_phys) * p.kv_stride0;
      auto next_kv_tensor = make_tensor(
          reinterpret_cast<const ElementInput*>(next_kv_base),
          make_layout(make_shape(Int<kBlockKV>{}, _128{}), make_stride(_128{}, _1{})));
      auto copy_kv = make_block_2d_copy_B(mma, next_kv_tensor);
      auto prefetch_kv = make_block_2d_prefetch(copy_kv);
      auto thr_pf = prefetch_kv.get_slice(local_id);
      Tensor pBgB = thr_pf.partition_S(gKV);
      auto prepared_pf = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
      prefetch(prefetch_kv, prepared_pf);
    };
    prefetch_page(first_block);

    for (int64_t logical_block = first_block; logical_block < end_block; ++logical_block) {
      const int32_t physical_block = bt_row[logical_block];
      if (physical_block < 0 || physical_block >= p.num_blocks) {
        continue;
      }

      const int64_t block_start = logical_block * kBlockKV;
      const int64_t kv_index = block_start + local_id;
      const bool valid_kv = kv_index < valid_len;

      {
        const uint8_t* kv_base =
            p.kv_ptr + static_cast<int64_t>(physical_block) * p.kv_stride0;
        auto curr_kv_tensor = make_tensor(
            reinterpret_cast<const ElementInput*>(kv_base),
            make_layout(make_shape(Int<kBlockKV>{}, _128{}), make_stride(_128{}, _1{})));
        auto copy_kv = make_block_2d_copy_B(mma, curr_kv_tensor);
        auto thr_copy_kv = copy_kv.get_slice(local_id);
        auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
        Tensor tBgB = thr_copy_kv.partition_S(gKV);
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
        copy(copy_kv, prepared_kv, tBrB);
        reorder(tBrB, tCrB);
      }
      // Hide next random HBM KV page latency behind the 2..6 token BDPAS + epilogue.
      prefetch_page(logical_block + 1);

      const uint32_t qb0 = valid_kv
          ? reinterpret_cast<const uint32_t*>(
                p.kv_scales_ptr +
                static_cast<int64_t>(physical_block) * p.scale_stride0)[local_id]
          : 0u;
      CUTE_UNROLL
      for (int kg = 0; kg < 4; ++kg) {
        scale_b_fragment(2 * kg, 0, 0) =
            sycl::bit_cast<ElementScale>(static_cast<uint8_t>(qb0 >> (kg * 8)));
      }
      Tensor scale_b_view = make_tensor(
          recast<scale_b_vec_t>(scale_b_fragment).data(),
          make_layout(Shape<_1, decltype(size<1>(tCrB.shape())), _1>{}, Stride<_1, _0, _0>{}));

      auto run_gemm = [&](int t, auto& c_dst) {
        Tensor scale_a_view = make_tensor(
            recast<scale_a_vec_t>(scale_a_frag[t]).data(),
            make_layout(Shape<_1, decltype(size<1>(tCrA[t].shape())), _1>{}, Stride<_1, _0, _0>{}));
        gemm(
            mma.without_acc(),
            make_zip_tensor(tCrA[t], scale_a_view, scale_m_offsets, scale_ak_offsets),
            make_zip_tensor(tCrB, scale_b_view, scale_n_offsets, scale_bk_offsets),
            c_dst);
      };
      auto run_epi = [&](int t, auto const& c_src) {
        const int64_t q_offset = static_cast<int64_t>(context_len) - next_n_i + t;
        const float* wt = w_smem + t * 32;
        float acc0 = 0.0f, acc1 = 0.0f;
        CUTE_UNROLL
        for (int j = 0; j < kEpiM1; ++j) {
          CUTE_UNROLL
          for (int i = 0; i < kEpiM0; i += 2) {
            acc0 = sycl::fma(
                sycl::fmax(c_src(i + 0, j, 0), 0.0f), wt[get<0>(tCcC(i + 0, j, 0))], acc0);
            acc1 = sycl::fma(
                sycl::fmax(c_src(i + 1, j, 0), 0.0f), wt[get<0>(tCcC(i + 1, j, 0))], acc1);
          }
        }
        if (valid_kv && kv_index <= q_offset) {
          out_batch_base[static_cast<int64_t>(t) * p.max_model_len + kv_index] = acc0 + acc1;
        }
      };

      // Ping-pong tCrC0/tCrC1 so BDPAS(t+1) overlaps with epilogue(t).
      run_gemm(0, tCrC0);
      CUTE_UNROLL
      for (int t = 1; t < kMaxTokens; ++t) {
        if (t < next_n_i) {
          if (t & 1) {
            run_gemm(t, tCrC1);
            run_epi(t - 1, tCrC0);
          } else {
            run_gemm(t, tCrC0);
            run_epi(t - 1, tCrC1);
          }
        }
      }
      if ((next_n_i - 1) & 1) {
        run_epi(next_n_i - 1, tCrC1);
      } else {
        run_epi(next_n_i - 1, tCrC0);
      }
    }
  }
};

} // namespace

namespace FLASH_NAMESPACE {

// ============================================================================
// Non-Paged Prefill Launcher
// ============================================================================
torch::Tensor mqa_logits_fp4_xe3p(
    const torch::Tensor& q,            // [seq_len, heads, index_dim/2] uint8
    const torch::Tensor& q_scale,      // [seq_len, heads] int32 packed UE8M0
    const torch::Tensor& kv,           // [seq_len_kv, index_dim/2] uint8
    const torch::Tensor& kv_scale,     // [seq_len_kv] int32 packed UE8M0
    const torch::Tensor& weights,      // [seq_len, heads] float32
    const torch::Tensor& cu_seqlen_ks, // [seq_len] int32
    const torch::Tensor& cu_seqlen_ke, // [seq_len] int32
    bool clean_logits,
    int64_t seq_len,
    int64_t heads,
    int64_t index_dim,
    int64_t seq_len_kv) {

    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto logits = clean_logits
      ? torch::full(
        {seq_len, seq_len_kv}, neg_inf,
        torch::dtype(torch::kFloat).device(q.device()).requires_grad(false))
      : torch::empty(
        {seq_len, seq_len_kv},
        torch::dtype(torch::kFloat).device(q.device()).requires_grad(false));

  using Kernel = mqa_logits_fp4_xe3p_kernel_t<>;

  const int64_t packed_dim = index_dim / 2;

  TORCH_CHECK(index_dim % 64 == 0,
      "mqa_logits_fp4_xe3p: index_dim must be divisible by 64 (BDPAS requirement), got ", index_dim);
  TORCH_CHECK(q.stride(1) == packed_dim,
      "mqa_logits_fp4_xe3p: q head stride must be ", packed_dim, " (packed_dim), got ", q.stride(1));
  TORCH_CHECK(q.stride(2) == 1,
      "mqa_logits_fp4_xe3p: q last dim stride must be 1, got ", q.stride(2));
  TORCH_CHECK(q_scale.stride(0) == heads,
      "mqa_logits_fp4_xe3p: q_scale seq stride must be ", heads, ", got ", q_scale.stride(0));
  TORCH_CHECK(q_scale.stride(1) == 1,
      "mqa_logits_fp4_xe3p: q_scale last dim stride must be 1, got ", q_scale.stride(1));
  TORCH_CHECK(kv.stride(0) == packed_dim,
      "mqa_logits_fp4_xe3p: kv token stride must be ", packed_dim, " (packed_dim), got ", kv.stride(0));
  TORCH_CHECK(kv.stride(1) == 1,
      "mqa_logits_fp4_xe3p: kv last dim stride must be 1, got ", kv.stride(1));
  TORCH_CHECK(kv_scale.stride(0) == 1,
      "mqa_logits_fp4_xe3p: kv_scale must be contiguous, got stride ", kv_scale.stride(0));

  // Preserve all checks above, but avoid zero-sized repack/main dispatches.
  if (seq_len == 0 || seq_len_kv == 0) return logits;

  auto queue = c10::xpu::getCurrentXPUStream().queue();

  // --- Repack MXFP4 scales from K-major (per-head scales contiguous) to
  // MN-major (per-scale-group across M/N contiguous) so the main kernel can use
  // the hardware 2D block-load path instead of per-lane scalar gather. Scale
  // data is tiny; this is a cheap bandwidth pass on the same in-order queue,
  // ordered before the main kernel. Buffers are zero-filled so padded columns
  // carry scale 0 (matching the previous out-of-bounds gather semantics). ---
  const int64_t num_scale_k  = index_dim / Kernel::kScaleGroup;
  const int64_t heads_padded = ((heads + 63) / 64) * 64;
  const int64_t nkv_padded   = ((seq_len_kv + 63) / 64) * 64;

  // Resident-Q kernels use int32 intra-row column lookahead (n + 2 * kBlockKV);
  // keep a 512-column headroom below INT32_MAX so lookahead cannot overflow.
  constexpr int64_t kMaxResidentKvLen =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 512;
  const bool resident_h32_h64_d128 =
      (heads == 32 || heads == 64) && index_dim == 128 && seq_len_kv <= kMaxResidentKvLen;

  torch::Tensor q_sf_re;
  const ElementScale* q_sf_ptr = nullptr;
  auto kv_sf_re = (num_scale_k == 4)
      ? torch::empty(
            {num_scale_k * nkv_padded},
            torch::dtype(torch::kUInt8).device(q.device()).requires_grad(false))
      : torch::zeros(
            {num_scale_k * nkv_padded},
            torch::dtype(torch::kUInt8).device(q.device()).requires_grad(false));

  {
    const uint8_t* kv_sf_src =
        reinterpret_cast<const uint8_t*>(kv_scale.data_ptr<int32_t>());
    uint8_t* kv_sf_dst = kv_sf_re.data_ptr<uint8_t>();
    const int64_t nsk  = num_scale_k;
    const int64_t npad = nkv_padded;

    if (resident_h32_h64_d128) {
      // Resident H32/H64 D128 kernels read packed int32 UE8M0 q_scale directly.
      q_sf_ptr = reinterpret_cast<const ElementScale*>(q_scale.data_ptr<int32_t>());
    } else {
      q_sf_re = torch::zeros(
          {seq_len * num_scale_k * heads_padded},
          torch::dtype(torch::kUInt8).device(q.device()).requires_grad(false));
      const uint8_t* q_sf_src =
          reinterpret_cast<const uint8_t*>(q_scale.data_ptr<int32_t>());
      uint8_t* q_sf_dst     = q_sf_re.data_ptr<uint8_t>();
      const int64_t hpad    = heads_padded;
      const int64_t heads_c = heads;
      const size_t q_items  = static_cast<size_t>(seq_len * heads_c * nsk);
      struct QScaleKernel {
        const uint8_t* q_sf_src;
        uint8_t* q_sf_dst;
        int64_t nsk;
        int64_t hpad;
        int64_t heads_c;
        size_t q_items;
        void operator()(sycl::nd_item<1> item) const {
              if (item.get_global_id(0) >= q_items) return;
              const int64_t i  = static_cast<int64_t>(item.get_global_id(0));
              const int64_t k  = i % nsk;
              const int64_t hh = (i / nsk) % heads_c;
              const int64_t t  = i / (nsk * heads_c);
              q_sf_dst[t * (nsk * hpad) + k * hpad + hh] =
                  q_sf_src[t * (heads_c * nsk) + hh * nsk + k];
        }
      };
      deepklox::nd_launch_1d<class mqa_fp4_q_scale_repack>(
          queue, q_items,
          QScaleKernel{q_sf_src, q_sf_dst, nsk, hpad, heads_c, q_items});
      q_sf_ptr = reinterpret_cast<const ElementScale*>(q_sf_re.data_ptr<uint8_t>());
    }

    if (nsk == 4) {
      // Vectorized 4x4 byte transpose: each work-item reads 4 consecutive
      // packed int32 scales (16 B) and writes 4 coalesced uint32 words
      // (one per k=0..3), zero-filling the [seq_len_kv, npad) tail.
      const int64_t npad4 = npad / 4;
      const size_t kv_groups = static_cast<size_t>(npad4);
      const uint32_t* src32 = reinterpret_cast<const uint32_t*>(kv_sf_src);
      uint32_t* dst32 = reinterpret_cast<uint32_t*>(kv_sf_dst);
      struct KvScaleKernelK4 {
        const uint32_t* src32;
        uint32_t* dst32;
        int64_t seq_len_kv;
        int64_t npad4;
        size_t kv_groups;
        void operator()(sycl::nd_item<1> item) const {
          if (item.get_global_id(0) >= kv_groups) return;
          const int64_t g = static_cast<int64_t>(item.get_global_id(0));
          const int64_t n0 = g * 4;
          uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;
          if (n0 + 3 < seq_len_kv) {
            v0 = src32[n0 + 0];
            v1 = src32[n0 + 1];
            v2 = src32[n0 + 2];
            v3 = src32[n0 + 3];
          } else {
            if (n0 + 0 < seq_len_kv) v0 = src32[n0 + 0];
            if (n0 + 1 < seq_len_kv) v1 = src32[n0 + 1];
            if (n0 + 2 < seq_len_kv) v2 = src32[n0 + 2];
            if (n0 + 3 < seq_len_kv) v3 = src32[n0 + 3];
          }
          const uint32_t k0 = (v0 & 0xFFu) | ((v1 & 0xFFu) << 8) |
                              ((v2 & 0xFFu) << 16) | ((v3 & 0xFFu) << 24);
          const uint32_t k1 = ((v0 >> 8) & 0xFFu) | (((v1 >> 8) & 0xFFu) << 8) |
                              (((v2 >> 8) & 0xFFu) << 16) | (((v3 >> 8) & 0xFFu) << 24);
          const uint32_t k2 = ((v0 >> 16) & 0xFFu) | (((v1 >> 16) & 0xFFu) << 8) |
                              (((v2 >> 16) & 0xFFu) << 16) | (((v3 >> 16) & 0xFFu) << 24);
          const uint32_t k3 = (v0 >> 24) | ((v1 >> 24) << 8) |
                              ((v2 >> 24) << 16) | ((v3 >> 24) << 24);
          dst32[0 * npad4 + g] = k0;
          dst32[1 * npad4 + g] = k1;
          dst32[2 * npad4 + g] = k2;
          dst32[3 * npad4 + g] = k3;
        }
      };
      deepklox::nd_launch_1d<class mqa_fp4_kv_scale_repack_k4>(
          queue, kv_groups,
          KvScaleKernelK4{src32, dst32, seq_len_kv, npad4, kv_groups});
    } else {
      const size_t kv_items = static_cast<size_t>(seq_len_kv * nsk);
      struct KvScaleKernel {
        const uint8_t* kv_sf_src;
        uint8_t* kv_sf_dst;
        int64_t nsk;
        int64_t npad;
        size_t kv_items;
        void operator()(sycl::nd_item<1> item) const {
              if (item.get_global_id(0) >= kv_items) return;
              const int64_t i = static_cast<int64_t>(item.get_global_id(0));
              const int64_t k = i % nsk;
              const int64_t n = i / nsk;
              kv_sf_dst[k * npad + n] = kv_sf_src[n * nsk + k];
        }
      };
      deepklox::nd_launch_1d<class mqa_fp4_kv_scale_repack>(
          queue, kv_items,
          KvScaleKernel{kv_sf_src, kv_sf_dst, nsk, npad, kv_items});
    }
  }
  const ElementScale* kv_sf_ptr =
      reinterpret_cast<const ElementScale*>(kv_sf_re.data_ptr<uint8_t>());

  typename Kernel::Params params{
      reinterpret_cast<const ElementInput*>(q.data_ptr()),
      q_sf_ptr,
      reinterpret_cast<const ElementInput*>(kv.data_ptr()),
      kv_sf_ptr,
      weights.data_ptr<float>(),
      cu_seqlen_ks.data_ptr<int32_t>(),
      cu_seqlen_ke.data_ptr<int32_t>(),
      logits.data_ptr<float>(),
      seq_len,
      heads,
      index_dim,
      seq_len_kv,
      heads_padded,
      nkv_padded};

  auto launch_kernel = [&](auto kernel_tag, int64_t kv_blocks, int64_t q_blocks) {
    using LaunchKernel = decltype(kernel_tag);
    dim3 block(1, LaunchKernel::threads_per_wg, 1);
    // Fallback: swizzled (kv_block, q_token, 1). Resident Q: (1, q_token, 1).
    dim3 grid(kv_blocks, q_blocks, 1);
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid  = compat::dim3(grid.x, grid.y, grid.z);
    const int smem_size = static_cast<int>(LaunchKernel::kBlockHeads * sizeof(float));

#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
    using namespace compat::experimental;
    auto event = launch<cutlass::device_kernel<LaunchKernel>>(
        launch_policy{
            sycl_grid,
            sycl_block,
            local_mem_size{static_cast<std::size_t>(smem_size)},
            kernel_properties{
                sycl_exp::sub_group_size<cute::intel::sg_size>,
                DEEPKLOX_GRF_PROP(512)}},
        queue,
        params);
#else
    compat::experimental::launch_properties launch_props{
        sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        sycl::ext::oneapi::experimental::sub_group_size<cute::intel::sg_size>,
        DEEPKLOX_GRF_PROP(512)};
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    auto event =
        compat::experimental::launch<cutlass::device_kernel<LaunchKernel>, LaunchKernel>(
            policy, queue, params);
#endif
  };

  // Keep only specialization eligibility; choose Q/KV length thresholds after
  // measuring both production paths, not from diagnostic timings.
  auto launch_resident_prefill = [&](auto kernel_tag) {
    using LaunchKernel = decltype(kernel_tag);
    constexpr int64_t kTargetPrefillWGs = 512;
    const int64_t total_kv_tiles = cute::ceil_div(seq_len_kv, int64_t(LaunchKernel::kBlockKV));
    int64_t kv_splits = seq_len > 0
        ? cute::min(total_kv_tiles, cute::max(int64_t(1), cute::ceil_div(kTargetPrefillWGs, seq_len)))
        : 1;
    // For long-KV rows (row stride >= 256 KB), cap each split to <= 31 tiles
    // with an odd tiles_per_split so concurrent 32-WG groups spread across all
    // L2 banks instead of locking onto one bank.
    if (seq_len >= 512 && seq_len_kv >= 65536) {
      constexpr int64_t kMaxTilesPerSplit = (LaunchKernel::kBlockKV == 256) ? 31 : 63;
      const int64_t min_splits = cute::ceil_div(total_kv_tiles, kMaxTilesPerSplit);
      kv_splits = cute::min(total_kv_tiles, cute::max(kv_splits, min_splits));
      while (kv_splits < total_kv_tiles && (cute::ceil_div(total_kv_tiles, kv_splits) % 2 == 0)) {
        ++kv_splits;
      }
    }
    // grid.x walks query tokens and grid.y KV splits so consecutive WGs share
    // the same KV split in L2 while short splits prevent long-WG convoy stalls.
    launch_kernel(kernel_tag, seq_len, kv_splits);
  };
  constexpr int64_t kStreamOutMinBytes = 64LL * 1024 * 1024;
  const bool stream_out =
      (seq_len * seq_len_kv * static_cast<int64_t>(sizeof(float)) >= kStreamOutMinBytes) &&
      (reinterpret_cast<uintptr_t>(logits.data_ptr<float>()) % 64 == 0) &&
      (seq_len_kv % 16 == 0);
  if (resident_h32_h64_d128 && heads == 64) {
    if (stream_out) {
      launch_resident_prefill(
          mqa_logits_fp4_resident_q_kernel_t<w4a16_policy_h64_n_128, true>{});
    } else {
      launch_resident_prefill(
          mqa_logits_fp4_resident_q_kernel_t<w4a16_policy_h64_n_128, false>{});
    }
  } else if (resident_h32_h64_d128 && heads == 32) {
    if (stream_out) {
      launch_resident_prefill(
          mqa_logits_fp4_resident_q_kernel_t<w4a16_policy_h32_n_256, true>{});
    } else {
      launch_resident_prefill(
          mqa_logits_fp4_resident_q_kernel_t<w4a16_policy_h32_n_256, false>{});
    }
  } else if (heads == 4 && index_dim == 128) {
    using K4 = mqa_logits_fp4_h4_chunked_kernel_t<4>;
    launch_kernel(K4{},
                  cute::ceil_div(seq_len_kv, int64_t(K4::kBlockKV * K4::kNTiles)),
                  cute::ceil_div(seq_len, int64_t(K4::kTokens)));
  } else {
    launch_kernel(Kernel{}, cute::ceil_div(seq_len_kv, int64_t(Kernel::kBlockKV)), seq_len);
  }

  return logits;
}

torch::Tensor paged_mqa_logits_fp4_xe3p(
    const torch::Tensor& q,
    const torch::Tensor& q_scales,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& context_lens,
    const torch::Tensor& block_tables,
    bool clean_logits,
    int64_t batch_size,
    int64_t next_n,
    int64_t heads,
    int64_t index_dim,
    int64_t num_blocks,
    int64_t block_size,
    int64_t max_blocks,
    int64_t max_model_len) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    // Native H4 kernels write -inf for masked columns themselves.
    const bool native_h4 = heads == 4 && (next_n == 1 || next_n == 4) &&
                           index_dim == 128 && block_size == 64;
    auto logits = clean_logits && !native_h4
      ? torch::full(
        {batch_size * next_n, max_model_len}, neg_inf,
        torch::dtype(torch::kFloat).device(q.device()).requires_grad(false))
      : torch::empty(
        {batch_size * next_n, max_model_len},
        torch::dtype(torch::kFloat).device(q.device()).requires_grad(false));

  if (batch_size == 0 || next_n == 0) {
    return logits;
  }

  const auto* q_ptr = reinterpret_cast<const uint8_t*>(q.data_ptr());
  const auto* q_scale_ptr = reinterpret_cast<const uint8_t*>(q_scales.data_ptr());
  const auto* kv_ptr = reinterpret_cast<const uint8_t*>(kv.data_ptr());
  const auto* scale_ptr = reinterpret_cast<const uint8_t*>(kv_scales.data_ptr());
  const float* weights_ptr = weights.data_ptr<float>();
  const int32_t* context_ptr = context_lens.data_ptr<int32_t>();
  const int32_t* block_tables_ptr = block_tables.data_ptr<int32_t>();
  float* out_ptr = logits.data_ptr<float>();

  const int64_t q_stride0 = q.stride(0);
  const int64_t q_stride1 = q.stride(1);
  const int64_t q_stride2 = q.stride(2);
  const int64_t q_stride3 = q.stride(3);
  const int64_t q_scale_stride0 = q_scales.stride(0);
  const int64_t q_scale_stride1 = q_scales.stride(1);
  const int64_t q_scale_stride2 = q_scales.stride(2);
  const int64_t kv_stride0 = kv.stride(0);
  const int64_t kv_stride1 = kv.stride(1);
  const int64_t kv_stride3 = kv.stride(3);
  const int64_t scale_stride0 = kv_scales.stride(0);
  const int64_t scale_stride1 = kv_scales.stride(1);
  const int64_t q_packed_dim = q.size(3);
  const int64_t q_scale_groups = q_scales.size(3);
  const int64_t packed_dim = kv.size(3);
  const int64_t scale_groups = kv_scales.size(3);

  TORCH_CHECK(q_packed_dim * 2 == index_dim, "q packed index_dim mismatch");
  TORCH_CHECK(q_scale_groups * 32 == index_dim, "q scale groups mismatch");
  TORCH_CHECK(q_stride1 == heads * q_packed_dim, "q next_n stride mismatch for packed q");
  TORCH_CHECK(q_stride2 == q_packed_dim, "q head stride mismatch for packed q");
  TORCH_CHECK(q_stride3 == 1, "q packed last dim stride mismatch");
  TORCH_CHECK(
      q_scale_stride1 == heads * q_scale_groups,
      "q_scales next_n stride mismatch");
  TORCH_CHECK(q_scale_stride2 == q_scale_groups, "q_scales head stride mismatch");
  TORCH_CHECK(q_scales.stride(3) == 1, "q_scales last dim stride mismatch");
  TORCH_CHECK(packed_dim * 2 == index_dim, "kv packed index_dim mismatch");
  TORCH_CHECK(scale_groups * 32 == index_dim, "kv scale groups mismatch");
  TORCH_CHECK(kv_stride1 == packed_dim, "kv packed stride mismatch");
  TORCH_CHECK(kv_stride3 == 1, "kv packed last dim stride mismatch");
  TORCH_CHECK(scale_stride1 == scale_groups, "kv_scales packed stride mismatch");
  TORCH_CHECK(kv_scales.stride(3) == 1, "kv_scales last dim stride mismatch");

  auto queue = c10::xpu::getCurrentXPUStream().queue();

  auto launch_kernel = [&](auto kernel,
                           int64_t grid_x,
                           int64_t grid_y,
                           int smem_size,
                           int32_t pages_per_wg,
                           auto grf_size) {
    using Kernel = decltype(kernel);
    constexpr int kGrfSize = decltype(grf_size)::value;

    dim3 block(1, Kernel::threads_per_wg, 1);
    dim3 grid(grid_x, grid_y, 1);

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    typename Kernel::Params params{
        q_ptr,
        q_scale_ptr,
        kv_ptr,
        scale_ptr,
        weights_ptr,
        context_ptr,
        block_tables_ptr,
        out_ptr,
        batch_size,
        next_n,
        heads,
        index_dim,
        num_blocks,
        block_size,
        max_blocks,
        max_model_len,
        q_packed_dim,
        q_scale_groups,
        packed_dim,
        scale_groups,
        q_stride0,
        q_scale_stride0,
        kv_stride0,
        scale_stride0,
        pages_per_wg};

#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
    using namespace compat::experimental;
    auto event = launch<cutlass::device_kernel<Kernel>>(
        launch_policy{
            sycl_grid,
            sycl_block,
            local_mem_size{static_cast<std::size_t>(smem_size)},
            kernel_properties{
                sycl_exp::sub_group_size<16>,
                DEEPKLOX_GRF_PROP(kGrfSize)}},
        queue,
        params);
#else
    compat::experimental::launch_properties launch_props{
        sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(kGrfSize)};
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
        policy, queue, params);
#endif
  };

  const int64_t block_count = ceil_div(max_model_len, block_size);
  auto launch_legacy = [&](auto kernel) {
    using Kernel = decltype(kernel);
    launch_kernel(
        kernel,
        batch_size,
        block_count,
        static_cast<int>(Kernel::kBlockHeads * sizeof(float)),
        1,
        std::integral_constant<int, 128>{});
  };

  auto launch_h4 = [&](auto next_n_tag) {
    constexpr int kNextN = decltype(next_n_tag)::value;
    if (clean_logits)
      launch_legacy(paged_mqa_logits_fp4_h4_kernel_t<kNextN, true>{});
    else
      launch_legacy(paged_mqa_logits_fp4_h4_kernel_t<kNextN, false>{});
  };

  const bool k128_aligned =
      (heads == 32 || heads == 64) && index_dim == 128 &&
      (block_size == 64 || block_size == 128) &&
      (reinterpret_cast<uintptr_t>(q_scale_ptr) % 4 == 0) &&
      (reinterpret_cast<uintptr_t>(scale_ptr) % 4 == 0) &&
      (q_scale_stride0 % 4 == 0) && (scale_stride0 % 4 == 0);
  const bool resident_k128 = k128_aligned && next_n == 1;
  const bool spec_k128 =
      k128_aligned && heads == 32 && next_n >= 2 && next_n <= 6 && (q_scale_stride1 % 4 == 0);
  // maximum_registers<192> needs DPC++ 2026.4; older compilers take 128 (no spill).
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
  constexpr int kH32Grf = 192;
#else
  constexpr int kH32Grf = 128;
#endif

  if (native_h4 && next_n == 1) {
    launch_h4(cute::Int<1>{});
  } else if (native_h4 && next_n == 4) {
    launch_h4(cute::Int<4>{});
  } else if (resident_k128) {
    constexpr int64_t kTargetWGs = 2048;
    constexpr int64_t kMaxPagesPerWG = 8;
    const int64_t target_chunks = cute::max(int64_t(1), ceil_div(kTargetWGs, batch_size));
    const int32_t pages_per_wg = static_cast<int32_t>(
        cute::min(kMaxPagesPerWG, cute::max(int64_t(1), block_count / target_chunks)));
    const int64_t num_chunks = ceil_div(block_count, int64_t(pages_per_wg));
    if (heads == 32 && block_size == 64) {
      launch_kernel(
          paged_mqa_logits_fp4_h32_k128_kernel_t<w4a16_policy_m_32_n_64_k_128>{},
          num_chunks,
          batch_size,
          0,
          pages_per_wg,
          std::integral_constant<int, kH32Grf>{});
    } else if (heads == 32 && block_size == 128) {
      launch_kernel(
          paged_mqa_logits_fp4_h32_k128_kernel_t<w4a16_policy_m_32_n_128_k_128>{},
          num_chunks,
          batch_size,
          0,
          pages_per_wg,
          std::integral_constant<int, kH32Grf>{});
    } else if (heads == 64 && block_size == 64) {
      launch_kernel(
          paged_mqa_logits_fp4_h32_k128_kernel_t<w4a16_policy_m_64_n_64_k_128>{},
          num_chunks,
          batch_size,
          0,
          pages_per_wg,
          std::integral_constant<int, 256>{});
    } else {
      launch_kernel(
          paged_mqa_logits_fp4_h32_k128_kernel_t<w4a16_policy_m_64_n_128_k_128>{},
          num_chunks,
          batch_size,
          0,
          pages_per_wg,
          std::integral_constant<int, 256>{});
    }
  } else if (spec_k128) {
    const int64_t target_wgs = (block_size == 128) ? 256 : 512;
    constexpr int64_t kMaxPagesPerWG = 64;
    // Floor-divide so num_chunks * batch_size <= target_wgs (no tiny tail wave).
    const int64_t target_chunks = cute::max(int64_t(1), target_wgs / batch_size);
    const int32_t pages_per_wg = static_cast<int32_t>(
        cute::min(kMaxPagesPerWG, cute::max(int64_t(1), ceil_div(block_count, target_chunks))));
    const int64_t num_chunks = ceil_div(block_count, int64_t(pages_per_wg));
    const int w_smem_bytes = static_cast<int>(next_n * 32 * sizeof(float));
    if (block_size == 64) {
      if (next_n <= 4) {
        launch_kernel(
            paged_mqa_logits_fp4_qres_spec_kernel_t<w4a16_policy_m_32_n_64_k_128, 4>{},
            num_chunks,
            batch_size,
            w_smem_bytes,
            pages_per_wg,
            std::integral_constant<int, 512>{});
      } else {
        launch_kernel(
            paged_mqa_logits_fp4_qres_spec_kernel_t<w4a16_policy_m_32_n_64_k_128, 6>{},
            num_chunks,
            batch_size,
            w_smem_bytes,
            pages_per_wg,
            std::integral_constant<int, 512>{});
      }
    } else {
      if (next_n <= 4) {
        launch_kernel(
            paged_mqa_logits_fp4_qres_spec_kernel_t<w4a16_policy_m_32_n_128_k_128, 4>{},
            num_chunks,
            batch_size,
            w_smem_bytes,
            pages_per_wg,
            std::integral_constant<int, 512>{});
      } else {
        launch_kernel(
            paged_mqa_logits_fp4_qres_spec_kernel_t<w4a16_policy_m_32_n_128_k_128, 6>{},
            num_chunks,
            batch_size,
            w_smem_bytes,
            pages_per_wg,
            std::integral_constant<int, 512>{});
      }
    }
  } else if (block_size == 64) {
    launch_legacy(paged_mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_m_32>{});
  } else if (block_size == 128) {
    launch_legacy(paged_mqa_logits_fp4_xe3p_kernel_t<w4a16_policy_m_32_n_128>{});
  } else {
    TORCH_CHECK(
        false,
        "paged_mqa_logits_fp4 currently only supports block_size in {64, 128}, but got ",
        block_size);
  }

  return logits;
}

} // namespace FLASH_NAMESPACE
