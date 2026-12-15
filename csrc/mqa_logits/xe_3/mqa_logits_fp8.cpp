/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#include <limits>
#include <type_traits>
#include <sycl/sycl.hpp>
#include "../../register_policy.h"

#include <torch/all.h>

#include "cutlass/kernel_hardware_info.h"
#include "cutlass/device_kernel.h"
#include "cutlass/cutlass.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/platform/platform.h"
#include "cutlass/kernel_hardware_info.h"
#include "cutlass/device_kernel.h"
#include "cutlass/util/packed_stride.hpp"
#include "cute/tensor.hpp"
#include "cute/atom/copy_traits_xe_2d.hpp"
#include "cute/atom/copy_traits_xe_load_store.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"


#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/algorithm/subgroup_algorithms.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cute/util/compat/device.hpp"
#include "cute/util/compat/dims.hpp"
#include "cute/util/compat/launch_policy.hpp"

#include "../../utils.h"
#include "../../namespace_config.h"
#include "../mqa_logits_fp8.h"


using namespace cute;

class mma_policy_base {
 public:
  using WGTile = Shape<_256, _256, _32>;
  using SGLayout = Layout<Shape<_8, _4, _1>, Stride<_4, _1, _0>>;

  // Copy can be turned for better performance
  using GmemTiledCopyA = void;  // same as make_block_2d_copy_A
  using GmemTiledCopyB = void;  // same as make_block_2d_copy_B
  using GmemTiledCopyD = void;  // same as make_block_2d_copy_D
};


class w8a8_policy_m_32 : public mma_policy_base {
 public:
  using WGTile = Shape<_32, _64, _32>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


// Merged head_tile policy: WGTile M=64 covers all num_heads(=64) in a single
// head_tile (head_tile_count=1), eliminating redundant KV/weights reloads and
// the extra per-head_tile barriers. SGLayout stays <1,4,1> so threads_per_wg=64
// and head reduction remains intra-subgroup. Accumulator grows to 64 fp32/wi
// (4 GRF), far below the 512-GRF budget.
class w8a8_policy_m_64 : public mma_policy_base {
 public:
  using WGTile = Shape<_64, _64, _32>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


// Paged block_size=128 variant of w8a8_policy_m_64: N doubles 64->128 to match
// a 128-token page, and SGLayout's N-subgroup count doubles 4->8 in lockstep
// (sg_n stays 64/4=16 == 128/8=16). This keeps the per-work-item accumulator
// footprint identical to the block_size=64 policy (no extra GRF pressure) and
// preserves threads_per_wg == kBlockKV, which the paged kernel relies on to
// map ThreadIdxY directly to the kv-column index within the page.
class w8a8_policy_m_64_n_128 : public mma_policy_base {
 public:
  using WGTile = Shape<_64, _128, _32>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};


class w8a8_policy_m_32_n_128 : public mma_policy_base {
 public:
  using WGTile = Shape<_32, _128, _32>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};


class w8a8_policy_m_32_n_64_k_64 : public mma_policy_base {
 public:
  using WGTile = Shape<_32, _64, _64>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


class w8a8_policy_m_32_n_128_k_64 : public mma_policy_base {
 public:
  using WGTile = Shape<_32, _128, _64>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};


// Wide-N policy: widen the KV (N) tile to 256 so each workgroup covers 4x more
// kv columns per pass. This cuts the number of kv_blocks along seq_len_kv by 4x
// (grid.y = ceil_div(seq_len_kv, 256)), which directly reduces how many times
// each token's Q is re-loaded from DRAM (Q reload count == #kv_blocks). SGLayout
// grows to <1,8,1> (8 N-subgroups) so threads_per_wg = 8*16 = 128. With N=256
// and 8 N-subgroups*16 lanes = 128 atom-columns, each work-item now owns
// 256/128 = 2 kv columns (MMA N-repeat = 2). Accumulator = 64 heads * 2 cols =
// 128 fp32/wi (8 GRF), still well within the 512-GRF budget.
class w8a8_policy_n_256 : public mma_policy_base {
 public:
  using WGTile = Shape<_64, _256, _32>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};


// H64 policy with an N128/K64 tile and four N-subgroups.
class w8a8_policy_h64_n128 : public mma_policy_base {
 public:
  using WGTile = Shape<_64, _128, _64>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


// H32 policy with an N256/K64 tile and four N-subgroups.
class w8a8_policy_h32_n256 : public mma_policy_base {
 public:
  using WGTile = Shape<_32, _256, _64>;
  using SGLayout = Layout<Shape<_1, _4, _1>, Stride<_4, _1, _0>>;
};


template <typename ElementMMA>
class fp8_mqa_logits_kernel_t {

public:
  // get the proper dpas mma atom.
  // the mma atom shape is m8n16k16
  using MMAOperation = XE_DPAS_TT<8, float, ElementMMA>;

  using MqaPolicy = w8a8_policy_h64_n128;
  using WGTile = typename MqaPolicy::WGTile;
  using SGLayout = typename MqaPolicy::SGLayout;

  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;

  // ------
  // the output tile sg tiling look like:
  // | sg0: m0~7 n0~15   | sg1: m0~7 n16~31   | sg2: m0~7 n32~47   | sg3: m0~7 n48~63   |, iter 0
  // | sg0: m8~15 n0~15  | sg1: m8~15 n16~31  | sg2: m8~15 n32~47  | sg3: m8~15 n48~63  |, iter 1
  // | sg0: m16~23 n0~15 | sg1: m16~23 n16~31 | sg2: m16~23 n32~47 | sg3: m16~23 n48~63 |, iter 2
  // | sg0: m24~31 n0~15 | sg1: m24~31 n16~31 | sg2: m24~31 n32~47 | sg3: m24~31 n48~63 |, iter 3
  // inside each sg, the work-items tiling look like (take sg0 as example):
  // | wi0: m0~7 n0 | wi1: m0~7 n1 | wi2: m0~7 n2 | ... | wi15: m0~7 n15 |
  // ------

  static constexpr int64_t kBlockHeads = get<0>(typename MqaPolicy::WGTile{}); // 64
  static constexpr int64_t kBlockKV = get<1>(typename MqaPolicy::WGTile{}); // 128
  static constexpr int64_t mma_k_tile = get<2>(typename MqaPolicy::WGTile{}); // 64
  static constexpr int64_t threads_per_wg = size(MMA{}); // 4x16=64

  class Params {
    public:
      const float_e4m3_t* q_ptr; // (seq_len, num_heads, head_dim), dtype float8
      const float_e4m3_t* kv_ptr; // (seq_len_kv, head_dim), dtype float8
      const float* scales_ptr; // (seq_len_kv), dtype float32
      const float* weights_ptr; // (seq_len, num_heads), dtype float32
      const int32_t* ks_ptr; // (seq_len), dtype int32
      const int32_t* ke_ptr; // (seq_len), dtype int32
      float* out_ptr; // (seq_len, seq_len_kv), dtype float32
      int64_t seq_len;
      int64_t num_heads;
      int64_t head_dim;
      int64_t seq_len_kv;
      // Resident-Q only: KV rows per grid.y split (a kBlockKV multiple), 0 = no split.
      int64_t kv_split_len = 0;
  };

  CUTLASS_DEVICE
  void operator()(const Params& p, char* smem_buf) const {
    auto q_tensor = make_tensor(p.q_ptr, make_layout(make_shape(p.seq_len, p.num_heads, p.head_dim), make_stride(p.num_heads * p.head_dim, p.head_dim, _1{})));
    auto kv_tensor = make_tensor(p.kv_ptr, make_layout(make_shape(p.seq_len_kv, p.head_dim), make_stride(p.head_dim, _1{})));
    auto scales_tensor = make_tensor(p.scales_ptr, make_layout(make_shape(p.seq_len_kv), make_stride(_1{})));
    auto weights_tensor = make_tensor(p.weights_ptr, make_layout(make_shape(p.seq_len, p.num_heads), make_stride(p.num_heads, _1{})));
    auto ks_tensor = make_tensor(p.ks_ptr, make_layout(make_shape(p.seq_len), make_stride(_1{})));
    auto ke_tensor = make_tensor(p.ke_ptr, make_layout(make_shape(p.seq_len), make_stride(_1{})));
    auto out_tensor = make_tensor(p.out_ptr, make_layout(make_shape(p.seq_len, p.seq_len_kv), make_stride(p.seq_len_kv, _1{})));

    auto num_heads = p.num_heads;
    auto head_dim = p.head_dim;
    auto seq_len = p.seq_len;
    auto seq_len_kv = p.seq_len_kv;
    
    const float neg_inf = -std::numeric_limits<float>::infinity();

    // Get workgroup and local IDs.
    // WG scheduling swizzle: kv_block is the fast-varying grid.x, q_token the
    // slow grid.y. Consecutive workgroups (X-fastest linear dispatch) then share
    // the same Q token while sweeping all kv_blocks, keeping that token's Q
    // resident in L1/L2 so it is loaded from HBM once instead of grid.y times.
    // (KV is only ~1MB total and stays L2-resident regardless.)
    const auto kv_block_idx = int(BlockIdxX());
    const auto q_token_idx = int(BlockIdxY());
    auto local_id = int(ThreadIdxY());

    // get tensor slice for current query sequence
    Tensor curr_q_tensor = q_tensor(q_token_idx, _, _); // (num_heads, head_dim)
    Tensor curr_weights_tensor = weights_tensor(q_token_idx, _); // (num_heads)
    Tensor curr_out_tensor = out_tensor(q_token_idx, _); // (seq_len_kv)
    int32_t ks = ks_tensor(q_token_idx);
    int32_t ke = ke_tensor(q_token_idx);

    const int64_t kv_block_start = kv_block_idx * kBlockKV;
    if (kv_block_start >= seq_len_kv) {
      return;
    }
    const int64_t kv_block_end = cute::min(kv_block_start + kBlockKV, seq_len_kv);

    // If the whole KV tile is outside [ks, ke), skip GEMM.
    if (ke <= kv_block_start || ks >= kv_block_end) {
      return;
    }

    // Create proxy coordinate tensors for each global tensor
    Tensor cQ = make_identity_tensor(curr_q_tensor.shape());   // (num_heads, head_dim)
    Tensor cKV = make_identity_tensor(kv_tensor.shape());   // (seq_len_kv, head_dim)
    Tensor cScales = make_identity_tensor(scales_tensor.shape()); // (seq_len_kv)
    Tensor cWeights = make_identity_tensor(curr_weights_tensor.shape());   // (num_heads)
    Tensor cOut = make_identity_tensor(curr_out_tensor.shape());   // (seq_len_kv)

    // Split GEMM into workgroup tiles, and identify our workgroup's tile (wg_coord)
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk(); // (m,n,k) = (64,64,32)
    auto wg_coord = make_coord(q_token_idx, kv_block_idx, 0);

    // Local tiles for the current workgroup
    Tensor gQ = local_tile(cQ, select<0,2>(wg_tile), make_coord(_, _));  // (kBlockHeads, mma_k_tile, h, k)
    Tensor gKV = local_tile(cKV, select<1,2>(wg_tile), make_coord(kv_block_idx,_));  // (kBlockKV, mma_k_tile, k)
    Tensor gScales = local_tile(cScales, select<1>(wg_tile), make_coord(kv_block_idx)); // (kBlockKV)
    Tensor gWeights = local_tile(cWeights, select<0>(wg_tile), make_coord(_)); // (kBlockHeads, h)
    Tensor gOut = local_tile(cOut, select<1>(wg_tile), make_coord(kv_block_idx)); // (kBlockKV)

    // Create block 2D TiledCopies
    auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);

    // Slice TiledCopy/TiledMMA operations to thread (work-item) level
    auto thr_mma    =    mma.get_slice(local_id);
    auto thr_copy_q = copy_q.get_slice(local_id);
    auto thr_copy_kv = copy_kv.get_slice(local_id);

    // Register fragments for MMA
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_,_,0,0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_,_,0));

    // Register fragments for copies
    auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0,0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_,_,0));

    // Partition global tensor (proxies) for copies
    Tensor tAgA = thr_copy_q.partition_S(gQ); 
    Tensor tBgB = thr_copy_kv.partition_S(gKV);

    // Partition C
    Tensor tCrC = partition_fragment_C(mma, select<0,1>(wg_tile)/*m64n64*/);

    // Create prefetch TiledCopy instances
    auto prefetch_q = make_block_2d_prefetch(copy_q);
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);

    auto thr_prefetch_q = prefetch_q.get_slice(local_id);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);

    // Partition global tensor (proxies) for prefetch
    // TODO: why the prefetch partitioned shape is different from the copy?
    auto pAgA = thr_prefetch_q.partition_S(gQ);
    auto pBgB = thr_prefetch_kv.partition_S(gKV);

    // Prefetch distance, in units of k tiles
    const int prefetch_dist = 3;

    int head_tile_count = ceil_div(num_heads, kBlockHeads);
    int k_tile_count = ceil_div(head_dim, mma_k_tile);
    // ------
    // Kernel
    // ------

    const SPIRVScope barrier_scope = ScopeWorkgroup; // workgroup scope barrier

    // Coordinate tensor over the C tile (M=heads, N=kv columns). Partitioned the
    // same way as tCrC, so tCcC(i,j,k) gives the (head, kv_col_local) that each
    // register element maps to. Each wi owns size<2>(tCrC) kv columns now.
    Tensor cC = make_identity_tensor(select<0,1>(wg_tile)); // (kBlockHeads, kBlockKV)
    Tensor tCcC = thr_mma.partition_C(cC);

    float* weights_smem = reinterpret_cast<float*>(smem_buf);

    // for loop along num_heads dimension with step size of kBlockHeads to cover the whole num_heads dimension
    for (int64_t head_tile = 0; head_tile < head_tile_count; head_tile++) {
      int k_tile_prefetch = 0;
      clear(tCrC);

      // One hardware payload per copy atom, prepared once for this K sweep.
      // Demand and prefetch own independent handles; both restart at K=0
      // for each head tile. See the sycl-tla examples.
      auto prepared_q = prepare_payloads(copy_q, tAgA(_,_,_,head_tile,0));
      auto prepared_kv = prepare_payloads(copy_kv, tBgB(_,_,_,0));
      auto prepared_prefetch_q = prepare_payloads(prefetch_q, pAgA(_,_,_,head_tile,0));
      auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_,_,_,0));
      constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

      // Synchronize shared-memory reuse across head tiles.
      barrier_arrive(barrier_scope);
      barrier_wait(barrier_scope);

      if (local_id < kBlockHeads) {
        weights_smem[local_id] = curr_weights_tensor(head_tile * kBlockHeads + local_id);
      }

      barrier_arrive(barrier_scope);
      barrier_wait(barrier_scope);

      // Warm up loops with prefetch first k tile to L1
      CUTE_UNROLL
       for (; k_tile_prefetch < prefetch_dist && k_tile_prefetch < k_tile_count;
         k_tile_prefetch++) {
        prefetch(prefetch_q, prepared_prefetch_q);
        prefetch(prefetch_kv, prepared_prefetch_kv);
        prepared_prefetch_q += k_payload_step;
        prepared_prefetch_kv += k_payload_step;
      }

      // for loop along head_dim dimension with step size of mma_k_tile to cover the whole head_dim dimension
      for (int64_t k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
        // Split barrier keeping threads loosely together 
        barrier_arrive(barrier_scope);

        // load q and kv tiles from global memory to registers
        copy(copy_q, prepared_q, tArA);
        copy(copy_kv, prepared_kv, tBrB);
        prepared_q += k_payload_step;
        prepared_kv += k_payload_step;

        // prefetch next k tiles to L1
        if (k_tile_prefetch < k_tile_count) {
          prefetch(prefetch_q, prepared_prefetch_q);
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_q += k_payload_step;
          prepared_prefetch_kv += k_payload_step;
        }

        // Shuffle data from copy fragments to MMA fragments
        // and convert from fp8 to bf16
        reorder(tArA, tCrA);
        reorder(tBrB, tCrB);

        // Accumulate C += A * B
        gemm(mma, tCrA, tCrB, tCrC);
        barrier_wait(barrier_scope);
      }

      // Epilogue: each wi owns size<2>(tCrC) kv columns; for each column reduce
      // over its heads (spread across modes 0/1) applying relu -> weight, then a
      // single per-column scale. Kept column-outer so only ONE accumulator is
      // live at a time (same register pressure as before) -- head-outer would
      // force size<2> live accumulators. scale is hoisted OUT of the head
      // reduction via relu(C*scale) = scale*relu(C) (one mul/column instead of
      // one per head element); valid because the FP8 quantization scale
      // (amax/448, clamped) is strictly positive.

      // Cache this wi's per-head weights into registers ONCE. The head index
      // depends only on (i, j), not on the kv column k, so the same weights are
      // reused across all size<2> columns; loading them once turns 256 SLM reads
      // into 64 (one per head) at the cost of size<0>*size<1> GRF/subgroup.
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

      CUTE_UNROLL
      for (int k = 0; k < size<2>(tCrC); k++) {
        const int64_t col_local = get<1>(tCcC(0, 0, k));
        const int64_t kv_index = kv_block_start + col_local;

        float output = 0.0f;
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; i++) {
          CUTE_UNROLL
          for (int j = 0; j < kEpiM1; j++) {
            const float relu_c = tCrC(i, j, k) > 0.0f ? tCrC(i, j, k) : 0.0f;
            output += relu_c * w_reg[i][j];
          }
        }

        // Apply the per-column scale once after the head reduction, only for
        // columns that are actually written back (the guard already implies
        // kv_index < seq_len_kv, so the scale read is always in bounds).
        if (kv_index < seq_len_kv && kv_index >= ks && kv_index < ke) {
          curr_out_tensor(kv_index) = output * scales_tensor(kv_index);
        }
      }
    }
  }
};


// Production H32/H64 D128 specialization: populate two resident K64 Q
// fragments while computing the first valid N tile, then reuse them in one
// token/WG.
// The policy selects an exact M tile so neither variant reads padded Q heads.
// Per-SG packed storage lower bound depends on the selected M/N tile;
// weights, copy temporaries and payloads are extra. H32 halves C and Q storage.
// kTokensPerWG > 1 stacks adjacent tokens along M so they share each KV tile.
template <typename ElementMMA, typename MqaPolicy, int kTokensPerWG = 1, bool kStreamOut = false>
class fp8_mqa_logits_resident_q_kernel_t {
public:
  using Baseline = fp8_mqa_logits_kernel_t<ElementMMA>;
  using MMAOperation = XE_DPAS_TT<8, float, ElementMMA>;
  using WGTile = typename MqaPolicy::WGTile;
  using SGLayout = typename MqaPolicy::SGLayout;
  using MMA = typename TiledMMAHelper<
    MMA_Atom<MMAOperation>,
    Layout<WGTile>,
    SGLayout>::TiledMMA;
  using Params = typename Baseline::Params;
  static constexpr int64_t kBlockHeads = get<0>(typename MqaPolicy::WGTile{});
  static constexpr int64_t kBlockKV = get<1>(typename MqaPolicy::WGTile{});
  static constexpr int64_t mma_k_tile = get<2>(typename MqaPolicy::WGTile{});
  static constexpr int64_t threads_per_wg = size(MMA{});
  static constexpr int64_t kHeadDim = 128;
  static constexpr int64_t kHeads = kBlockHeads / kTokensPerWG;
  static constexpr int64_t kTokens = kTokensPerWG;
  static_assert(
    (kHeads == 64 || kHeads == 32) && kHeads * kTokensPerWG == kBlockHeads &&
    mma_k_tile == 64);

  CUTLASS_DEVICE
  void operator()(const Params& p, char* /*smem_buf*/) const {
    const int64_t q_wg_idx = int64_t(BlockIdxX());
    const int64_t q_token_base = q_wg_idx * kTokensPerWG;
    const int64_t kv_splits = int64_t(GridDimY());
    // Swizzle KV split per 32-WG group so 4 XeCores share one KV split in L1/L2
    // while consecutive groups spread across the L2 in parallel.
    const int64_t kv_split_idx =
        (kv_splits > 1) ? ((int64_t(BlockIdxY()) + (q_wg_idx >> 5)) % kv_splits) : 0;
    const auto local_id = int(ThreadIdxY());
    const int64_t num_tokens = kTokensPerWG == 1
        ? int64_t{1} : cute::min(int64_t{kTokensPerWG}, p.seq_len - q_token_base);
    int64_t tok_begin[kTokensPerWG];
    int64_t tok_end[kTokensPerWG];
    int64_t valid_begin = p.seq_len_kv;
    int64_t valid_end = 0;
    if constexpr (kTokensPerWG == 1) {
      valid_begin = cute::max(int64_t{p.ks_ptr[q_token_base]}, int64_t{0});
      valid_end = cute::min(int64_t{p.ke_ptr[q_token_base]}, p.seq_len_kv);
    } else {
      CUTE_UNROLL
      for (int t = 0; t < kTokensPerWG; ++t) {
        tok_begin[t] = 0;
        tok_end[t] = 0;
        if (t < num_tokens) {
          tok_begin[t] = cute::max(int64_t{p.ks_ptr[q_token_base + t]}, int64_t{0});
          tok_end[t] = cute::min(int64_t{p.ke_ptr[q_token_base + t]}, p.seq_len_kv);
          if (tok_begin[t] < tok_end[t]) {
            valid_begin = cute::min(valid_begin, tok_begin[t]);
            valid_end = cute::max(valid_end, tok_end[t]);
          }
        }
      }
    }
    // Logits columns are independent, so KV splits need no reduction. Splits
    // are kBlockKV aligned, so no two work-groups write the same column.
    if (p.kv_split_len > 0) {
      const int64_t split_begin = kv_split_idx * p.kv_split_len;
      valid_begin = cute::max(valid_begin, split_begin);
      valid_end = cute::min(valid_end, split_begin + p.kv_split_len);
    }
    if (valid_begin >= valid_end) return;
    const int64_t first_kv_block = valid_begin / kBlockKV;
    const int64_t end_kv_block = ceil_div(valid_end, kBlockKV);

    const int64_t q_rows = kTokensPerWG == 1 ? p.num_heads : num_tokens * kHeads;
    auto curr_q_tensor = make_tensor(
        p.q_ptr + q_token_base * kHeads * kHeadDim,
        make_layout(make_shape(q_rows, p.head_dim), make_stride(p.head_dim, _1{})));
    auto kv_tensor = make_tensor(
        p.kv_ptr, make_layout(make_shape(p.seq_len_kv, p.head_dim), make_stride(p.head_dim, _1{})));
    auto curr_out_ptr = p.out_ptr + q_token_base * p.seq_len_kv;
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);
    Tensor cQ = make_identity_tensor(curr_q_tensor.shape());
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    Tensor gQ = local_tile(cQ, select<0,2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1,2>(wg_tile), make_coord(first_kv_block, _));

    auto tCrA0 = thr_mma.partition_sg_fragment_A(gQ(_,_,0,0));
    auto tCrA1 = thr_mma.partition_sg_fragment_A(gQ(_,_,0,0));
    constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    Tensor tBgB = thr_copy_kv.partition_S(gKV);
    auto prepared_kv = prepare_payloads(copy_kv, tBgB(_,_,_,0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_,_,0));
    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_,_,0));
    Tensor tCrC0 = partition_fragment_C(mma, select<0,1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0,1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);
    Tensor pBgB = thr_prefetch_kv.partition_S(gKV);
    auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_,_,_,0));

    CUTE_UNROLL
    for (int k = 0; k < kHeadDim / mma_k_tile - 1; ++k) {
      prefetch(prefetch_kv, prepared_prefetch_kv);
      prepared_prefetch_kv += k_payload_step;
    }
    constexpr auto next_kv_tile_step =
        make_coord(Int<kBlockKV>{}, Int<-(kHeadDim - mma_k_tile)>{});

    // Share the same rolling KV state between the peeled first tile and reuse
    // loop. Q operands are always selected statically, never by a runtime index.
    auto consume_k_tile = [&](auto const& q_slice, auto k_tile, int64_t kv_block_idx,
                              auto& c_dst, int64_t step_end_blk) {
      constexpr int k = decltype(k_tile)::value;
      copy(copy_kv, prepared_kv, tBrB);
      if constexpr (k == 0) {
        prefetch(prefetch_kv, prepared_prefetch_kv);
        prepared_prefetch_kv += next_kv_tile_step;
      } else if (kv_block_idx + 1 < step_end_blk) {
        prefetch(prefetch_kv, prepared_prefetch_kv);
        prepared_prefetch_kv += k_payload_step;
      }
      reorder(tBrB, tCrB);
      if constexpr (k == 0) {
        gemm(mma.without_acc(), q_slice, tCrB, c_dst);
      } else {
        gemm(mma, q_slice, tCrB, c_dst);
      }
      if constexpr (k == kHeadDim / mma_k_tile - 1) {
        prepared_kv += next_kv_tile_step;
      } else {
        prepared_kv += k_payload_step;
      }
    };

    // Per-column KV scales are loaded before each tile's DPAS so the load
    // latency overlaps the GEMM instead of stalling the epilogue.
    constexpr int kN = decltype(size<2>(tCrC0))::value;
    auto load_scales = [&](int64_t kv_block_idx, float (&scale)[kN]) {
      CUTE_UNROLL
      for (int k = 0; k < kN; ++k) {
        const int64_t kv_index = kv_block_idx * kBlockKV + get<1>(tCcC(0, 0, k));
        scale[k] = kv_index < p.seq_len_kv ? p.scales_ptr[kv_index] : 0.0f;
      }
    };
    float first_scale[kN];
    load_scales(first_kv_block, first_scale);

    // First valid N tile: load each Q slice once, compute immediately, and
    // retain the MMA-layout slice for later N tiles. Only one raw slice exists.
    {
      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto thr_copy_q = copy_q.get_slice(local_id);
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto prepared_q = prepare_payloads(copy_q, tAgA(_,_,_,0,0));
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0,0));
      auto load_and_consume_q_slice = [&](auto& q_slice, auto k_tile) {
        copy(copy_q, prepared_q, tArA);
        reorder(tArA, q_slice);
        prepared_q += k_payload_step;
        consume_k_tile(q_slice, k_tile, first_kv_block, tCrC0, end_kv_block);
      };
      load_and_consume_q_slice(tCrA0, Int<0>{});
      load_and_consume_q_slice(tCrA1, Int<1>{});
    } // Q copy temporaries die before weights and the steady-state N loop.

    // Store weights compactly across the 16 subgroup lanes (kBlockHeads / 16
    // GRFs instead of kBlockHeads GRFs) so tCrC0/tCrC1 ping-pong fits in 512 GRF
    // with zero spills for both H=64 (1 tok/WG) and H=32 (2 tok/WG).
    constexpr int kEpiM0 = decltype(size<0>(tCrC0))::value;
    constexpr int kEpiM1 = decltype(size<1>(tCrC0))::value;
    constexpr int kSgSize = cute::intel::sg_size;
    constexpr int kWPerLane = static_cast<int>(kBlockHeads) / kSgSize;
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane_id = static_cast<int>(sg.get_local_linear_id());
    float w_lane[kWPerLane];
    CUTE_UNROLL
    for (int r = 0; r < kWPerLane; ++r) {
      const int64_t row = static_cast<int64_t>(r * kSgSize + lane_id);
      if constexpr (kTokensPerWG == 1) {
        w_lane[r] = p.weights_ptr[q_token_base * kHeads + row];
      } else {
        w_lane[r] = row < num_tokens * kHeads
            ? p.weights_ptr[q_token_base * kHeads + row] : 0.0f;
      }
    }

    constexpr int32_t kBlockKV32 = static_cast<int32_t>(kBlockKV);
    int32_t col_off[kN];
    float* out_col[kTokensPerWG][kN];
    CUTE_UNROLL
    for (int k = 0; k < kN; ++k) {
      col_off[k] = static_cast<int32_t>(get<1>(tCcC(0, 0, k)));
      CUTE_UNROLL
      for (int t = 0; t < kTokensPerWG; ++t) {
        out_col[t][k] = curr_out_ptr + static_cast<int64_t>(t) * p.seq_len_kv +
                        first_kv_block * kBlockKV + col_off[k];
      }
    }

    auto epilogue_col = [&](int32_t kv_block_idx, float sc_k, auto const& c_src,
                            auto k_idx_tag, auto is_full_tag) {
      constexpr int k = decltype(k_idx_tag)::value;
      constexpr bool kIsFull = decltype(is_full_tag)::value;
      const int32_t block_start = kv_block_idx * kBlockKV32;
      float acc0[kTokensPerWG];
      float acc1[kTokensPerWG];
      CUTE_UNROLL
      for (int t = 0; t < kTokensPerWG; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
      }
      CUTE_UNROLL
      for (int j = 0; j < kEpiM1; ++j) {
        CUTE_UNROLL
        for (int i = 0; i < kEpiM0; i += 2) {
          const float r0 = sycl::fmax(c_src(i + 0, j, k), 0.0f);
          const float r1 = sycl::fmax(c_src(i + 1, j, k), 0.0f);
          const int row0 = static_cast<int>(get<0>(tCcC(i + 0, j, k)));
          const int row1 = static_cast<int>(get<0>(tCcC(i + 1, j, k)));
          const float w0 = sycl::group_broadcast(sg, w_lane[row0 / kSgSize], row0 % kSgSize);
          const float w1 = sycl::group_broadcast(sg, w_lane[row1 / kSgSize], row1 % kSgSize);
          if constexpr (kTokensPerWG == 1) {
            acc0[0] = sycl::fma(r0, w0, acc0[0]);
            acc1[0] = sycl::fma(r1, w1, acc1[0]);
          } else {
            const int64_t tok0 = row0 / kHeads;
            const int64_t tok1 = row1 / kHeads;
            CUTE_UNROLL
            for (int t = 0; t < kTokensPerWG; ++t) {
              if (tok0 == t) acc0[t] = sycl::fma(r0, w0, acc0[t]);
              if (tok1 == t) acc1[t] = sycl::fma(r1, w1, acc1[t]);
            }
          }
        }
      }
      if constexpr (kIsFull) {
        CUTE_UNROLL
        for (int t = 0; t < kTokensPerWG; ++t) {
          const float val = (acc0[t] + acc1[t]) * sc_k;
          if constexpr (kStreamOut) {
            cute::XE_STORE<float, float, cute::XeStoreCachePolicy::kUC_UC_UC>::copy(
                val, *out_col[t][k]);
          } else {
            *out_col[t][k] = val;
          }
        }
      } else {
        const int64_t kv_index = static_cast<int64_t>(block_start) + col_off[k];
        if (kv_index >= valid_begin && kv_index < valid_end) {
          if constexpr (kTokensPerWG == 1) {
            *out_col[0][k] = (acc0[0] + acc1[0]) * sc_k;
          } else {
            CUTE_UNROLL
            for (int t = 0; t < kTokensPerWG; ++t) {
              if (kv_index >= tok_begin[t] && kv_index < tok_end[t]) {
                *out_col[t][k] = (acc0[t] + acc1[t]) * sc_k;
              }
            }
          }
        }
      }
      CUTE_UNROLL
      for (int t = 0; t < kTokensPerWG; ++t) {
        out_col[t][k] += kBlockKV32;
      }
    };

    auto epilogue = [&](int32_t kv_block_idx, const float (&scale)[kN],
                        auto const& c_src, auto is_full_tag) {
      CUTE_UNROLL
      for (int k = 0; k < kN; ++k) {
        if constexpr (kN == 2) {
          if (k == 0) epilogue_col(kv_block_idx, scale[0], c_src, Int<0>{}, is_full_tag);
          else epilogue_col(kv_block_idx, scale[1], c_src, Int<1>{}, is_full_tag);
        } else {
          if (k == 0) epilogue_col(kv_block_idx, scale[0], c_src, Int<0>{}, is_full_tag);
          else if (k == 1) epilogue_col(kv_block_idx, scale[1], c_src, Int<1>{}, is_full_tag);
          else if (k == 2) epilogue_col(kv_block_idx, scale[2], c_src, Int<2>{}, is_full_tag);
          else epilogue_col(kv_block_idx, scale[3], c_src, Int<3>{}, is_full_tag);
        }
      }
    };

    // Determine interior [full_begin_blk, full_end_blk) where every active
    // token in the WG covers the entire kBlockKV tile.
    int64_t all_begin = valid_begin;
    int64_t all_end = valid_end;
    if constexpr (kTokensPerWG > 1) {
      if (num_tokens < kTokensPerWG) {
        all_end = all_begin;
      } else {
        CUTE_UNROLL
        for (int t = 0; t < kTokensPerWG; ++t) {
          all_begin = cute::max(all_begin, tok_begin[t]);
          all_end = cute::min(all_end, tok_end[t]);
        }
      }
    }
    const int32_t first_blk32 = static_cast<int32_t>(first_kv_block);
    const int32_t end_blk32 = static_cast<int32_t>(end_kv_block);
    const int32_t full_begin_blk = static_cast<int32_t>(cute::ceil_div(all_begin, kBlockKV));
    const int32_t full_end_blk = static_cast<int32_t>(all_end / kBlockKV);

    const bool first_is_full = (first_blk32 >= full_begin_blk) && (first_blk32 < full_end_blk);
    if (first_is_full) {
      epilogue(first_blk32, first_scale, tCrC0, cute::true_type{});
    } else {
      epilogue(first_blk32, first_scale, tCrC0, cute::false_type{});
    }

    const int32_t loop_start = first_blk32 + 1;
    const int32_t inner_begin = cute::min(end_blk32, cute::max(loop_start, full_begin_blk));
    const int32_t inner_end = cute::max(inner_begin, cute::min(end_blk32, full_end_blk));

    for (int32_t blk = loop_start; blk < inner_begin; ++blk) {
      float scale[kN];
      load_scales(blk, scale);
      consume_k_tile(tCrA0, Int<0>{}, blk, tCrC0, end_blk32);
      consume_k_tile(tCrA1, Int<1>{}, blk, tCrC0, end_blk32);
      epilogue(blk, scale, tCrC0, cute::false_type{});
    }

    // Runs tCrC0/tCrC1 ping-pong over full tiles [r_begin, r_end).
    // Precondition: prepared_kv at (r_begin, 0), prepared_prefetch_kv at (r_begin, 1),
    // out_col at r_begin * kBlockKV32 + col_off[k].
    // Postcondition: prepared_kv and prepared_prefetch_kv at (r_end, 0),
    // out_col at r_end * kBlockKV32 + col_off[k].
    auto run_full_range = [&](int32_t r_begin, int32_t r_end) {
      Tensor tCrC1 = make_fragment_like(tCrC0);
      auto load_full_scales = [&](int32_t blk, float (&sc)[kN]) {
        const int32_t base_col = blk * kBlockKV32;
        CUTE_UNROLL
        for (int k = 0; k < kN; ++k) {
          sc[k] = p.scales_ptr[base_col + col_off[k]];
        }
      };
      float sc0[kN], sc1[kN];
      load_full_scales(r_begin, sc0);
      consume_k_tile(tCrA0, Int<0>{}, r_begin, tCrC0, r_end);
      consume_k_tile(tCrA1, Int<1>{}, r_begin, tCrC0, r_end);
      int32_t blk = r_begin + 1;
      for (; blk + 1 < r_end; blk += 2) {
        load_full_scales(blk, sc1);
        consume_k_tile(tCrA0, Int<0>{}, blk, tCrC1, r_end);
        if constexpr (kN == 2 && kTokensPerWG == 1) {
          epilogue_col(blk - 1, sc0[0], tCrC0, Int<0>{}, cute::true_type{});
          consume_k_tile(tCrA1, Int<1>{}, blk, tCrC1, r_end);
          epilogue_col(blk - 1, sc0[1], tCrC0, Int<1>{}, cute::true_type{});
        } else {
          consume_k_tile(tCrA1, Int<1>{}, blk, tCrC1, r_end);
          epilogue(blk - 1, sc0, tCrC0, cute::true_type{});
        }

        load_full_scales(blk + 1, sc0);
        consume_k_tile(tCrA0, Int<0>{}, blk + 1, tCrC0, r_end);
        if constexpr (kN == 2 && kTokensPerWG == 1) {
          epilogue_col(blk, sc1[0], tCrC1, Int<0>{}, cute::true_type{});
          consume_k_tile(tCrA1, Int<1>{}, blk + 1, tCrC0, r_end);
          epilogue_col(blk, sc1[1], tCrC1, Int<1>{}, cute::true_type{});
        } else {
          consume_k_tile(tCrA1, Int<1>{}, blk + 1, tCrC0, r_end);
          epilogue(blk, sc1, tCrC1, cute::true_type{});
        }
      }
      if (blk < r_end) {
        load_full_scales(blk, sc1);
        consume_k_tile(tCrA0, Int<0>{}, blk, tCrC1, r_end);
        consume_k_tile(tCrA1, Int<1>{}, blk, tCrC1, r_end);
        epilogue(blk - 1, sc0, tCrC0, cute::true_type{});
        epilogue(blk, sc1, tCrC1, cute::true_type{});
      } else {
        epilogue(r_end - 1, sc0, tCrC0, cute::true_type{});
      }
    };

    if (inner_begin < inner_end) {
      run_full_range(inner_begin, inner_end);
      if (inner_end < end_blk32) {
        prefetch(prefetch_kv, prepared_prefetch_kv);
        prepared_prefetch_kv += k_payload_step;
      }
    }
    for (int32_t blk = inner_end; blk < end_blk32; ++blk) {
      float scale[kN];
      load_scales(blk, scale);
      consume_k_tile(tCrA0, Int<0>{}, blk, tCrC0, end_blk32);
      consume_k_tile(tCrA1, Int<1>{}, blk, tCrC0, end_blk32);
      epilogue(blk, scale, tCrC0, cute::false_type{});
    }
  }
};


template <typename ElementMMA>
class fp8_mqa_logits_h32_short_kv_kernel_t {
public:
  using Baseline = fp8_mqa_logits_kernel_t<ElementMMA>;
  using Params = typename Baseline::Params;
  using MqaPolicy = w8a8_policy_h32_n256;
  using WGTile = typename MqaPolicy::WGTile;
  using SGLayout = typename MqaPolicy::SGLayout;
  using MMAOperation = XE_DPAS_TT<8, float, ElementMMA>;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>, Layout<WGTile>, SGLayout>::TiledMMA;

  static constexpr int64_t kBlockHeads = get<0>(WGTile{});
  static constexpr int64_t kBlockKV = get<1>(WGTile{});
  static constexpr int64_t mma_k_tile = get<2>(WGTile{});
  static constexpr int64_t threads_per_wg = size(MMA{});

  CUTLASS_DEVICE
  void operator()(const Params& params, char* smem_buf) const {
    auto num_heads = params.num_heads;
    auto head_dim = params.head_dim;
    auto seq_len = params.seq_len;
    auto seq_len_kv = params.seq_len_kv;
    auto q_tensor = make_tensor(params.q_ptr, make_layout(make_shape(seq_len, num_heads, head_dim), make_stride(num_heads * head_dim, head_dim, _1{})));
    auto kv_tensor = make_tensor(params.kv_ptr, make_layout(make_shape(seq_len_kv, head_dim), make_stride(head_dim, _1{})));
    auto scales_tensor = make_tensor(params.scales_ptr, make_layout(make_shape(seq_len_kv), make_stride(_1{})));
    auto weights_tensor = make_tensor(params.weights_ptr, make_layout(make_shape(seq_len, num_heads), make_stride(num_heads, _1{})));
    auto ks_tensor = make_tensor(params.ks_ptr, make_layout(make_shape(seq_len), make_stride(_1{})));
    auto ke_tensor = make_tensor(params.ke_ptr, make_layout(make_shape(seq_len), make_stride(_1{})));
    auto out_tensor = make_tensor(params.out_ptr, make_layout(make_shape(seq_len, seq_len_kv), make_stride(seq_len_kv, _1{})));

    const auto worker_idx = int(BlockIdxX());
    const auto worker_stride = int(GridDimX());
    auto local_id = int(ThreadIdxY());
    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    Tensor cKV = make_identity_tensor(kv_tensor.shape());
    auto copy_kv = make_block_2d_copy_B(mma, kv_tensor);
    auto thr_mma = mma.get_slice(local_id);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);

    const SPIRVScope barrier_scope = ScopeWorkgroup;
    Tensor cC = make_identity_tensor(select<0,1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);
    Tensor cQ = make_identity_tensor(make_shape(num_heads, head_dim));
    Tensor gQ = local_tile(cQ, select<0,2>(wg_tile), make_coord(_, _));
    auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_,_,0,0));
    const int prefetch_dist = 3;
    const int k_tile_count = ceil_div(head_dim, mma_k_tile);

    for (int64_t q_token_idx = worker_idx; q_token_idx < seq_len; q_token_idx += worker_stride) {
      Tensor curr_q_tensor = q_tensor(q_token_idx, _, _);
      Tensor curr_weights_tensor = weights_tensor(q_token_idx, _);
      Tensor curr_out_tensor = out_tensor(q_token_idx, _);
      int32_t ks = ks_tensor(q_token_idx);
      int32_t ke = ke_tensor(q_token_idx);
      const int64_t valid_begin = cute::max(int64_t{0}, static_cast<int64_t>(ks));
      const int64_t valid_end = cute::min(seq_len_kv, static_cast<int64_t>(ke));
      if (valid_begin >= valid_end) {
        continue;
      }

      const int64_t first_kv_block = valid_begin / kBlockKV;
      const int64_t end_kv_block = ceil_div(valid_end, kBlockKV);
      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto prefetch_q = make_block_2d_prefetch(copy_q);
      auto thr_copy_q = copy_q.get_slice(local_id);
      auto thr_prefetch_q = prefetch_q.get_slice(local_id);
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_,_,0,0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto pAgA = thr_prefetch_q.partition_S(gQ);
      constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

      constexpr int kEpiM0 = decltype(size<0>(tCcC))::value;
      constexpr int kEpiM1 = decltype(size<1>(tCcC))::value;
      float w_reg[kEpiM0][kEpiM1];
      CUTE_UNROLL
      for (int head_row = 0; head_row < kEpiM0; head_row++) {
        CUTE_UNROLL
        for (int head_repeat = 0; head_repeat < kEpiM1; head_repeat++) {
          w_reg[head_row][head_repeat] = curr_weights_tensor(get<0>(tCcC(head_row, head_repeat, 0)));
        }
      }

      for (int64_t kv_block_idx = first_kv_block; kv_block_idx < end_kv_block; kv_block_idx++) {
        const int64_t kv_block_start = kv_block_idx * kBlockKV;
        if (kv_block_start >= seq_len_kv) {
          break;
        }
        const int64_t kv_block_end = cute::min(kv_block_start + kBlockKV, seq_len_kv);
        if (valid_end <= kv_block_start || valid_begin >= kv_block_end) {
          continue;
        }
        const bool block_all_valid =
            kv_block_end - kv_block_start == kBlockKV &&
            valid_begin <= kv_block_start && valid_end >= kv_block_end;

        Tensor gKV = local_tile(cKV, select<1,2>(wg_tile), make_coord(kv_block_idx,_));
        auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_,_,0));
        auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_,_,0));
        Tensor tBgB = thr_copy_kv.partition_S(gKV);
        auto pBgB = thr_prefetch_kv.partition_S(gKV);
        Tensor tCrC = partition_fragment_C(mma, select<0,1>(wg_tile));
        float col_scale[size<2>(tCcC)];
        CUTE_UNROLL
        for (int column = 0; column < size<2>(tCcC); column++) {
          const int64_t col_local = get<1>(tCcC(0, 0, column));
          const int64_t kv_index = kv_block_start + col_local;
          col_scale[column] = kv_index < seq_len_kv ? scales_tensor(kv_index) : 0.0f;
        }

        bool col_valid[size<2>(tCcC)];
        if (!block_all_valid) {
          CUTE_UNROLL
          for (int column = 0; column < size<2>(tCcC); column++) {
            const int64_t col_local = get<1>(tCcC(0, 0, column));
            const int64_t kv_index = kv_block_start + col_local;
            col_valid[column] = kv_index < seq_len_kv && kv_index >= valid_begin && kv_index < valid_end;
          }
        }

        int k_tile_prefetch = 0;
        clear(tCrC);
        auto prepared_q = prepare_payloads(copy_q, tAgA(_,_,_,0,0));
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_,_,_,0));
        auto prepared_prefetch_q = prepare_payloads(prefetch_q, pAgA(_,_,_,0,0));
        auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_,_,_,0));
        CUTE_UNROLL
        for (; k_tile_prefetch < prefetch_dist && k_tile_prefetch < k_tile_count; k_tile_prefetch++) {
          prefetch(prefetch_q, prepared_prefetch_q);
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_q += k_payload_step;
          prepared_prefetch_kv += k_payload_step;
        }

        CUTE_UNROLL
        for (int64_t k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
          copy(copy_q, prepared_q, tArA);
          copy(copy_kv, prepared_kv, tBrB);
          prepared_q += k_payload_step;
          prepared_kv += k_payload_step;
          if (k_tile_prefetch < k_tile_count) {
            prefetch(prefetch_q, prepared_prefetch_q);
            prefetch(prefetch_kv, prepared_prefetch_kv);
            prepared_prefetch_q += k_payload_step;
            prepared_prefetch_kv += k_payload_step;
          }
          reorder(tArA, tCrA);
          reorder(tBrB, tCrB);
          gemm(mma, tCrA, tCrB, tCrC);
        }

        float output_acc[size<2>(tCrC)] = {};

        if (block_all_valid) {
          CUTE_UNROLL
          for (int head_row = 0; head_row < kEpiM0; head_row++) {
            CUTE_UNROLL
            for (int head_repeat = 0; head_repeat < kEpiM1; head_repeat++) {
              CUTE_UNROLL
              for (int column = 0; column < size<2>(tCrC); column++) {
                const float relu_c = tCrC(head_row, head_repeat, column) > 0.0f
                    ? tCrC(head_row, head_repeat, column) : 0.0f;
                output_acc[column] += relu_c * w_reg[head_row][head_repeat];
              }
            }
          }
          CUTE_UNROLL
          for (int column = 0; column < size<2>(tCrC); column++) {
            const int64_t col_local = get<1>(tCcC(0, 0, column));
            const int64_t kv_index = kv_block_start + col_local;
            curr_out_tensor(kv_index) = output_acc[column] * col_scale[column];
          }
        } else {
          CUTE_UNROLL
          for (int head_row = 0; head_row < kEpiM0; head_row++) {
            CUTE_UNROLL
            for (int head_repeat = 0; head_repeat < kEpiM1; head_repeat++) {
              CUTE_UNROLL
              for (int column = 0; column < size<2>(tCrC); column++) {
                if (!col_valid[column]) {
                  continue;
                }
                const float relu_c = tCrC(head_row, head_repeat, column) > 0.0f
                    ? tCrC(head_row, head_repeat, column) : 0.0f;
                output_acc[column] += relu_c * w_reg[head_row][head_repeat];
              }
            }
          }
          CUTE_UNROLL
          for (int column = 0; column < size<2>(tCrC); column++) {
            const int64_t col_local = get<1>(tCcC(0, 0, column));
            const int64_t kv_index = kv_block_start + col_local;
            if (!col_valid[column]) {
              continue;
            }
            curr_out_tensor(kv_index) = output_acc[column] * col_scale[column];
          }
        }
      }
    }
  }
};


template <typename ElementMMA, typename MqaPolicyT = w8a8_policy_m_64,
          bool kPageFastest = false, int kTokensPerTile = 1>
class fp8_paged_mqa_logits_kernel_t {

public:
  static constexpr bool page_fastest = kPageFastest;
  static constexpr int tokens_per_tile = kTokensPerTile;
  using MMAOperation = XE_DPAS_TT<8, float, ElementMMA>;

  // Head-merged (M 32->64): paged N tracks the runtime page/block_size (one
  // WG maps to exactly one physical KV block, so N == block_size). N cannot
  // be widened beyond the page size because pages are non-contiguous.
  using MqaPolicy = MqaPolicyT;
  using WGTile = typename MqaPolicy::WGTile;
  using SGLayout = typename MqaPolicy::SGLayout;

  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;

  static constexpr int64_t kBlockHeads = get<0>(typename MqaPolicy::WGTile{}); // 64
  static constexpr int64_t kBlockKV = get<1>(typename MqaPolicy::WGTile{}); // 64
  static constexpr int64_t mma_k_tile = get<2>(typename MqaPolicy::WGTile{}); // 32
  static constexpr int64_t threads_per_wg = size(MMA{}); // 4x16=64
  static_assert(kBlockHeads % cute::intel::sg_size == 0);
  static_assert(kTokensPerTile == 1 || (kTokensPerTile == 2 && kBlockHeads == 64));

  class Params {
   public:
    const float_e4m3_t* q_ptr; // (batch_size, next_n, heads, index_dim), dtype float8
    const float_e4m3_t* kv_ptr; // (num_blocks, block_size, 1, index_dim), dtype float8
    const float* scales_ptr; // (num_blocks, block_size, 1, 1), dtype float32
    const float* weights_ptr; // (batch_size * next_n, heads), dtype float32
    const int32_t* context_ptr; // (batch_size), dtype int32
    const int32_t* block_tables_ptr; // (batch_size, max_blocks), dtype int32
    float* out_ptr; // (batch_size * next_n, max_model_len), dtype float32
    int64_t batch_size;
    int64_t next_n;
    int64_t heads;
    int64_t index_dim;
    int64_t num_blocks;
    int64_t block_size;
    int64_t max_blocks;
    int64_t max_model_len;
    int64_t kv_stride0;
    int64_t scale_stride0;
    int32_t pages_per_wg = 1;
  };

  CUTLASS_DEVICE
  void operator()(const Params& p, char* /*smem_buf*/) const {
    // Downcast per-tile row strides (index_dim / block_size) to int32 so the
    // block-2D copies stop emitting 64-bit address arithmetic every k_tile.
    // Only the large base offsets (batch / next_n / physical-block) stay int64.
    const int heads_i = static_cast<int>(p.heads);
    const int idx_dim_i = static_cast<int>(p.index_dim);
    const int block_size_i = static_cast<int>(p.block_size);
    auto q_tensor = make_tensor(
        p.q_ptr,
        make_layout(
            make_shape(p.batch_size, p.next_n, heads_i, idx_dim_i),
            make_stride(p.next_n * p.heads * p.index_dim, p.heads * p.index_dim, idx_dim_i, _1{})));
    auto kv_tensor = make_tensor(
        p.kv_ptr,
        make_layout(
            make_shape(p.num_blocks, block_size_i, idx_dim_i),
            make_stride(p.kv_stride0, idx_dim_i, _1{})));
    auto scales_tensor = make_tensor(
        p.scales_ptr,
        make_layout(
            make_shape(p.num_blocks, block_size_i),
            make_stride(p.scale_stride0, _1{})));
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
        make_layout(make_shape(p.batch_size, p.max_blocks), make_stride(p.max_blocks, _1{})));

    // Page index varies fastest so concurrently resident WGs stream adjacent
    // pages of the same request (avoids DRAM partition camping when KV
    // blocks are laid out contiguously per request).
    auto batch_idx = kPageFastest ? int(BlockIdxY()) : int(BlockIdxX());
    auto logical_block_idx = kPageFastest ? int(BlockIdxX()) : int(BlockIdxY());
    auto local_id = int(ThreadIdxY());

    if (logical_block_idx >= p.max_blocks) {
      return;
    }

    int32_t context_len = context_tensor(batch_idx);
    int block_start = logical_block_idx * block_size_i;
    if (block_start >= context_len) {
      return;
    }

    int32_t physical_block = block_tables_tensor(batch_idx, logical_block_idx);
    if (physical_block < 0 || physical_block >= p.num_blocks) {
      return;
    }

    int block_end = cute::min(block_start + block_size_i, static_cast<int>(context_len));
    int actual_block_size = block_end - block_start;

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk(); // m64n{64,128}k32

    Tensor curr_kv_tensor = kv_tensor(physical_block, _, _);      // (block_size, index_dim)
    Tensor curr_scales_tensor = scales_tensor(physical_block, _); // (block_size)

    // Per-KV-column scale depends only on local_id (=kv column) and the physical
    // block; it is constant across every q_token and head_tile => load once.
    const float col_scale = (local_id < actual_block_size)
        ? curr_scales_tensor(local_id)
        : 0.0f;

    Tensor cKV = make_identity_tensor(curr_kv_tensor.shape());
    Tensor gKV = local_tile(cKV, select<1,2>(wg_tile), make_coord(0, _)); // (kBlockKV, mma_k_tile, k)

    auto copy_kv = make_block_2d_copy_B(mma, curr_kv_tensor);
    auto prefetch_kv = make_block_2d_prefetch(copy_kv);

    auto thr_mma = mma.get_slice(local_id);
    auto thr_copy_kv = copy_kv.get_slice(local_id);
    auto thr_prefetch_kv = prefetch_kv.get_slice(local_id);

    auto tCrB = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
    Tensor tBgB = thr_copy_kv.partition_S(gKV);
    auto pBgB = thr_prefetch_kv.partition_S(gKV);

    int head_tile_count = ceil_div(p.heads, kBlockHeads);
    int k_tile_count = ceil_div(p.index_dim, mma_k_tile);
    const int prefetch_dist = 3;
    const SPIRVScope barrier_scope = ScopeWorkgroup;

    const int next_n_i = static_cast<int>(p.next_n);
    if constexpr (kTokensPerTile == 2) {
      // Speculative decode (heads=32, index_dim=128, next_n>=2): keep the
      // entire 16x128 FP8 KV page (32 GRF/SG) resident in registers across all
      // 2-token query tiles so KV is read from HBM once per page.
      auto tCrB0 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
      auto tCrB1 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
      auto tCrB2 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
      auto tCrB3 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
      constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});
      {
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
        auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
        CUTE_UNROLL
        for (int kp = 0; kp < 4; ++kp) {
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_kv += k_payload_step;
        }
        auto load_kv_slice = [&](auto& dst) {
          copy(copy_kv, prepared_kv, tBrB);
          prepared_kv += k_payload_step;
          reorder(tBrB, dst);
        };
        load_kv_slice(tCrB0);
        load_kv_slice(tCrB1);
        load_kv_slice(tCrB2);
        load_kv_slice(tCrB3);
      }

      Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
      Tensor tCcC = thr_mma.partition_C(cC);
      Tensor tCrC = partition_fragment_C(mma, select<0, 1>(wg_tile));
      auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
      const int sg_lane = local_id % cute::intel::sg_size;
      constexpr int kWeightsPerLane = kBlockHeads / cute::intel::sg_size;
      const int kv_index = block_start + local_id;
      const bool valid_col =
          local_id < actual_block_size && kv_index < static_cast<int>(p.max_model_len);

      for (int q_token_id = 0; q_token_id < next_n_i; q_token_id += kTokensPerTile) {
        const int token_count = cute::min(kTokensPerTile, next_n_i - q_token_id);
        const int q_offset = context_len - next_n_i + q_token_id;
        if (q_offset + token_count - 1 < block_start) {
          continue;
        }

        auto curr_q_tensor = make_tensor(
            p.q_ptr + (int64_t(batch_idx) * p.next_n + q_token_id) * p.heads * p.index_dim,
            make_layout(make_shape(token_count * heads_i, idx_dim_i),
                        make_stride(idx_dim_i, _1{})));
        auto curr_weights_tensor = make_tensor(
            p.weights_ptr + (int64_t(batch_idx) * p.next_n + q_token_id) * p.heads,
            make_layout(make_shape(token_count * heads_i), make_stride(_1{})));

        Tensor cQ = make_identity_tensor(curr_q_tensor.shape());
        Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
        auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
        auto prefetch_q = make_block_2d_prefetch(copy_q);
        auto thr_copy_q = copy_q.get_slice(local_id);
        auto thr_prefetch_q = prefetch_q.get_slice(local_id);
        auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
        auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
        Tensor tAgA = thr_copy_q.partition_S(gQ);
        auto pAgA = thr_prefetch_q.partition_S(gQ);
        auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
        auto prepared_pf_q = prepare_payloads(prefetch_q, pAgA(_, _, _, 0, 0));
        CUTE_UNROLL
        for (int kp = 0; kp < 4; ++kp) {
          prefetch(prefetch_q, prepared_pf_q);
          prepared_pf_q += k_payload_step;
        }

        auto step_q = [&](auto const& b_slice, auto is_first) {
          copy(copy_q, prepared_q, tArA);
          prepared_q += k_payload_step;
          reorder(tArA, tCrA);
          if constexpr (decltype(is_first)::value) {
            gemm(mma.without_acc(), tCrA, b_slice, tCrC);
          } else {
            gemm(mma, tCrA, b_slice, tCrC);
          }
        };
        step_q(tCrB0, cute::true_type{});
        step_q(tCrB1, cute::false_type{});
        step_q(tCrB2, cute::false_type{});
        step_q(tCrB3, cute::false_type{});

        float weight_lane[kWeightsPerLane];
        CUTE_UNROLL
        for (int slot = 0; slot < kWeightsPerLane; ++slot) {
          const int head_idx = slot * cute::intel::sg_size + sg_lane;
          weight_lane[slot] = head_idx < token_count * heads_i
              ? curr_weights_tensor(head_idx)
              : 0.0f;
        }

        float acc0[kTokensPerTile] = {};
        float acc1[kTokensPerTile] = {};
        CUTE_UNROLL
        for (int j = 0; j < size<1>(tCrC); j++) {
          CUTE_UNROLL
          for (int i = 0; i < size<0>(tCrC); i += 2) {
            const int h0 = get<0>(tCcC(i + 0, j, 0));
            const int h1 = get<0>(tCcC(i + 1, j, 0));
            const float w0 = group_broadcast(
                sg, weight_lane[h0 / cute::intel::sg_size], h0 % cute::intel::sg_size);
            const float w1 = group_broadcast(
                sg, weight_lane[h1 / cute::intel::sg_size], h1 % cute::intel::sg_size);
            const float v0 = sycl::fmax(tCrC(i + 0, j, 0) * col_scale, 0.0f);
            const float v1 = sycl::fmax(tCrC(i + 1, j, 0) * col_scale, 0.0f);
            CUTE_UNROLL
            for (int token = 0; token < kTokensPerTile; ++token) {
              if (h0 / 32 == token) acc0[token] = sycl::fma(v0, w0, acc0[token]);
              if (h1 / 32 == token) acc1[token] = sycl::fma(v1, w1, acc1[token]);
            }
          }
        }

        if (valid_col) {
          const int64_t row_base =
              (static_cast<int64_t>(batch_idx) * p.next_n + q_token_id) * p.max_model_len +
              kv_index;
          CUTE_UNROLL
          for (int token = 0; token < kTokensPerTile; ++token) {
            if (token < token_count && kv_index <= q_offset + token) {
              p.out_ptr[row_base + static_cast<int64_t>(token) * p.max_model_len] =
                  acc0[token] + acc1[token];
            }
          }
        }
      }
      return;
    }

    for (int q_token_id = 0; q_token_id < next_n_i; q_token_id += kTokensPerTile) {
      const int token_count = cute::min(kTokensPerTile, next_n_i - q_token_id);
      int q_offset = context_len - next_n_i + q_token_id;
      if (q_offset + token_count - 1 < block_start) {
        continue;
      }

      auto curr_q_tensor = [&]() {
        if constexpr (kTokensPerTile == 1) {
          return q_tensor(batch_idx, q_token_id, _, _);
        } else {
          return make_tensor(
              p.q_ptr + (int64_t(batch_idx) * p.next_n + q_token_id) * p.heads * p.index_dim,
              make_layout(make_shape(token_count * heads_i, idx_dim_i),
                          make_stride(idx_dim_i, _1{})));
        }
      }();
      auto curr_weights_tensor = [&]() {
        if constexpr (kTokensPerTile == 1) {
          return weights_tensor(batch_idx, q_token_id, _);
        } else {
          return make_tensor(
              p.weights_ptr + (int64_t(batch_idx) * p.next_n + q_token_id) * p.heads,
              make_layout(make_shape(token_count * heads_i), make_stride(_1{})));
        }
      }();

      Tensor cQ = make_identity_tensor(curr_q_tensor.shape());
      Tensor gQ = local_tile(cQ, select<0,2>(wg_tile), make_coord(_, _));

      auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
      auto prefetch_q = make_block_2d_prefetch(copy_q);

      auto thr_copy_q = copy_q.get_slice(local_id);
      auto thr_prefetch_q = prefetch_q.get_slice(local_id);

      auto tCrA = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
      auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
      Tensor tAgA = thr_copy_q.partition_S(gQ);
      auto pAgA = thr_prefetch_q.partition_S(gQ);

      Tensor tCrC = partition_fragment_C(mma, select<0,1>(wg_tile));

      float output[kTokensPerTile] = {};

      for (int head_tile = 0; head_tile < head_tile_count; head_tile++) {
        int k_tile_prefetch = 0;
        clear(tCrC);

        // Bind payloads to this token/head and the selected physical page.
        // Recreate independent demand/prefetch handles at K=0 per sweep.
        auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, head_tile, 0));
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
        auto prepared_prefetch_q = prepare_payloads(prefetch_q, pAgA(_, _, _, head_tile, 0));
        auto prepared_prefetch_kv = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
        constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

        CUTE_UNROLL
        for (; k_tile_prefetch < prefetch_dist && k_tile_prefetch < k_tile_count;
             k_tile_prefetch++) {
          prefetch(prefetch_q, prepared_prefetch_q);
          prefetch(prefetch_kv, prepared_prefetch_kv);
          prepared_prefetch_q += k_payload_step;
          prepared_prefetch_kv += k_payload_step;
        }

        for (int k_tile = 0; k_tile < k_tile_count; k_tile++, k_tile_prefetch++) {
          barrier_arrive(barrier_scope);

          copy(copy_q, prepared_q, tArA);
          copy(copy_kv, prepared_kv, tBrB);
          prepared_q += k_payload_step;
          prepared_kv += k_payload_step;

          if (k_tile_prefetch < k_tile_count) {
            prefetch(prefetch_q, prepared_prefetch_q);
            prefetch(prefetch_kv, prepared_prefetch_kv);
            prepared_prefetch_q += k_payload_step;
            prepared_prefetch_kv += k_payload_step;
          }

          reorder(tArA, tCrA);
          reorder(tBrB, tCrB);

          gemm(mma, tCrA, tCrB, tCrC);
          barrier_wait(barrier_scope);
        }

        // Distribute the 64 weights over the 16 lanes of each subgroup: each
        // lane owns heads {lane, lane+16, lane+32, lane+48}. This needs only
        // four private floats per work-item and avoids relying on workgroup
        // scratch or physical accumulator-fragment ordering in the epilogue.
        auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
        const int sg_lane = local_id % cute::intel::sg_size;
        constexpr int kWeightsPerLane = kBlockHeads / cute::intel::sg_size;
        float weight_lane[kWeightsPerLane];
        CUTE_UNROLL
        for (int slot = 0; slot < kWeightsPerLane; ++slot) {
          const int head_idx = static_cast<int>(head_tile) *
                                   static_cast<int>(kBlockHeads) +
                               slot * cute::intel::sg_size + sg_lane;
          weight_lane[slot] = head_idx < token_count * heads_i
              ? curr_weights_tensor(head_idx)
              : 0.0f;
        }

        // Fuse scale, ReLU, subgroup weight distribution, and head reduction.
        Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
        Tensor tCcC = thr_mma.partition_C(cC);
        CUTE_UNROLL
        for (int i = 0; i < size<0>(tCrC); i++) {
          CUTE_UNROLL
          for (int j = 0; j < size<1>(tCrC); j++) {
            const int head_local = get<0>(tCcC(i, j, 0));
            const float weight = group_broadcast(
                sg,
                weight_lane[head_local / cute::intel::sg_size],
                head_local % cute::intel::sg_size);
            const float v = tCrC(i, j, 0) * col_scale;
            if constexpr (kTokensPerTile == 1) {
              output[0] += (v > 0.0f ? v : 0.0f) * weight;
            } else {
              CUTE_UNROLL
              for (int token = 0; token < kTokensPerTile; ++token) {
                if (head_local / 32 == token) {
                  output[token] += (v > 0.0f ? v : 0.0f) * weight;
                }
              }
            }
          }
        }
      }

      int kv_index = block_start + local_id;
      if (local_id >= actual_block_size || kv_index >= static_cast<int>(p.max_model_len)) {
        continue;
      }
      auto out_tensor = make_tensor(
          p.out_ptr,
          make_layout(
              make_shape(p.batch_size, p.next_n, p.max_model_len),
              make_stride(p.next_n * p.max_model_len, p.max_model_len, _1{})));
      CUTE_UNROLL
      for (int token = 0; token < kTokensPerTile; ++token) {
        if (token < token_count && kv_index <= q_offset + token) {
          out_tensor(batch_idx, q_token_id + token, kv_index) = output[token];
        }
      }
    }
  }
};

// Q-resident multi-page speculative decode kernel for FP8 (heads=32,
// index_dim=128, 2 <= next_n <= 6, block_size in {64, 128}).
// Keeps all next_n Q tokens resident as named K=64 register fragments (no array
// indexing, zero spills in 512 GRF) and weights in SLM, streaming pages_per_wg
// KV pages with zero Q reloads.
template <typename ElementMMA, typename MqaPolicyT, int kMaxTokens>
class fp8_paged_mqa_logits_qres_spec_kernel_t {
 public:
  using MMAOperation = XE_DPAS_TT<8, float, ElementMMA>;
  using WGTile = typename MqaPolicyT::WGTile;
  using SGLayout = typename MqaPolicyT::SGLayout;
  using MMA = typename TiledMMAHelper<
      MMA_Atom<MMAOperation>,
      Layout<WGTile>,
      SGLayout>::TiledMMA;
  using Params = typename fp8_paged_mqa_logits_kernel_t<ElementMMA>::Params;

  static constexpr int64_t kBlockHeads = get<0>(WGTile{});
  static constexpr int64_t kBlockKV = get<1>(WGTile{});
  static constexpr int64_t mma_k_tile = get<2>(WGTile{});
  static constexpr int64_t threads_per_wg = size(MMA{});
  static_assert(kBlockHeads == 32 && mma_k_tile == 64 && threads_per_wg == kBlockKV);
  static_assert(kMaxTokens == 4 || kMaxTokens == 6);

  CUTLASS_DEVICE
  void operator()(const Params& p, char* smem_buf) const {
    const int chunk_idx = int(BlockIdxX());
    const int batch_idx = int(BlockIdxY());
    const int local_id = int(ThreadIdxY());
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

    // For kMaxTokens <= 4, hold weights [next_n, 32] in subgroup registers
    // (zero SLM / barrier); for kMaxTokens == 6, keep weights in SLM so all
    // 6 Q fragments fit in 512 GRF with zero spills.
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    const int lane_id = static_cast<int>(sg.get_local_linear_id());
    const float* w_batch_ptr =
        p.weights_ptr + static_cast<int64_t>(batch_idx) * p.next_n * 32;
    float* w_smem = reinterpret_cast<float*>(smem_buf);
    float w_lane0[2], w_lane1[2], w_lane2[2], w_lane3[2];
    if constexpr (kMaxTokens == 4) {
      auto load_wl = [&](int t, float (&wl)[2]) {
        if (t < next_n_i) {
          wl[0] = w_batch_ptr[t * 32 + lane_id];
          wl[1] = w_batch_ptr[t * 32 + 16 + lane_id];
        } else {
          wl[0] = 0.0f;
          wl[1] = 0.0f;
        }
      };
      load_wl(0, w_lane0);
      load_wl(1, w_lane1);
      load_wl(2, w_lane2);
      load_wl(3, w_lane3);
    } else {
      const int total_weights = next_n_i * 32;
      for (int idx = local_id; idx < total_weights; idx += threads_per_wg) {
        w_smem[idx] = w_batch_ptr[idx];
      }
    }

    auto mma = MMA{};
    auto wg_tile = mma.tile_mnk();
    auto thr_mma = mma.get_slice(local_id);

    Tensor cQ = make_identity_tensor(make_shape(_32{}, _128{}));
    Tensor cKV = make_identity_tensor(make_shape(Int<kBlockKV>{}, _128{}));
    Tensor gQ = local_tile(cQ, select<0, 2>(wg_tile), make_coord(_, _));
    Tensor gKV = local_tile(cKV, select<1, 2>(wg_tile), make_coord(0, _));
    constexpr auto k_payload_step = make_coord(_0{}, Int<mma_k_tile>{});

    auto a00 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a01 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a10 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a11 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a20 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a21 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a30 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a31 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a40 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a41 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a50 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    auto a51 = thr_mma.partition_sg_fragment_A(gQ(_, _, 0, 0));
    {
      const float_e4m3_t* q_batch_ptr =
          p.q_ptr + static_cast<int64_t>(batch_idx) * p.next_n * 32 * 128;
      auto load_q_tok = [&](int t, auto& dst0, auto& dst1) {
        if (t >= next_n_i) return;
        auto curr_q_tensor = make_tensor(
            q_batch_ptr + static_cast<int64_t>(t) * 32 * 128,
            make_layout(make_shape(_32{}, _128{}), make_stride(_128{}, _1{})));
        auto copy_q = make_block_2d_copy_A(mma, curr_q_tensor);
        auto thr_copy_q = copy_q.get_slice(local_id);
        auto tArA = thr_copy_q.partition_sg_fragment_D(gQ(_, _, 0, 0));
        Tensor tAgA = thr_copy_q.partition_S(gQ);
        auto prepared_q = prepare_payloads(copy_q, tAgA(_, _, _, 0, 0));
        copy(copy_q, prepared_q, tArA);
        prepared_q += k_payload_step;
        reorder(tArA, dst0);
        copy(copy_q, prepared_q, tArA);
        reorder(tArA, dst1);
      };
      load_q_tok(0, a00, a01);
      load_q_tok(1, a10, a11);
      load_q_tok(2, a20, a21);
      load_q_tok(3, a30, a31);
      if constexpr (kMaxTokens == 6) {
        load_q_tok(4, a40, a41);
        load_q_tok(5, a50, a51);
      }
    }
    if constexpr (kMaxTokens == 6) {
      barrier_arrive(ScopeWorkgroup);
      barrier_wait(ScopeWorkgroup);
    }

    auto tCrB0 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    auto tCrB1 = thr_mma.partition_sg_fragment_B(gKV(_, _, 0));
    Tensor tCrC0 = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor tCrC1 = partition_fragment_C(mma, select<0, 1>(wg_tile));
    Tensor cC = make_identity_tensor(select<0, 1>(wg_tile));
    Tensor tCcC = thr_mma.partition_C(cC);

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
      auto next_kv_tensor = make_tensor(
          p.kv_ptr + static_cast<int64_t>(next_phys) * p.kv_stride0,
          make_layout(make_shape(Int<kBlockKV>{}, _128{}), make_stride(_128{}, _1{})));
      auto copy_kv = make_block_2d_copy_B(mma, next_kv_tensor);
      auto prefetch_kv = make_block_2d_prefetch(copy_kv);
      auto thr_pf = prefetch_kv.get_slice(local_id);
      Tensor pBgB = thr_pf.partition_S(gKV);
      auto prepared_pf = prepare_payloads(prefetch_kv, pBgB(_, _, _, 0));
      prefetch(prefetch_kv, prepared_pf);
      prepared_pf += k_payload_step;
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
      const float col_scale = valid_kv
          ? p.scales_ptr[static_cast<int64_t>(physical_block) * p.scale_stride0 + local_id]
          : 0.0f;

      {
        auto curr_kv_tensor = make_tensor(
            p.kv_ptr + static_cast<int64_t>(physical_block) * p.kv_stride0,
            make_layout(make_shape(Int<kBlockKV>{}, _128{}), make_stride(_128{}, _1{})));
        auto copy_kv = make_block_2d_copy_B(mma, curr_kv_tensor);
        auto thr_copy_kv = copy_kv.get_slice(local_id);
        auto tBrB = thr_copy_kv.partition_sg_fragment_D(gKV(_, _, 0));
        Tensor tBgB = thr_copy_kv.partition_S(gKV);
        auto prepared_kv = prepare_payloads(copy_kv, tBgB(_, _, _, 0));
        copy(copy_kv, prepared_kv, tBrB);
        prepared_kv += k_payload_step;
        reorder(tBrB, tCrB0);
        copy(copy_kv, prepared_kv, tBrB);
        reorder(tBrB, tCrB1);
      }
      // Hide next random HBM KV page latency behind the 2..6 token DPAS + epilogue.
      prefetch_page(logical_block + 1);

      auto run_gemm = [&](auto const& q0, auto const& q1, auto& c_dst) {
        gemm(mma.without_acc(), q0, tCrB0, c_dst);
        gemm(mma, q1, tCrB1, c_dst);
      };
      auto run_epi = [&](int t, auto const& c_src) {
        const int64_t q_offset = static_cast<int64_t>(context_len) - next_n_i + t;
        float acc0 = 0.0f, acc1 = 0.0f;
        if constexpr (kMaxTokens == 4) {
          const float wl0 = (t == 0) ? w_lane0[0] : (t == 1) ? w_lane1[0] : (t == 2) ? w_lane2[0] : w_lane3[0];
          const float wl1 = (t == 0) ? w_lane0[1] : (t == 1) ? w_lane1[1] : (t == 2) ? w_lane2[1] : w_lane3[1];
          CUTE_UNROLL
          for (int j = 0; j < kEpiM1; ++j) {
            CUTE_UNROLL
            for (int i = 0; i < kEpiM0; i += 2) {
              const int r0 = static_cast<int>(get<0>(tCcC(i + 0, j, 0)));
              const int r1 = static_cast<int>(get<0>(tCcC(i + 1, j, 0)));
              const float w0 = sycl::group_broadcast(sg, (r0 < 16) ? wl0 : wl1, r0 & 15);
              const float w1 = sycl::group_broadcast(sg, (r1 < 16) ? wl0 : wl1, r1 & 15);
              acc0 = sycl::fma(sycl::fmax(c_src(i + 0, j, 0), 0.0f), w0, acc0);
              acc1 = sycl::fma(sycl::fmax(c_src(i + 1, j, 0), 0.0f), w1, acc1);
            }
          }
        } else {
          const float* wt = w_smem + t * 32;
          CUTE_UNROLL
          for (int j = 0; j < kEpiM1; ++j) {
            CUTE_UNROLL
            for (int i = 0; i < kEpiM0; i += 2) {
              acc0 = sycl::fma(
                  sycl::fmax(c_src(i + 0, j, 0), 0.0f),
                  wt[get<0>(tCcC(i + 0, j, 0))],
                  acc0);
              acc1 = sycl::fma(
                  sycl::fmax(c_src(i + 1, j, 0), 0.0f),
                  wt[get<0>(tCcC(i + 1, j, 0))],
                  acc1);
            }
          }
        }
        if (valid_kv && kv_index <= q_offset) {
          out_batch_base[static_cast<int64_t>(t) * p.max_model_len + kv_index] =
              (acc0 + acc1) * col_scale;
        }
      };

      // Ping-pong tCrC0/tCrC1 so DPAS(t+1) overlaps with epilogue(t).
      run_gemm(a00, a01, tCrC0);
      run_gemm(a10, a11, tCrC1);
      run_epi(0, tCrC0);
      if (2 < next_n_i) {
        run_gemm(a20, a21, tCrC0);
        run_epi(1, tCrC1);
        if (3 < next_n_i) {
          run_gemm(a30, a31, tCrC1);
          run_epi(2, tCrC0);
          if constexpr (kMaxTokens == 6) {
            if (4 < next_n_i) {
              run_gemm(a40, a41, tCrC0);
              run_epi(3, tCrC1);
              if (5 < next_n_i) {
                run_gemm(a50, a51, tCrC1);
                run_epi(4, tCrC0);
                run_epi(5, tCrC1);
              } else {
                run_epi(4, tCrC0);
              }
            } else {
              run_epi(3, tCrC1);
            }
          } else {
            run_epi(3, tCrC1);
          }
        } else {
          run_epi(2, tCrC0);
        }
      } else {
        run_epi(1, tCrC1);
      }
    }
  }
};

template <typename ElementMMA, int BlockKV = 64>
class fp8_paged_mqa_logits_small_head_kernel_t {
 public:
  using TiledKernel = fp8_paged_mqa_logits_kernel_t<ElementMMA>;
  using Params = typename TiledKernel::Params;

  static constexpr int64_t kBlockHeads = 4;
  static constexpr int64_t kBlockKV = BlockKV;
  static constexpr int64_t threads_per_wg = BlockKV;

  CUTLASS_DEVICE
  void operator()(const Params& p, char*) const {
    const int batch_idx = int(BlockIdxX());
    const int logical_block_idx = int(BlockIdxY());
    const int local_id = int(ThreadIdxY());

    if (logical_block_idx >= p.max_blocks) {
      return;
    }

    const int32_t context_len = p.context_ptr[batch_idx];
    const int block_start =
        logical_block_idx * static_cast<int>(p.block_size);
    if (block_start >= context_len) {
      return;
    }

    const int32_t physical_block =
        p.block_tables_ptr[batch_idx * p.max_blocks + logical_block_idx];
    if (physical_block < 0 || physical_block >= p.num_blocks) {
      return;
    }

    const int kv_index = block_start + local_id;
    if (local_id >= p.block_size || kv_index >= context_len ||
        kv_index >= p.max_model_len) {
      return;
    }

    const auto* kv =
        p.kv_ptr + physical_block * p.kv_stride0 + local_id * p.index_dim;
    const float kv_scale =
        p.scales_ptr[physical_block * p.scale_stride0 + local_id];

    for (int q_token = 0; q_token < p.next_n; ++q_token) {
      const int q_offset =
          context_len - static_cast<int>(p.next_n) + q_token;
      if (kv_index > q_offset) {
        continue;
      }

      const int64_t query_row =
          (static_cast<int64_t>(batch_idx) * p.next_n + q_token) *
          p.heads;
      float output = 0.0f;
      for (int head = 0; head < p.heads; ++head) {
        const auto* query =
            p.q_ptr + (query_row + head) * p.index_dim;
        float dot = 0.0f;
        for (int dim = 0; dim < p.index_dim; ++dim) {
          dot += static_cast<float>(query[dim]) *
                 static_cast<float>(kv[dim]);
        }
        const float score = dot * kv_scale;
        output += (score > 0.0f ? score : 0.0f) *
                  p.weights_ptr[query_row + head];
      }
      p.out_ptr[(static_cast<int64_t>(batch_idx) * p.next_n + q_token) *
                    p.max_model_len +
                kv_index] = output;
    }
  }
};


namespace FLASH_NAMESPACE {

template <typename ElementMMA>
torch::Tensor mqa_logits_fp8_impl(
    const torch::Tensor& q, // (seq_len, num_heads, head_dim), dtype float8
    const torch::Tensor& kv, // (seq_len_kv, head_dim), dtype float8
    const torch::Tensor& kv_scales, // (seq_len_kv), dtype float32
    const torch::Tensor& weights, // (seq_len, num_heads), dtype float32
    const torch::Tensor& cu_seqlen_ks, // (seq_len), dtype int32
    const torch::Tensor& cu_seqlen_ke, // (seq_len), dtype int32
    bool clean_logits,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t seq_len_kv) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    auto logits = clean_logits
    ? torch::full(
      {seq_len, seq_len_kv},
      neg_inf,
      torch::dtype(torch::kFloat).device(q.device()).requires_grad(false))
    : torch::empty(
      {seq_len, seq_len_kv},
      torch::dtype(torch::kFloat).device(q.device()).requires_grad(false));

  const auto* q_ptr = reinterpret_cast<const float_e4m3_t*>(q.data_ptr());
  const auto* kv_ptr = reinterpret_cast<const float_e4m3_t*>(kv.data_ptr());
  const float* scales_ptr = kv_scales.data_ptr<float>();
  const float* weights_ptr = weights.data_ptr<float>();
  const int32_t* ks_ptr = cu_seqlen_ks.data_ptr<int32_t>();
  const int32_t* ke_ptr = cu_seqlen_ke.data_ptr<int32_t>();
  float* out_ptr = logits.data_ptr<float>();

  if (seq_len == 0 || seq_len_kv == 0) return logits;

  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using Baseline = fp8_mqa_logits_kernel_t<ElementMMA>;
  typename Baseline::Params params{
    q_ptr, kv_ptr, scales_ptr, weights_ptr, ks_ptr, ke_ptr, out_ptr,
    seq_len, num_heads, head_dim, seq_len_kv
  };

  auto launch_kernel_grf = [&](auto kernel, int64_t grid_x, int64_t grid_y, auto grf_tag) {
    using Kernel = decltype(kernel);
    constexpr int kGrfSize = decltype(grf_tag)::value;
    dim3 block(1, Kernel::threads_per_wg, 1);
    dim3 grid(grid_x, grid_y, 1);
    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);
    const int smem_size = static_cast<int>(Kernel::kBlockHeads * sizeof(float));

#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
    using namespace compat::experimental;
    auto event = launch<cutlass::device_kernel<Kernel>>(
        launch_policy{sycl_grid, sycl_block, local_mem_size{static_cast<std::size_t>(smem_size)},
                      kernel_properties{sycl_exp::sub_group_size<16>,
                                        DEEPKLOX_GRF_PROP(kGrfSize)}},
        queue, params);
#else
    compat::experimental::launch_properties launch_props {
      sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size),
    };
    compat::experimental::kernel_properties kernel_props{
      sycl::ext::oneapi::experimental::sub_group_size<16>,
      DEEPKLOX_GRF_PROP(kGrfSize)
    };
    compat::experimental::launch_policy policy{sycl_grid, sycl_block, launch_props, kernel_props};
    auto event = compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
        policy, queue, params);
#endif
  };
  auto launch_kernel = [&](auto kernel, int64_t grid_x, int64_t grid_y) {
    launch_kernel_grf(kernel, grid_x, grid_y, std::integral_constant<int, 512>{});
  };

  // grid.x walks KV splits and grid.y query work-groups so concurrent splits
  // of long-KV rows spread across all L2 banks while sharing Q and KV.
  auto launch_resident = [&](auto kernel, auto grf_tag) {
    using Kernel = decltype(kernel);
    // Split the KV range until ~target_wgs work-groups run, keeping at least
    // min_split_len KV rows per split.
    constexpr int64_t target_wgs = 512;
    constexpr int64_t min_split_len = 512;
    const int64_t q_wgs = cute::ceil_div(seq_len, Kernel::kTokens);
    const int64_t kv_blocks = cute::ceil_div(seq_len_kv, Kernel::kBlockKV);
    const int64_t max_splits = cute::max(
        int64_t{1}, seq_len_kv / cute::max(min_split_len, Kernel::kBlockKV));
    int64_t splits = cute::min(
        max_splits, cute::max(int64_t{1}, cute::ceil_div(target_wgs, q_wgs)));
    int64_t split_blocks = cute::ceil_div(kv_blocks, splits);
    if (seq_len >= 512 && seq_len_kv >= 32768) {
      constexpr int64_t kMaxBlocksPerSplit = (Kernel::kBlockKV == 256) ? 31 : 63;
      const int64_t min_splits = cute::ceil_div(kv_blocks, kMaxBlocksPerSplit);
      splits = cute::min(kv_blocks, cute::max(splits, min_splits));
      split_blocks = cute::ceil_div(kv_blocks, splits);
      // Keep split_blocks * kBlockKV * 4B coprime to the L2 bank interleave.
      if (splits < kv_blocks && (split_blocks % 2 == 0)) {
        ++split_blocks;
      }
      splits = cute::ceil_div(kv_blocks, split_blocks);
    }
    params.kv_split_len = splits > 1 ? split_blocks * Kernel::kBlockKV : 0;
    launch_kernel_grf(kernel, q_wgs, splits, grf_tag);
  };
  constexpr int64_t kStreamOutMinBytes = 64LL * 1024 * 1024;
  const bool stream_out =
      (seq_len * seq_len_kv * static_cast<int64_t>(sizeof(float)) >= kStreamOutMinBytes) &&
      (reinterpret_cast<uintptr_t>(out_ptr) % 64 == 0) &&
      (seq_len_kv % 16 == 0);
  auto launch_resident_policy = [&](auto policy_tag, auto tokens_tag, auto grf_tag) {
    using Policy = decltype(policy_tag);
    constexpr int kTok = decltype(tokens_tag)::value;
    if (stream_out) {
      launch_resident(
          fp8_mqa_logits_resident_q_kernel_t<ElementMMA, Policy, kTok, true>{}, grf_tag);
    } else {
      launch_resident(
          fp8_mqa_logits_resident_q_kernel_t<ElementMMA, Policy, kTok, false>{}, grf_tag);
    }
  };
  constexpr int64_t kMaxResidentKvLen =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) - 512;
  // Keep only specialization eligibility; choose Q/KV length thresholds after
  // measuring both production paths, not from diagnostic timings.
  if (num_heads == 64 && head_dim == 128 && seq_len_kv <= kMaxResidentKvLen) {
    launch_resident_policy(w8a8_policy_h64_n128{}, std::integral_constant<int, 1>{},
                           std::integral_constant<int, 512>{});
  } else if (num_heads == 32 && head_dim == 128 && seq_len_kv <= kMaxResidentKvLen) {
    if (seq_len >= 512 && seq_len <= 8192 && seq_len_kv <= 8192) {
      const int sm_count = query_sm_count(queue);
      const int persistent_wg = std::max<int>(1, static_cast<int>(std::min<int64_t>(
          seq_len, static_cast<int64_t>(sm_count) * 8)));
      launch_kernel(fp8_mqa_logits_h32_short_kv_kernel_t<ElementMMA>{}, persistent_wg, 1);
    } else if (seq_len >= 128 && seq_len_kv >= 8192) {
      launch_resident_policy(w8a8_policy_h64_n128{}, std::integral_constant<int, 2>{},
                             std::integral_constant<int, 512>{});
    } else {
      launch_resident_policy(w8a8_policy_h32_n256{}, std::integral_constant<int, 1>{},
                             std::integral_constant<int, 512>{});
    }
  } else {
    launch_kernel(Baseline{}, cute::ceil_div(seq_len_kv, Baseline::kBlockKV), seq_len);
  }

  return logits;
}

template <typename ElementMMA>
torch::Tensor paged_mqa_logits_fp8_impl(
    const torch::Tensor& q, // (batch_size, next_n, heads, index_dim), dtype float8
    const torch::Tensor& kv, // (num_blocks, block_size, 1, index_dim), dtype float8, only contiguous in each block
    const torch::Tensor& kv_scales, // (num_blocks, block_size, 1, 1), dtype float32, only contiguous in each block
    const torch::Tensor& weights, // (batch_size * next_n, heads), dtype float32
    const torch::Tensor& context_lens, // (batch_size), dtype int32
    const torch::Tensor& block_tables, // (batch_size, max_blocks), dtype int32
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

  auto logits = clean_logits
    ? torch::full(
      {batch_size * next_n, max_model_len},
      neg_inf,
      torch::dtype(torch::kFloat).device(q.device()).requires_grad(false))
    : torch::empty(
      {batch_size * next_n, max_model_len},
      torch::dtype(torch::kFloat).device(q.device()).requires_grad(false));

  if (batch_size == 0 || next_n == 0) {
    return logits;
  }

  const auto* q_ptr = reinterpret_cast<const float_e4m3_t*>(q.data_ptr());
  const auto* kv_ptr = reinterpret_cast<const float_e4m3_t*>(kv.data_ptr());
  const float* scale_ptr = kv_scales.data_ptr<float>();
  const float* weights_ptr = weights.data_ptr<float>();
  const int32_t* context_ptr = context_lens.data_ptr<int32_t>();
  const int32_t* block_tables_ptr = block_tables.data_ptr<int32_t>();
  float* out_ptr = logits.data_ptr<float>();

  // kv and kv_scales are non-contiguous, so we need to use the strides to
  // access them correctly
  const int64_t kv_stride0 = kv.stride(0); // block_size * (index_dim + 4)
  const int64_t kv_stride1 = kv.stride(1); // index_dim
  const int64_t kv_stride3 = kv.stride(3); // 1
  const int64_t scale_stride0 = kv_scales.stride(0); // block_size * (index_dim + 4)
  const int64_t scale_stride1 = kv_scales.stride(1); // 1

  TORCH_CHECK(kv_stride1 == index_dim, "kv index_dim stride mismatch");
  TORCH_CHECK(kv_stride3 == 1, "kv last dim stride mismatch");
  TORCH_CHECK(scale_stride1 == 1, "kv_scales last dim stride mismatch");

  auto queue = c10::xpu::getCurrentXPUStream().queue();
  using SmallHeadKernel = fp8_paged_mqa_logits_small_head_kernel_t<ElementMMA>;

  auto launch_kernel = [&](auto kernel, int smem_size, auto grf_size, bool page_fastest = false,
                           int64_t grid_x_override = 0, int32_t pages_per_wg = 1) {
    using Kernel = decltype(kernel);
    constexpr int kGrfSize = decltype(grf_size)::value;
    const int64_t block_count = cute::ceil_div(max_model_len, block_size);

    dim3 block(1, Kernel::threads_per_wg, 1);
    dim3 grid = grid_x_override > 0
        ? dim3(grid_x_override, batch_size, 1)
        : (page_fastest ? dim3(block_count, batch_size, 1)
                        : dim3(batch_size, block_count, 1));

    const auto sycl_block = compat::dim3(block.x, block.y, block.z);
    const auto sycl_grid = compat::dim3(grid.x, grid.y, grid.z);

    typename Kernel::Params params{
        q_ptr,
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
        kv_stride0,
        scale_stride0,
        pages_per_wg};
#if !defined(SYCL_EXT_ONEAPI_WORK_GROUP_SCRATCH_MEMORY)
    using namespace compat::experimental;
    launch<cutlass::device_kernel<Kernel>>(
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
        sycl::ext::oneapi::experimental::work_group_scratch_size(smem_size)};
    compat::experimental::kernel_properties kernel_props{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(kGrfSize)};
    compat::experimental::launch_policy policy{
        sycl_grid, sycl_block, launch_props, kernel_props};
    compat::experimental::launch<cutlass::device_kernel<Kernel>, Kernel>(
        policy, queue, params);
#endif
  };

  if ((block_size == 64 || block_size == 128) &&
      heads <= SmallHeadKernel::kBlockHeads && index_dim == 128) {
    if (block_size == 64) {
      launch_kernel(
          SmallHeadKernel{}, 0, std::integral_constant<int, 256>{});
    } else {
      launch_kernel(
          fp8_paged_mqa_logits_small_head_kernel_t<ElementMMA, 128>{},
          0,
          std::integral_constant<int, 256>{});
    }
  } else {
    // Match each tiled workgroup to one physical KV page.
    // The tiled epilogue distributes weights across subgroup registers, so no
    // workgroup scratch is required.
    // 192 GRF keeps 8 threads/EU on Xe3P while leaving register headroom.
    // maximum_registers<192> needs DPC++ 2026.4. Older compilers take 128 (no
    // spill, faster than 256), except the two-token tile, which spills at 128.
#if defined(__INTEL_LLVM_COMPILER) && __INTEL_LLVM_COMPILER >= 20260400
    constexpr int kTiledGrf = 192;
    constexpr int kTiledTwoTokenGrf = 192;
#else
    constexpr int kTiledGrf = 128;
    constexpr int kTiledTwoTokenGrf = 256;
#endif
    auto launch_tiled = [&](auto kernel) {
      constexpr int kGrf =
          decltype(kernel)::tokens_per_tile == 2 ? kTiledTwoTokenGrf : kTiledGrf;
      launch_kernel(kernel, 0, std::integral_constant<int, kGrf>{}, decltype(kernel)::page_fastest);
    };
    // Long contexts: order the grid page-fastest so resident WGs stream
    // neighbouring pages of one request; batch-fastest ordering makes them hit
    // addresses one request-stride apart (DRAM camping on contiguous layouts).
    constexpr int64_t kPageFastestMinContextLen = static_cast<int64_t>(32) * 1024;
    const bool use_page_fastest = max_model_len >= kPageFastestMinContextLen;

#define DISPATCH_TILED_POLICY(Policy)                                          \
  do {                                                                         \
    if (use_page_fastest) {                                                    \
      launch_tiled(fp8_paged_mqa_logits_kernel_t<ElementMMA, Policy, true>{}); \
    } else {                                                                   \
      launch_tiled(                                                            \
          fp8_paged_mqa_logits_kernel_t<ElementMMA, Policy, false>{});         \
    }                                                                          \
  } while (false)

    if (heads == 32 && index_dim == 128 && next_n >= 2 && next_n <= 6 &&
        (block_size == 64 || block_size == 128)) {
      const int64_t block_count = cute::ceil_div(max_model_len, block_size);
      const int64_t target_wgs = (block_size == 128) ? 256 : 512;
      constexpr int64_t kMaxPagesPerWG = 64;
      const int64_t target_chunks = cute::max(int64_t(1), target_wgs / batch_size);
      const int32_t pages_per_wg = static_cast<int32_t>(
          cute::min(kMaxPagesPerWG, cute::max(int64_t(1), cute::ceil_div(block_count, target_chunks))));
      const int64_t num_chunks = cute::ceil_div(block_count, int64_t(pages_per_wg));
      const int w_smem_bytes = (next_n <= 4) ? 0 : static_cast<int>(next_n * 32 * sizeof(float));
      if (next_n <= 4) {
        if (block_size == 64) {
          launch_kernel(
              fp8_paged_mqa_logits_qres_spec_kernel_t<ElementMMA, w8a8_policy_m_32_n_64_k_64, 4>{},
              w_smem_bytes,
              std::integral_constant<int, 512>{},
              true,
              num_chunks,
              pages_per_wg);
        } else {
          launch_kernel(
              fp8_paged_mqa_logits_qres_spec_kernel_t<ElementMMA, w8a8_policy_m_32_n_128_k_64, 4>{},
              w_smem_bytes,
              std::integral_constant<int, 512>{},
              true,
              num_chunks,
              pages_per_wg);
        }
      } else {
        if (block_size == 64) {
          launch_kernel(
              fp8_paged_mqa_logits_qres_spec_kernel_t<ElementMMA, w8a8_policy_m_32_n_64_k_64, 6>{},
              w_smem_bytes,
              std::integral_constant<int, 512>{},
              true,
              num_chunks,
              pages_per_wg);
        } else {
          launch_kernel(
              fp8_paged_mqa_logits_qres_spec_kernel_t<ElementMMA, w8a8_policy_m_32_n_128_k_64, 6>{},
              w_smem_bytes,
              std::integral_constant<int, 512>{},
              true,
              num_chunks,
              pages_per_wg);
        }
      }
    } else if (block_size == 64) {
      if (heads == 32 && index_dim == 128 && next_n >= 2) {
        if (use_page_fastest) {
          launch_tiled(
              fp8_paged_mqa_logits_kernel_t<ElementMMA, w8a8_policy_m_64, true, 2>{});
        } else {
          launch_tiled(
              fp8_paged_mqa_logits_kernel_t<ElementMMA, w8a8_policy_m_64, false, 2>{});
        }
      } else if (heads <= 32) {
        // No padded M rows for heads <= 32.
        DISPATCH_TILED_POLICY(w8a8_policy_m_32);
      } else {
        DISPATCH_TILED_POLICY(w8a8_policy_m_64);
      }
    } else if (block_size == 128) {
      if (heads == 32 && index_dim == 128 && next_n >= 2) {
        if (use_page_fastest) {
          launch_tiled(
              fp8_paged_mqa_logits_kernel_t<ElementMMA, w8a8_policy_m_64_n_128, true, 2>{});
        } else {
          launch_tiled(
              fp8_paged_mqa_logits_kernel_t<ElementMMA, w8a8_policy_m_64_n_128, false, 2>{});
        }
      } else if (heads <= 32) {
        DISPATCH_TILED_POLICY(w8a8_policy_m_32_n_128);
      } else {
        DISPATCH_TILED_POLICY(w8a8_policy_m_64_n_128);
      }
    } else {
      TORCH_CHECK(false,
                  "paged_mqa_logits_fp8 currently only supports block_size in "
                  "{64, 128}, but got ",
                  block_size);
    }
#undef DISPATCH_TILED_POLICY
  }

  return logits;
}

torch::Tensor mqa_logits_fp8_xe3p(
    const torch::Tensor& q,
    const torch::Tensor& kv,
    const torch::Tensor& kv_scales,
    const torch::Tensor& weights,
    const torch::Tensor& cu_seqlen_ks,
    const torch::Tensor& cu_seqlen_ke,
    bool clean_logits,
    int64_t seq_len,
    int64_t num_heads,
    int64_t head_dim,
    int64_t seq_len_kv) {
  return mqa_logits_fp8_impl<float_e4m3_t>(
      q,
      kv,
      kv_scales,
      weights,
      cu_seqlen_ks,
      cu_seqlen_ke,
      clean_logits,
      seq_len,
      num_heads,
      head_dim,
      seq_len_kv);
}

torch::Tensor paged_mqa_logits_fp8_xe3p(
    const torch::Tensor& q,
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
  return paged_mqa_logits_fp8_impl<float_e4m3_t>(
      q,
      kv,
      kv_scales,
      weights,
      context_lens,
      block_tables,
      clean_logits,
      batch_size,
      next_n,
      heads,
      index_dim,
      num_blocks,
      block_size,
      max_blocks,
      max_model_len);
}

} // namespace FLASH_NAMESPACE
