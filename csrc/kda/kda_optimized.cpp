/******************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 ******************************************************************************/
#include "namespace_config.h"

#include "flash_common_xpu.hpp"
#include "kda/kda_backend.h"
#include "kda/kda_decode_common.h"
#include "kda/kda_gate.hpp"
#include "kda/kda_sg_reduce.hpp"
#include "kda/kda_state_load.h"
#include "kda/xe_3/flash_kda_xe3.h"
#include "utils.h"

#include <ATen/xpu/XPUContext.h>
#include <c10/xpu/XPUStream.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <cstdio>
#include <functional>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <sycl/ext/oneapi/bfloat16.hpp>
#include <sycl/sycl.hpp>

#include <cute/tensor.hpp>

#include <cute/util/compat.hpp>
#include <cute/util/xe_split_barrier.hpp>

#include <cutlass/kernel_hardware_info.h>
#include <cutlass/array.h>
#include <cutlass/platform/platform.h>

#ifndef DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE
#define DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE 512
#endif
#ifndef DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH
#define DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH 1
#endif
#if DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE != 128 && \
  DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE != 256 && \
  DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE != 512
#error "DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE must be 128, 256, or 512"
#endif
#if DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH != 0 && \
  DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH != 1
#error "DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH must be 0 or 1"
#endif

// Per-kernel GRF sizes for the fast path. Xe3P has a 512-register GRF budget.
#ifndef DEEPKLOX_KDA_FAST_GRF_SMALL
#define DEEPKLOX_KDA_FAST_GRF_SMALL 256
#endif

#ifndef DEEPKLOX_KDA_FAST_GRF_LARGE
#define DEEPKLOX_KDA_FAST_GRF_LARGE 512
#endif

#ifndef DEEPKLOX_KDA_PREFILL_IMPL
#define DEEPKLOX_KDA_PREFILL_IMPL 0
#endif

#ifndef DEEPKLOX_KDA_K2_VALUE_STRIPE
#define DEEPKLOX_KDA_K2_VALUE_STRIPE 16
#endif

#ifndef DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE
#define DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE 64
#endif

#ifndef DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE
#define DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE 2
#endif

#ifndef DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE
#define DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE 64
#endif

#ifndef DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH
#define DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH 1
#endif

#ifndef DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS
#define DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS 1
#endif

#ifndef DEEPKLOX_KDA_K2_UPDATE_PREFETCH
#define DEEPKLOX_KDA_K2_UPDATE_PREFETCH 0
#endif

#ifndef DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE
#define DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE 1
#endif

#ifndef DEEPKLOX_KDA_K2_VECTOR_V_LOAD
#define DEEPKLOX_KDA_K2_VECTOR_V_LOAD 0
#endif


#ifndef DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE
#define DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE 0
#endif

#ifndef DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE
#define DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE 0
#endif

#ifndef DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS
#define DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS 0
#endif

#ifndef DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION
#define DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION 1
#endif

#ifndef DEEPKLOX_KDA_NATIVE_INT32_INDICES
#define DEEPKLOX_KDA_NATIVE_INT32_INDICES 1
#endif

#ifndef DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN
#define DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN 0
#endif

#ifndef DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE
#define DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE 0
#endif

#if DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE != 32 && \
  DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE != 64 && \
  DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE != 128
#error "DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE must be 32, 64, or 128"
#endif

#if DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE < 1 || \
  DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE > 4
#error "DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE must be between 1 and 4"
#endif

#if DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE != 16 && \
  DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE != 32 && \
  DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE != 64 && \
  DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE != 128
#error "DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE must be 16, 32, 64, or 128"
#endif


#if DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH != 0 && \
  DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH != 1
#error "DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS != 0 && \
  DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS != 1
#error "DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_UPDATE_PREFETCH != 0 && \
  DEEPKLOX_KDA_K2_UPDATE_PREFETCH != 1
#error "DEEPKLOX_KDA_K2_UPDATE_PREFETCH must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE != 0 && \
  DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE != 1
#error "DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE must be 0 or 1"
#endif

#ifdef DEEPKLOX_KDA_K2_VECTOR_STATE_UPDATE
#error "DEEPKLOX_KDA_K2_VECTOR_STATE_UPDATE is removed: the vector state update is the only K2 state update"
#endif

// Removed build options; the factor kernel reads these choices at run time.
#if defined(DEEPKLOX_KDA_FACTOR_G_BLOCK_LOAD) || \
  defined(DEEPKLOX_KDA_FACTOR_FULL_CHUNK_SPECIALIZATION)
#error "DEEPKLOX_KDA_FACTOR_G_BLOCK_LOAD / DEEPKLOX_KDA_FACTOR_FULL_CHUNK_SPECIALIZATION are removed; set DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD / DEEPKLOX_KDA_XE3_FACTOR_FULL_CHUNK_SCAN at run time"
#endif

#if DEEPKLOX_KDA_K2_VECTOR_V_LOAD != 0 && \
  DEEPKLOX_KDA_K2_VECTOR_V_LOAD != 1
#error "DEEPKLOX_KDA_K2_VECTOR_V_LOAD must be 0 or 1"
#endif


#if DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE != 0 && \
  DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE != 1
#error "DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE != 0 && \
  DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE != 1
#error "DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS != 0 && \
  DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS != 1
#error "DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS must be 0 or 1"
#endif

#if DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION != 0 && \
  DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION != 1
#error "DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION must be 0 or 1"
#endif

#if DEEPKLOX_KDA_NATIVE_INT32_INDICES != 0 && \
  DEEPKLOX_KDA_NATIVE_INT32_INDICES != 1
#error "DEEPKLOX_KDA_NATIVE_INT32_INDICES must be 0 or 1"
#endif

#if DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN != 0 && \
  DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN != 1
#error "DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN must be 0 or 1"
#endif

#if DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE != 0 && \
  DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE != 1
#error "DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE must be 0 or 1"
#endif

#if DEEPKLOX_KDA_PREFILL_IMPL != 0 && DEEPKLOX_KDA_PREFILL_IMPL != 1
#error "DEEPKLOX_KDA_PREFILL_IMPL must be 0 (FlashKDA) or 1 (GDN-inspired)"
#endif

namespace {

using namespace cute;

template <typename T>
inline T* ptr(at::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

template <typename T>
inline const T* ptr(const at::Tensor& t) {
  return reinterpret_cast<const T*>(t.data_ptr());
}

inline bool env_flag_on(const char* name) {
  const char* v = std::getenv(name);
  if (v == nullptr) {
    return false;
  }
  std::string s(v);
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return !(s.empty() || s == "0" || s == "false" || s == "off" || s == "no");
}

inline int env_int_or(const char* name, int fallback) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') {
    return fallback;
  }
  char* end = nullptr;
  const long parsed = std::strtol(v, &end, 10);
  if (end == v || parsed <= 0) {
    return fallback;
  }
  return static_cast<int>(parsed);
}

using kda_gate::kda_factor_gate_log;
using kda_gate::kda_factor_sigmoid;

template <typename InT, typename OutT, int GrfSize, typename PolicyTag>
class KdaFwdKernel;

template <typename InT, typename OutT, int GrfSize, int WorkgroupSize,
          typename IndexT, typename StateT>
class KdaDecodeFused128Kernel;

template <typename InT, typename OutT, int GrfSize, int RowsPerSg,
          int SgPerWg, bool ActStreamL1, bool HasLowerBound, bool StateStoreUc,
          typename IndexT, typename StateT, typename BetaT>
class KdaDecodeLaneK128Kernel;

template <typename IndexT, int GrfSize>
class KdaPrefillChunkFactor128Kernel;

template <typename IndexT, int GrfSize>
class KdaPrefillXe3Resident128Kernel;

template <int GrfSize>
class KdaPrefillChunkGram128Kernel;

template <typename IndexT, int GrfSize, int ValueTilesPerGroup,
          bool UsePipeline, bool ResidentState, int CarryChunks>
class KdaPrefillChunkK2Kernel;

template <typename IndexT, int GrfSize, int ValueTilesPerGroup,
          bool ResidentState, int CarryChunks>
class KdaPrefillChunkK2ShortKernel;

template <typename IndexT>
class KdaPrefillChunkK2GdnKernel;

class KdaIndexInt32ToInt64Kernel;

template <typename IndexT>
class KdaPrefillTileOffsetsKernel;

class KdaDecodePrepare128Kernel;

class KdaDecodeDpas128Kernel;

template <int GrfSize>
struct KdaSyclTlaPolicy;

template <int GrfSize>
struct KdaSyclTlaPolicySmall;

template <>
struct KdaSyclTlaPolicy<256> {
  static constexpr int kSgSize = 16;
  static constexpr int kWgSize = 64;
  static constexpr int kDTile = 32;
  static constexpr int kVecWidth = 4;
  static constexpr int kDvGroupElems = 128;
  using WgShape = Shape<_1, _1, _64>;
};

template <>
struct KdaSyclTlaPolicySmall<256> {
  static constexpr int kSgSize = 16;
  static constexpr int kWgSize = 32;
  static constexpr int kDTile = 32;
  static constexpr int kVecWidth = 4;
  static constexpr int kDvGroupElems = 128;
  using WgShape = Shape<_1, _1, _32>;
};

template <typename InT, typename OutT, int GrfSize, typename Policy>
void launch_kda_fwd_kernel(
    sycl::queue& q,
    const InT* q_ptr,
    const InT* k_ptr,
    const OutT* v_ptr,
    const float* decay_ptr,
    float* state_ptr,
    OutT* out_ptr,
    int batch,
    int seqlen,
    int heads,
    int head_dim,
    int value_dim) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  static constexpr int kSgSize = Policy::kSgSize;
  static constexpr int kWgSize = static_cast<int>(size<2>(typename Policy::WgShape{}));
  static constexpr int kDTile = Policy::kDTile;
  static constexpr int kVecWidth = Policy::kVecWidth;
  static constexpr int kDvGroupElems = Policy::kDvGroupElems;
  static_assert(kWgSize == Policy::kWgSize, "Policy WgShape and kWgSize must match");
  int dv_group_elems = env_int_or("DEEPKLOX_KDA_DV_GROUP_ELEMS", kDvGroupElems);
  // Avoid over-splitting by default: too-small Dv chunks can leave most lanes idle.
  if (std::getenv("DEEPKLOX_KDA_DV_GROUP_ELEMS") == nullptr) {
    if (value_dim >= 128) {
      dv_group_elems = 128;
    } else if (value_dim >= 64) {
      dv_group_elems = 64;
    }
  }
  dv_group_elems = std::max(1, std::min(value_dim, dv_group_elems));
  const int dv_groups = ceil_div(value_dim, dv_group_elems);
  const int total_groups = batch * heads * dv_groups;
  const int total_threads = total_groups * kWgSize;
  const size_t global = static_cast<size_t>(ceil_div(total_threads, kWgSize) * kWgSize);

    // Double-buffer q/k tiles in local memory to stage the next d-tile while computing current.
    struct Kernel {
      int total_groups;
      int dv_groups;
      int heads;
      int dv_group_elems;
      int value_dim;
      int seqlen;
      int head_dim;
      const float* decay_ptr;
      const OutT* v_ptr;
      const InT* q_ptr;
      const InT* k_ptr;
      float* state_ptr;
      OutT* out_ptr;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<kSgSize>,
            DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(static_cast<size_t>(4 * kDTile) * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
          float* q_tile_acc = deepklox::scratch_ptr<float>();
          float* k_tile_acc = q_tile_acc + static_cast<int64_t>(2 * kDTile);
          const int group_linear = static_cast<int>(item.get_group_linear_id());
          if (group_linear >= total_groups) {
            return;
          }

          const int lid = static_cast<int>(item.get_local_linear_id());

          const int bh = group_linear / dv_groups;
          const int dv_group = group_linear % dv_groups;
          const int b = bh / heads;
          const int h_idx = bh % heads;
          const int dv_group_start = dv_group * dv_group_elems;
          const int dv_group_end = std::min(value_dim, dv_group_start + dv_group_elems);

          const int qk_b_base = (b * seqlen * heads + h_idx) * head_dim;
          const int v_b_base = (b * seqlen * heads + h_idx) * value_dim;
          const int dec_b_base = b * seqlen * heads + h_idx;
          const int state_b_base = (b * heads + h_idx) * head_dim * value_dim;

          for (int t = 0; t < seqlen; ++t) {
            const float gate = 1.0f / (1.0f + sycl::native::exp(-decay_ptr[dec_b_base + t * heads]));
            const int qk_t_base = qk_b_base + t * heads * head_dim;
            const int v_t_base = v_b_base + t * heads * value_dim;

            // All work-items must execute all barriers below in convergent control flow.
            // Iterate with a shared dv_base, and mask inactive lanes for math/store only.
            for (int dv_base = dv_group_start; dv_base < dv_group_end; dv_base += kWgSize * kVecWidth) {
              const int dv_start = dv_base + lid * kVecWidth;
              const bool active = dv_start < dv_group_end;
              const int dv_count = active ? ((dv_start + kVecWidth <= dv_group_end) ? kVecWidth : (dv_group_end - dv_start)) : 0;
              float out_acc[kVecWidth];
              float v_cache[kVecWidth];
              #pragma unroll
              for (int i = 0; i < kVecWidth; ++i) {
                out_acc[i] = 0.0f;
                v_cache[i] = 0.0f;
              }
              #pragma unroll
              for (int i = 0; i < dv_count; ++i) {
                const int dv = dv_start + i;
                // v[t, h, dv] is invariant across d; load once and reuse.
                v_cache[i] = static_cast<float>(v_ptr[v_t_base + dv]);
              }

              const int num_d_tiles = (head_dim + kDTile - 1) / kDTile;

              // Preload first tile to buffer 0.
              {
                const int d0 = 0;
                const int d_tile = (d0 + kDTile <= head_dim) ? kDTile : (head_dim - d0);
                if (lid < d_tile) {
                  q_tile_acc[lid] = static_cast<float>(q_ptr[qk_t_base + d0 + lid]);
                  k_tile_acc[lid] = static_cast<float>(k_ptr[qk_t_base + d0 + lid]);
                }
                sycl::group_barrier(item.get_group());
              }

              for (int tile_idx = 0; tile_idx < num_d_tiles; ++tile_idx) {
                const int curr_buf = tile_idx & 1;
                const int next_buf = curr_buf ^ 1;
                const int d0 = tile_idx * kDTile;
                const int d_tile = (d0 + kDTile <= head_dim) ? kDTile : (head_dim - d0);

                // Stage next tile to the alternate buffer.
                if (tile_idx + 1 < num_d_tiles) {
                  const int nd0 = (tile_idx + 1) * kDTile;
                  const int nd_tile = (nd0 + kDTile <= head_dim) ? kDTile : (head_dim - nd0);
                  if (lid < nd_tile) {
                    const int off = next_buf * kDTile + lid;
                    q_tile_acc[off] = static_cast<float>(q_ptr[qk_t_base + nd0 + lid]);
                    k_tile_acc[off] = static_cast<float>(k_ptr[qk_t_base + nd0 + lid]);
                  }
                }

                const int curr_off = curr_buf * kDTile;
                if (active) {
                  for (int dt = 0; dt < d_tile; ++dt) {
                    const int d = d0 + dt;
                    const float q_val = q_tile_acc[curr_off + dt];
                    const float k_val = k_tile_acc[curr_off + dt];
                    #pragma unroll
                    for (int i = 0; i < dv_count; ++i) {
                      const int dv = dv_start + i;
                      const int state_idx = state_b_base + dv * head_dim + d;
                      const float prev = state_ptr[state_idx];
                      const float cur = sycl::fma(k_val, v_cache[i], gate * prev);
                      state_ptr[state_idx] = cur;
                      out_acc[i] = sycl::fma(q_val, cur, out_acc[i]);
                    }
                  }
                }

                // Ensure next tile is fully staged before consuming it in next loop.
                sycl::group_barrier(item.get_group());
              }

              if (active) {
                const int out_base = (b * seqlen * heads + t * heads + h_idx) * value_dim;
                #pragma unroll
                for (int i = 0; i < dv_count; ++i) {
                  out_ptr[out_base + dv_start + i] = static_cast<OutT>(out_acc[i]);
                }
              }
            }
          }
      }
    };
    deepklox::nd_launch<KdaFwdKernel<InT, OutT, GrfSize, Policy>>(
        q, sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kWgSize)),
        Kernel{total_groups, dv_groups, heads, dv_group_elems, value_dim,
               seqlen, head_dim, decay_ptr, v_ptr, q_ptr, k_ptr, state_ptr,
               out_ptr});
}

  template <typename IndexT, int GrfSize>
  void launch_kda_prefill_xe3_resident_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* q,
    const bfloat16_t* k,
    const bfloat16_t* v,
    const bfloat16_t* g,
    const float* beta,
    const float* a_log,
    const float* dt_bias,
    const IndexT* cu,
    const IndexT* state_indices,
    float* state,
    bfloat16_t* out,
    int batch,
    int heads,
    int state_rows,
    float scale,
    bool has_lower_bound,
    float lower_bound,
    bool need_sigmoid,
    bool use_qk_l2norm) {
    namespace syclex = sycl::ext::oneapi::experimental;
    namespace intelex = sycl::ext::intel::experimental;
    using WorkgroupShape = Shape<_1, _1, _128>;
    static constexpr int kHeadDim = 128;
    static constexpr int kWorkgroupSize =
      static_cast<int>(size<2>(WorkgroupShape{}));
    static_assert(kWorkgroupSize == kHeadDim);

    struct Kernel {
      int heads;
      const IndexT* state_indices;
      const IndexT* cu;
      int state_rows;
      bfloat16_t* out;
      float* state;
      const float* a_log;
      const bfloat16_t* q;
      const bfloat16_t* k;
      bool use_qk_l2norm;
      float scale;
      const bfloat16_t* g;
      const float* dt_bias;
      float lower_bound;
      bool has_lower_bound;
      const float* beta;
      bool need_sigmoid;
      const bfloat16_t* v;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
          syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(GrfSize),
          syclex::work_group_scratch_size(static_cast<size_t>(3 * kHeadDim) * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
        const int group = static_cast<int>(item.get_group_linear_id());
        const int value = static_cast<int>(item.get_local_linear_id());
        const int batch_index = group / heads;
        const int head = group % heads;
        const int64_t state_slot = state_indices[batch_index];
        const int64_t token_begin = cu[batch_index];
        const int64_t token_end = cu[batch_index + 1];

        if (state_slot < 0 || state_slot >= state_rows) {
        for (int64_t token = token_begin; token < token_end; ++token) {
          out[(token * heads + head) * kHeadDim + value] =
            bfloat16_t(0.0f);
        }
        return;
        }

        auto state_layout = make_layout(
          make_shape(_128{}, _128{}), make_stride(_1{}, _128{}));
        const int64_t state_base =
          (state_slot * static_cast<int64_t>(heads) + head) *
          kHeadDim * kHeadDim;
        float state_column[kHeadDim];
        CUTE_UNROLL
        for (int key = 0; key < kHeadDim; ++key) {
        state_column[key] =
          state[state_base + state_layout(key, value)];
        }

        float* q_shared = deepklox::scratch_ptr<float>();
        float* k_shared = q_shared + kHeadDim;
        float* decay_shared = k_shared + kHeadDim;
        const float gate_scale = sycl::native::exp(a_log[head]);

        for (int64_t token = token_begin; token < token_end; ++token) {
        const int64_t vector_base =
          (token * static_cast<int64_t>(heads) + head) * kHeadDim;
        const float q_raw = static_cast<float>(q[vector_base + value]);
        const float k_raw = static_cast<float>(k[vector_base + value]);
        const float q_square_sum = sycl::reduce_over_group(
          item.get_group(), q_raw * q_raw, sycl::plus<float>{});
        const float k_square_sum = sycl::reduce_over_group(
          item.get_group(), k_raw * k_raw, sycl::plus<float>{});
        const float q_normalizer = use_qk_l2norm
          ? sycl::rsqrt(q_square_sum + 1.0e-6f) : 1.0f;
        const float k_normalizer = use_qk_l2norm
          ? sycl::rsqrt(k_square_sum + 1.0e-6f) : 1.0f;
        q_shared[value] = q_raw * q_normalizer * scale;
        k_shared[value] = k_raw * k_normalizer;
        const float gate_input =
          static_cast<float>(g[vector_base + value]) +
          dt_bias[head * kHeadDim + value];
        decay_shared[value] = sycl::native::exp(
          kda_factor_gate_log(
            gate_scale, gate_input, lower_bound, has_lower_bound));
        sycl::group_barrier(item.get_group());

        float prediction = 0.0f;
        CUTE_UNROLL
        for (int key = 0; key < kHeadDim; ++key) {
          state_column[key] *= decay_shared[key];
          prediction = sycl::fma(
            state_column[key], k_shared[key], prediction);
        }
        const float beta_raw = beta[token * heads + head];
        const float beta_value =
          need_sigmoid ? kda_factor_sigmoid(beta_raw) : beta_raw;
        const float residual = beta_value *
          (static_cast<float>(v[vector_base + value]) - prediction);
        float output = 0.0f;
        CUTE_UNROLL
        for (int key = 0; key < kHeadDim; ++key) {
          state_column[key] = sycl::fma(
            k_shared[key], residual, state_column[key]);
          output = sycl::fma(
            state_column[key], q_shared[key], output);
        }
        out[vector_base + value] = bfloat16_t(output);
        sycl::group_barrier(item.get_group());
        }

        CUTE_UNROLL
        for (int key = 0; key < kHeadDim; ++key) {
        state[state_base + state_layout(key, value)] = state_column[key];
        }
      }
    };
    deepklox::nd_launch<
      KdaPrefillXe3Resident128Kernel<IndexT, GrfSize>>(
      queue,
      sycl::nd_range<1>(
        sycl::range<1>(
          static_cast<size_t>(batch) * heads * kWorkgroupSize),
        sycl::range<1>(kWorkgroupSize)),
      Kernel{heads, state_indices, cu, state_rows, out, state, a_log, q, k,
             use_qk_l2norm, scale, g, dt_bias, lower_bound, has_lower_bound,
             beta, need_sigmoid, v});
  }

template <typename IndexT, int GrfSize>
void launch_kda_prefill_chunk_factor_128_kernel(
    sycl::queue& queue,
    const sycl::ext::oneapi::bfloat16* q,
    const sycl::ext::oneapi::bfloat16* k,
    const sycl::ext::oneapi::bfloat16* g,
    const float* beta,
    const float* a_log,
    const float* dt_bias,
    const IndexT* cu,
    const int32_t* tile_offsets,
    bfloat16_t* q_decayed,
    bfloat16_t* k_decayed,
    bfloat16_t* k_inverse,
    bfloat16_t* k_restored,
    float* g_total,
    float* beta_chunk,
    uint8_t* valid_tiles,
    int tokens,
    int batch,
    int heads,
    float scale,
    bool has_lower_bound,
    float lower_bound,
    bool need_sigmoid,
    bool use_qk_l2norm) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  const int tile_capacity = ceil_div(tokens, 16) + batch;
  const bool block_load_g =
      std::getenv("DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD") == nullptr ||
      env_flag_on("DEEPKLOX_KDA_XE3_FACTOR_G_BLOCK_LOAD");
  const bool specialize_full_chunk =
      env_flag_on("DEEPKLOX_KDA_XE3_FACTOR_FULL_CHUNK_SCAN");

    struct Kernel {
      const int32_t* tile_offsets;
      int batch;
      const IndexT* cu;
      int tile_capacity;
      uint8_t* valid_tiles;
      const float* a_log;
      bool use_qk_l2norm;
      int heads;
      const sycl::ext::oneapi::bfloat16* q;
      const sycl::ext::oneapi::bfloat16* k;
      float* beta_chunk;
      bool need_sigmoid;
      const float* beta;
      const sycl::ext::oneapi::bfloat16* g;
      const float* dt_bias;
      float lower_bound;
      bool has_lower_bound;
      float scale;
      bfloat16_t* q_decayed;
      bfloat16_t* k_decayed;
      bfloat16_t* k_inverse;
      bfloat16_t* k_restored;
      float* g_total;
      bool block_load_g;
      bool specialize_full_chunk;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(
                (16 + 16 + 1) * sizeof(float) + 2 * sizeof(int32_t))};
      }

      void operator()(sycl::nd_item<1> item) const {
          float* q_inv_norm = deepklox::scratch_ptr<float>();
          float* k_inv_norm = q_inv_norm + 16;
          float* gate_scale = k_inv_norm + 16;
          int32_t* tile_info = reinterpret_cast<int32_t*>(gate_scale + 1);
          constexpr int kChunk = 16;
          constexpr int kHeadDim = 128;
          constexpr int kSubgroupSize = 16;
          constexpr int kWorkgroupSize = DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE;
          constexpr int kChannelTiles = kHeadDim / kSubgroupSize;
          constexpr int kSubgroups = kWorkgroupSize / kSubgroupSize;
          constexpr int kChannelPasses = kChannelTiles / kSubgroups;
          constexpr int kRowsPerSubgroup = kChunk / kSubgroups;
          static_assert(kChannelTiles % kSubgroups == 0);
          constexpr float kLog2E = 1.4426950408889634f;
          const int group = static_cast<int>(item.get_group_linear_id());
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int tile_index = group / heads;
          const int head = group % heads;
          const int subgroup_index = lid / kSubgroupSize;
          const int lane = lid % kSubgroupSize;

          if (lid == 0) {
            if (tile_index >= tile_offsets[batch]) {
              tile_info[0] = -1;
              tile_info[1] = 0;
            } else {
              int low = 0;
              int high = batch - 1;
              while (low < high) {
                const int mid = low + (high - low + 1) / 2;
                if (tile_offsets[mid] <= tile_index) {
                  low = mid;
                } else {
                  high = mid - 1;
                }
              }
              tile_info[0] = low;
              tile_info[1] = tile_offsets[low];
            }
          }
          sycl::group_barrier(item.get_group());
          const int batch_index = tile_info[0];
          if (batch_index < 0) {
            return;
          }
          const int tiles_before = tile_info[1];
          const int local_tile = tile_index - tiles_before;

          const int64_t sequence_start = cu[batch_index];
          const int64_t sequence_end = cu[batch_index + 1];
          const int64_t chunk_start = sequence_start + static_cast<int64_t>(local_tile) * kChunk;
          const int64_t workspace_base =
              (static_cast<int64_t>(head) * tile_capacity + tiles_before + local_tile) *
              kChunk * kHeadDim;
          const int64_t total_base =
              (static_cast<int64_t>(head) * tile_capacity + tiles_before + local_tile) *
              kHeadDim;

          if (lid == 0) {
            valid_tiles[head * tile_capacity + tiles_before + local_tile] = 1;
            gate_scale[0] = sycl::native::exp2(a_log[head] * kLog2E);
          }
          sycl::group_barrier(item.get_group());

          if (use_qk_l2norm) {
            #pragma unroll
            for (int row_round = 0; row_round < kRowsPerSubgroup; ++row_round) {
              const int row = subgroup_index + row_round * kSubgroups;
              const int64_t token = chunk_start + row;
              const bool valid = token < sequence_end;
              const int64_t input_base =
                  (token * static_cast<int64_t>(heads) + head) * kHeadDim;
              float q_sq = 0.0f;
              float k_sq = 0.0f;
              cutlass::AlignedArray<bfloat16_t, 8> q_values{};
              cutlass::AlignedArray<bfloat16_t, 8> k_values{};
              if (valid) {
                q_values = *reinterpret_cast<
                    const cutlass::AlignedArray<bfloat16_t, 8>*>(
                    q + input_base + static_cast<int64_t>(lane * 8));
                k_values = *reinterpret_cast<
                    const cutlass::AlignedArray<bfloat16_t, 8>*>(
                    k + input_base + static_cast<int64_t>(lane * 8));
              }
              #pragma unroll
              for (int e = 0; e < 8; ++e) {
                const int d = lane * 8 + e;
                const bfloat16_t q_element = q_values[e];
                const bfloat16_t k_element = k_values[e];
                const float q_value = static_cast<float>(q_element);
                const float k_value = static_cast<float>(k_element);
                q_sq = sycl::fma(q_value, q_value, q_sq);
                k_sq = sycl::fma(k_value, k_value, k_sq);
              }
              q_sq = sycl::reduce_over_group(item.get_sub_group(), q_sq, sycl::plus<float>{});
              k_sq = sycl::reduce_over_group(item.get_sub_group(), k_sq, sycl::plus<float>{});
              if (lane == 0) {
                q_inv_norm[row] = sycl::rsqrt(sycl::fmax(q_sq, 1e-12f));
                k_inv_norm[row] = sycl::rsqrt(sycl::fmax(k_sq, 1e-12f));
              }
            }
          }
          sycl::group_barrier(item.get_group());
          const auto subgroup = item.get_sub_group();
          const float q_inv_norm_lane =
              use_qk_l2norm ? q_inv_norm[lane] : 1.0f;
          const float k_inv_norm_lane =
              use_qk_l2norm ? k_inv_norm[lane] : 1.0f;

          if (subgroup_index == 0) {
            const int r = lane;
            const int64_t token = chunk_start + r;
            const bool valid = token < sequence_end;
            beta_chunk[(static_cast<int64_t>(head) * tile_capacity + tiles_before + local_tile) *
                           kChunk + r] =
              valid ? (need_sigmoid
                  ? sycl::native::recip(1.0f + sycl::native::exp2(
                        -beta[token * static_cast<int64_t>(heads) + head] * kLog2E))
                  : beta[token * static_cast<int64_t>(heads) + head]) : 0.0f;
          }

#if DEEPKLOX_KDA_FACTOR_TOKEN_MAJOR_SCAN == 1
          #pragma unroll
          for (int channel_pass = 0; channel_pass < kChannelPasses;
               ++channel_pass) {
            const int channel_tile =
                subgroup_index + channel_pass * kSubgroups;
            #pragma unroll
            for (int channel_offset = 0; channel_offset < kSubgroupSize;
                 ++channel_offset) {
              const int d = channel_tile * kSubgroupSize + channel_offset;
              const int r = lane;
              const int64_t token = chunk_start + r;
              const bool valid = token < sequence_end;
              const int64_t input_base =
                  (token * static_cast<int64_t>(heads) + head) * kHeadDim;
              const float x = valid
                  ? static_cast<float>(g[input_base + d]) +
                      dt_bias[head * kHeadDim + d]
                  : 0.0f;
              const float gate_log = valid
                  ? kda_factor_gate_log(
                        gate_scale[0], x, lower_bound, has_lower_bound)
                  : 0.0f;
              const float prefix_log = sycl::inclusive_scan_over_group(
                  subgroup, gate_log, sycl::plus<float>{});
              const float total_log =
                  sycl::group_broadcast(subgroup, prefix_log, kChunk - 1);
              const float decay = sycl::native::exp2(prefix_log * kLog2E);
              const float total_decay =
                  sycl::native::exp2(total_log * kLog2E);
                const float q_raw =
                  valid ? static_cast<float>(q[input_base + d]) : 0.0f;
                const float k_raw =
                  valid ? static_cast<float>(k[input_base + d]) : 0.0f;
              const float q_value = q_raw * scale * q_inv_norm_lane;
              const float k_value = k_raw * k_inv_norm_lane;
              const float k_inverse_value =
                  k_value * sycl::native::recip(decay);
              const int64_t output_index =
                  workspace_base + static_cast<int64_t>(r) * kHeadDim + d;
              q_decayed[output_index] = bfloat16_t(q_value * decay);
              k_decayed[output_index] = bfloat16_t(k_value * decay);
              k_inverse[output_index] = bfloat16_t(k_inverse_value);
                k_restored[output_index] = bfloat16_t(
                  k_inverse_value * total_decay);
              if (lane == kChunk - 1) {
                g_total[total_base + d] = total_decay;
              }
            }
          }
#else
          #pragma unroll
          for (int channel_pass = 0; channel_pass < kChannelPasses;
               ++channel_pass) {
              const int channel_tile =
                  subgroup_index + channel_pass * kSubgroups;
              const int d = channel_tile * 16 + lane;
              const float a = gate_scale[0];
              const float dt = dt_bias[head * kHeadDim + d];
              const bool full_chunk = chunk_start + kChunk <= sequence_end;
              alignas(16) bfloat16_t g_input_values[2][8]{};
              if (full_chunk && block_load_g) {
                using FactorLoad = XE_2D_U16x8x16_LD_N;
                constexpr int kInputWidthBytes =
                    kHeadDim * sizeof(bfloat16_t);
                const int input_pitch_bytes =
                    static_cast<int>(static_cast<size_t>(heads) * kHeadDim * sizeof(bfloat16_t));
                const int64_t chunk_input_base =
                    (chunk_start * static_cast<int64_t>(heads) + head) *
                    kHeadDim;
                FactorLoad::copy(g + chunk_input_base, kInputWidthBytes,
                    kChunk, input_pitch_bytes,
                    intel::coord_t{channel_tile * 16, 0},
                    g_input_values[0]);
                FactorLoad::copy(g + chunk_input_base, kInputWidthBytes,
                    kChunk, input_pitch_bytes,
                    intel::coord_t{channel_tile * 16, 8},
                    g_input_values[1]);
              }
              float gate_logs[kChunk];
              float total_log = 0.0f;
              if (full_chunk && specialize_full_chunk) {
                #pragma unroll
                for (int r = 0; r < kChunk; ++r) {
                  const int64_t token = chunk_start + r;
                  const int64_t input_base =
                      (token * static_cast<int64_t>(heads) + head) *
                      kHeadDim;
                  const float g_value =
                      block_load_g
                          ? static_cast<float>(g_input_values[r / 8][r % 8])
                          : static_cast<float>(g[input_base + d]);
                  const float x = g_value + dt;
                    const float gate_log =
                        kda_factor_gate_log(
                          a, x, lower_bound, has_lower_bound);
                  gate_logs[r] = gate_log;
                  total_log += gate_log;
                }
              } else {
                #pragma unroll
                for (int r = 0; r < kChunk; ++r) {
                  const int64_t token = chunk_start + r;
                  const bool valid = token < sequence_end;
                  const int64_t input_base =
                      (token * static_cast<int64_t>(heads) + head) *
                      kHeadDim;
                  const float g_value =
                      full_chunk && block_load_g
                          ? static_cast<float>(g_input_values[r / 8][r % 8])
                          : (valid ? static_cast<float>(g[input_base + d]) : 0.0f);
                  const float x = valid
                      ? g_value + dt
                      : 0.0f;
                    const float gate_log =
                        kda_factor_gate_log(
                          a, x, lower_bound, has_lower_bound);
                  gate_logs[r] = valid ? gate_log : 0.0f;
                  total_log += gate_logs[r];
                }
              }
              float prefix = 0.0f;
              const float total_decay =
                  sycl::native::exp2(total_log * kLog2E);
              g_total[total_base + d] = total_decay;
              using FactorStore = XE_2D_U16x8x16_ST_N;
              constexpr int kWidthBytes = kHeadDim * sizeof(bfloat16_t);
              constexpr int kHeight = kChunk;
              constexpr int kPitchBytes = kWidthBytes;
              #pragma unroll
              for (int half = 0; half < 2; ++half) {
                alignas(16) bfloat16_t qd_values[8];
                alignas(16) bfloat16_t kd_values[8];
                alignas(16) bfloat16_t ki_values[8];
                alignas(16) bfloat16_t kr_values[8];
                alignas(16) bfloat16_t q_input_values[8]{};
                alignas(16) bfloat16_t k_input_values[8]{};
                if (full_chunk) {
                  using FactorLoad = XE_2D_U16x8x16_LD_N;
                  constexpr int kInputWidthBytes =
                      kHeadDim * sizeof(bfloat16_t);
                  const int input_pitch_bytes =
                      static_cast<int>(static_cast<size_t>(heads) * kHeadDim * sizeof(bfloat16_t));
                  const intel::coord_t load_coord{
                      channel_tile * 16, half * 8};
                  const int64_t chunk_input_base =
                      (chunk_start * static_cast<int64_t>(heads) + head) *
                      kHeadDim;
                  FactorLoad::copy(q + chunk_input_base, kInputWidthBytes,
                      kChunk, input_pitch_bytes, load_coord, q_input_values);
                  FactorLoad::copy(k + chunk_input_base, kInputWidthBytes,
                      kChunk, input_pitch_bytes, load_coord, k_input_values);
                }
                #pragma unroll
                for (int row_offset = 0; row_offset < 8; ++row_offset) {
                  const int r = half * 8 + row_offset;
                  const int64_t token = chunk_start + r;
                  const bool valid = token < sequence_end;
                  const int64_t input_base =
                      (token * static_cast<int64_t>(heads) + head) * kHeadDim;
                      prefix += gate_logs[r];
                      const float decay = r == kChunk - 1
                        ? total_decay
                        : sycl::native::exp2(prefix * kLog2E);
                  const float q_scale = use_qk_l2norm
                      ? sycl::group_broadcast(subgroup, q_inv_norm_lane, r)
                      : 1.0f;
                  const float k_scale = use_qk_l2norm
                      ? sycl::group_broadcast(subgroup, k_inv_norm_lane, r)
                      : 1.0f;
                    const float q_raw = full_chunk
                        ? static_cast<float>(q_input_values[row_offset])
                        : (valid ? static_cast<float>(q[input_base + d]) : 0.0f);
                    const float k_raw = full_chunk
                        ? static_cast<float>(k_input_values[row_offset])
                        : (valid ? static_cast<float>(k[input_base + d]) : 0.0f);
                  const float q_value = q_raw * scale * q_scale;
                  const float k_value = k_raw * k_scale;
                  const float k_inverse_value =
                      k_value * sycl::native::recip(decay);
                  qd_values[row_offset] = bfloat16_t(q_value * decay);
                  kd_values[row_offset] = bfloat16_t(k_value * decay);
                  ki_values[row_offset] = bfloat16_t(k_inverse_value);
                  kr_values[row_offset] = bfloat16_t(
                      k_inverse_value * total_decay);
                }
                const intel::coord_t store_coord{
                    channel_tile * 16, half * 8};
                FactorStore::copy(q_decayed + workspace_base, kWidthBytes,
                    kHeight, kPitchBytes, store_coord, qd_values);
                FactorStore::copy(k_decayed + workspace_base, kWidthBytes,
                    kHeight, kPitchBytes, store_coord, kd_values);
                FactorStore::copy(k_inverse + workspace_base, kWidthBytes,
                    kHeight, kPitchBytes, store_coord, ki_values);
                FactorStore::copy(k_restored + workspace_base, kWidthBytes,
                    kHeight, kPitchBytes, store_coord, kr_values);
              }
          }
#endif
      }
    };
    deepklox::nd_launch<KdaPrefillChunkFactor128Kernel<IndexT, GrfSize>>(
        queue,
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(tile_capacity) * heads *
                           DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE),
            sycl::range<1>(DEEPKLOX_KDA_FACTOR_WORKGROUP_SIZE)),
        Kernel{tile_offsets, batch, cu, tile_capacity, valid_tiles, a_log,
               use_qk_l2norm, heads, q, k, beta_chunk, need_sigmoid, beta, g,
               dt_bias, lower_bound, has_lower_bound, scale, q_decayed,
               k_decayed, k_inverse, k_restored, g_total, block_load_g,
               specialize_full_chunk});
}

template <class ATensor, class BTensor, class CTensor, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm(
    ATensor const& a,
    BTensor const& b,
    CTensor& c,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor c_c = make_identity_tensor(c.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  Tensor g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto copy_a = make_block_2d_copy_A(mma, a);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto copy_c = make_block_2d_copy_D(mma, c);
  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto thr_copy_c = copy_c.get_slice(lane);
  auto thr_prefetch_a = prefetch_a.get_slice(lane);
  auto thr_prefetch_b = prefetch_b.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto p_ag_a = thr_prefetch_a.partition_S(g_a);
  auto p_bg_b = thr_prefetch_b.partition_S(g_b);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  auto t_cr_c = thr_copy_c.partition_sg_fragment_S(g_c);
  auto t_cg_c = thr_copy_c.partition_D(g_c);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = 3;
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a, p_ag_a(_, _, _, k_tile));
    prefetch(prefetch_b, p_bg_b(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a, t_ag_a(_, _, _, k_tile), t_ar_a);
    copy(copy_b, t_bg_b(_, _, _, k_tile), t_br_b);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a, p_ag_a(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_b, p_bg_b(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_ar_a, t_cr_a);
    reorder(t_br_b, t_cr_b);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c);
    barrier_wait(barrier_scope);
  }
  reorder(t_sr_c, t_cr_c);
  copy(copy_c, t_cr_c, t_cg_c);
}

template <int KTiles, class ATensor, class TiledMMA>
CUTE_DEVICE void kda_prefetch_a_tiles(
    ATensor const& a,
    TiledMMA const& mma,
    int lane) {
  Tensor coordinates = make_identity_tensor(a.shape());
  Tensor tiled_coordinates = local_tile(
      coordinates, select<0, 2>(mma.tile_mnk()), make_coord(0, _));
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto thread_prefetch = prefetch_a.get_slice(lane);
  auto partition = thread_prefetch.partition_S(tiled_coordinates);
  CUTE_UNROLL
  for (int tile = 0; tile < KTiles; ++tile) {
    prefetch(prefetch_a, partition(_, _, _, tile));
  }
}

template <int KTiles, int Pipelines, int Offset, class ATensor, class TiledMMA>
CUTE_DEVICE void kda_prefetch_a_tiles_striped(
    ATensor const& a,
    TiledMMA const& mma,
    int lane,
    int pipeline) {
  Tensor coordinates = make_identity_tensor(a.shape());
  Tensor tiled_coordinates = local_tile(
      coordinates, select<0, 2>(mma.tile_mnk()), make_coord(0, _));
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto thread_prefetch = prefetch_a.get_slice(lane);
  auto partition = thread_prefetch.partition_S(tiled_coordinates);
  CUTE_UNROLL
  for (int tile = 0; tile < KTiles; ++tile) {
    if (pipeline == (tile + Offset) % Pipelines) {
      prefetch(prefetch_a, partition(_, _, _, tile));
    }
  }
}

// Computes a1 * b^T and a2 * b^T while loading each B tile only once.
// K2 uses this for K_d S^T and Q_d S^T, which share the same state stripe.
template <class A1Tensor, class A2Tensor, class BTensor, class C1Tensor,
          class C2Tensor, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_fused_2a(
    A1Tensor const& a1,
    A2Tensor const& a2,
    BTensor const& b,
    C1Tensor& c1,
    C2Tensor& c2,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a1 = make_identity_tensor(a1.shape());
  Tensor c_a2 = make_identity_tensor(a2.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor c_c1 = make_identity_tensor(c1.shape());
  Tensor c_c2 = make_identity_tensor(c2.shape());
  Tensor g_a1 = local_tile(c_a1, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_a2 = local_tile(c_a2, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  Tensor g_c1 = local_tile(c_c1, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  Tensor g_c2 = local_tile(c_c2, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto copy_a1 = make_block_2d_copy_A(mma, a1);
  auto copy_a2 = make_block_2d_copy_A(mma, a2);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto copy_c1 = make_block_2d_copy_D(mma, c1);
  auto copy_c2 = make_block_2d_copy_D(mma, c2);
  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a1 = copy_a1.get_slice(lane);
  auto thr_copy_a2 = copy_a2.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto thr_copy_c1 = copy_c1.get_slice(lane);
  auto thr_copy_c2 = copy_c2.get_slice(lane);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(lane);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(lane);
  auto thr_prefetch_b = prefetch_b.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a1(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a1 = thr_copy_a1.partition_sg_fragment_D(g_a1(_, _, 0));
  auto t_ar_a2 = thr_copy_a2.partition_sg_fragment_D(g_a2(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a1 = thr_copy_a1.partition_S(g_a1);
  auto t_ag_a2 = thr_copy_a2.partition_S(g_a2);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto p_ag_a1 = thr_prefetch_a1.partition_S(g_a1);
  auto p_ag_a2 = thr_prefetch_a2.partition_S(g_a2);
  auto p_bg_b = thr_prefetch_b.partition_S(g_b);
  auto t_sr_c1 = thr_mma.partition_sg_fragment_C(g_c1);
  auto t_sr_c2 = thr_mma.partition_sg_fragment_C(g_c2);
  auto t_cr_c1 = thr_copy_c1.partition_sg_fragment_S(g_c1);
  auto t_cr_c2 = thr_copy_c2.partition_sg_fragment_S(g_c2);
  auto t_cg_c1 = thr_copy_c1.partition_D(g_c1);
  auto t_cg_c2 = thr_copy_c2.partition_D(g_c2);
  clear(t_sr_c1);
  clear(t_sr_c2);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = 3;
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile));
    prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile));
    prefetch(prefetch_b, p_bg_b(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a1, t_ag_a1(_, _, _, k_tile), t_ar_a1);
    copy(copy_a2, t_ag_a2(_, _, _, k_tile), t_ar_a2);
    copy(copy_b, t_bg_b(_, _, _, k_tile), t_br_b);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_b, p_bg_b(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_br_b, t_cr_b);
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c1);
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c2);
    barrier_wait(barrier_scope);
  }
  reorder(t_sr_c1, t_cr_c1);
  reorder(t_sr_c2, t_cr_c2);
  copy(copy_c1, t_cr_c1, t_cg_c1);
  copy(copy_c2, t_cr_c2, t_cg_c2);
}

namespace mma_helpers {

template <class SlmTensor>
CUTE_HOST_DEVICE auto make_packed_slm_store(
    SlmTensor const&) {
  using Element = typename SlmTensor::value_type;
  using Storage = typename uint_bit<sizeof_bits_v<Element>>::type;
  constexpr int kPacketBytes = 16;
  static_assert(kPacketBytes % sizeof(Storage) == 0);
  constexpr int kPacketElements = kPacketBytes / sizeof(Storage);
  using Packet = cutlass::AlignedArray<
      Storage, kPacketElements>;
  using CopyAtom = Copy_Atom<
      Copy_Traits<XE_1D_STSM<Packet, Packet>>, Element>;
  auto thread_layout = make_layout(make_shape(_16{}, _1{}));
  auto value_layout = make_layout(
    make_shape(_1{}, Int<kPacketElements>{}),
    make_stride(Int<kPacketElements>{}, _1{}));
  return make_tiled_copy(CopyAtom{}, thread_layout, value_layout);
}

template <class SGCTensor, class SlmTensor, class TiledMMA>
CUTE_DEVICE void store_accumulator_to_slm_packed(
    SGCTensor const& accumulator,
    SlmTensor& destination,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int lane = static_cast<int>(item.get_sub_group().get_local_linear_id());
  auto tile_shape = select<0, 1>(mma.tile_mnk());
  static_assert(size<0>(decltype(tile_shape){}) == _16{});
  static_assert(size<1>(decltype(tile_shape){}) == _16{});
  auto tile_layout = make_layout(
    tile_shape, make_stride(get<1>(tile_shape), _1{}));
  auto destination_view = make_tensor(destination.data(), tile_layout);
  Tensor destination_identity = make_identity_tensor(tile_shape);
  auto slm_store = make_packed_slm_store(destination_view);
  auto thread_store = slm_store.get_slice(lane);
  auto store_fragment =
    thread_store.partition_sg_fragment_S(destination_identity);
  auto source = thread_store.retile_S(store_fragment.tensor());
  auto target = thread_store.partition_D(destination_view);
  reorder(accumulator, store_fragment);
  copy(slm_store, source, target);
}

} // namespace mma_helpers

template <class A1Tensor, class A2Tensor, class BTensor, class BSlmTensor,
          class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_gram_b_slm_sequential(
    A1Tensor const& a1,
    A2Tensor const& a2,
    BTensor const& b,
    BSlmTensor const& b_slm,
    float* lower_slm,
    float* qk_slm,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a1 = make_identity_tensor(a1.shape());
  Tensor c_a2 = make_identity_tensor(a2.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor c_c = make_identity_tensor(make_shape(_16{}, _16{}));
  Tensor g_a1 = local_tile(c_a1, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_a2 = local_tile(c_a2, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
    Tensor g_c = local_tile(
      c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto copy_a1 = make_block_2d_copy_A(mma, a1);
  auto copy_a2 = make_block_2d_copy_A(mma, a2);
  auto copy_b_g2r = make_coop_block_2d_copy_B(mma, b);
  auto b_slm_copies = make_B_slm_copies(mma, copy_b_g2r);
  auto copy_b_r2s = get<0>(b_slm_copies);
  auto copy_b_s2r = get<1>(b_slm_copies);
  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);

  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a1 = copy_a1.get_slice(lane);
  auto thr_copy_a2 = copy_a2.get_slice(lane);
  auto thr_copy_b_g2r = copy_b_g2r.get_slice(lane);
  auto thr_copy_b_r2s = copy_b_r2s.get_slice(lane);
  auto thr_copy_b_s2r = copy_b_s2r.get_slice(lane);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(lane);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(lane);

  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a1(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  auto matrix_layout =
      make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{}));
  auto lower_tensor = make_tensor(make_smem_ptr(lower_slm), matrix_layout);
  auto qk_tensor = make_tensor(make_smem_ptr(qk_slm), matrix_layout);
  auto t_ar_a1 = thr_copy_a1.partition_sg_fragment_D(g_a1(_, _, 0));
  auto t_ar_a2 = thr_copy_a2.partition_sg_fragment_D(g_a2(_, _, 0));
  auto t_ag_a1 = thr_copy_a1.partition_S(g_a1);
  auto t_ag_a2 = thr_copy_a2.partition_S(g_a2);
  auto p_ag_a1 = thr_prefetch_a1.partition_S(g_a1);
  auto p_ag_a2 = thr_prefetch_a2.partition_S(g_a2);

  auto t_br_b_in = thr_copy_b_g2r.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_bg_b = thr_copy_b_g2r.partition_S(g_b);
  auto t_br_b_slm = thr_copy_b_r2s.partition_sg_fragment_S(g_b(_, _, 0));
  auto t_br_b_out = thr_copy_b_r2s.retile_S(t_br_b_slm);
  auto t_bs_b_out = thr_copy_b_r2s.partition_D(b_slm);
  auto t_bs_b_in = thr_copy_b_s2r.partition_S(b_slm);
  auto t_cr_b_in = thr_copy_b_s2r.retile_D(t_cr_b);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = DEEPKLOX_KDA_GRAM_PREFETCH_DISTANCE;

  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    copy(copy_b_g2r, t_bg_b(_, _, _, k_tile), t_br_b_in);
    reorder(t_br_b_in, t_br_b_slm);
    copy(copy_b_r2s, t_br_b_out, t_bs_b_out(_, _, _, k_tile));
  }
  barrier_arrive(barrier_scope);
  barrier_wait(barrier_scope);

  clear(t_sr_c);
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a1, t_ag_a1(_, _, _, k_tile), t_ar_a1);
    copy(copy_b_s2r, t_bs_b_in(_, _, _, k_tile), t_cr_b_in);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c);
    barrier_wait(barrier_scope);
  }
  mma_helpers::store_accumulator_to_slm_packed(t_sr_c, lower_tensor, mma);

  clear(t_sr_c);
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a2, t_ag_a2(_, _, _, k_tile), t_ar_a2);
    copy(copy_b_s2r, t_bs_b_in(_, _, _, k_tile), t_cr_b_in);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c);
    barrier_wait(barrier_scope);
  }
  mma_helpers::store_accumulator_to_slm_packed(t_sr_c, qk_tensor, mma);
}

template <class A1Tensor, class A2Tensor, class BTensor, class C1Accumulator,
          class C2Accumulator, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_fused_2a_keep_c1(
    A1Tensor const& a1,
    A2Tensor const& a2,
    BTensor const& b,
  C1Accumulator& c1_accumulator,
    C2Accumulator& c2_accumulator,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a1 = make_identity_tensor(a1.shape());
  Tensor c_a2 = make_identity_tensor(a2.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor g_a1 = local_tile(c_a1, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_a2 = local_tile(c_a2, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));

  auto copy_a1 = make_block_2d_copy_A(mma, a1);
  auto copy_a2 = make_block_2d_copy_A(mma, a2);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a1 = copy_a1.get_slice(lane);
  auto thr_copy_a2 = copy_a2.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(lane);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(lane);
  auto thr_prefetch_b = prefetch_b.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a1(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a1 = thr_copy_a1.partition_sg_fragment_D(g_a1(_, _, 0));
  auto t_ar_a2 = thr_copy_a2.partition_sg_fragment_D(g_a2(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a1 = thr_copy_a1.partition_S(g_a1);
  auto t_ag_a2 = thr_copy_a2.partition_S(g_a2);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto p_ag_a1 = thr_prefetch_a1.partition_S(g_a1);
  auto p_ag_a2 = thr_prefetch_a2.partition_S(g_a2);
  auto p_bg_b = thr_prefetch_b.partition_S(g_b);
  clear(c1_accumulator);
  clear(c2_accumulator);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = 3;
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile));
    prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile));
    prefetch(prefetch_b, p_bg_b(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a1, t_ag_a1(_, _, _, k_tile), t_ar_a1);
    copy(copy_a2, t_ag_a2(_, _, _, k_tile), t_ar_a2);
    copy(copy_b, t_bg_b(_, _, _, k_tile), t_br_b);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_b, p_bg_b(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_br_b, t_cr_b);
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c1_accumulator);
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c2_accumulator);
    barrier_wait(barrier_scope);
  }
}

template <class A1Tensor, class A2Tensor, class C1Accumulator,
      class C2Accumulator, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_fused_2a_fp32_slm(
    A1Tensor const& a1,
    A2Tensor const& a2,
    const float* state_slm,
    C1Accumulator& c1_accumulator,
    C2Accumulator& c2_accumulator,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a1 = make_identity_tensor(a1.shape());
  Tensor c_a2 = make_identity_tensor(a2.shape());
  Tensor c_b = make_identity_tensor(make_shape(_16{}, _128{}));
  Tensor g_a1 = local_tile(c_a1, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_a2 = local_tile(c_a2, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));

  auto copy_a1 = make_block_2d_copy_A(mma, a1);
  auto copy_a2 = make_block_2d_copy_A(mma, a2);
  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a1 = copy_a1.get_slice(lane);
  auto thr_copy_a2 = copy_a2.get_slice(lane);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(lane);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a1(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a1 = thr_copy_a1.partition_sg_fragment_D(g_a1(_, _, 0));
  auto t_ar_a2 = thr_copy_a2.partition_sg_fragment_D(g_a2(_, _, 0));
  auto t_ag_a1 = thr_copy_a1.partition_S(g_a1);
  auto t_ag_a2 = thr_copy_a2.partition_S(g_a2);
  auto p_ag_a1 = thr_prefetch_a1.partition_S(g_a1);
  auto p_ag_a2 = thr_prefetch_a2.partition_S(g_a2);
  clear(c1_accumulator);
  clear(c2_accumulator);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = 3;
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile));
    prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a1, t_ag_a1(_, _, _, k_tile), t_ar_a1);
    copy(copy_a2, t_ag_a2(_, _, _, k_tile), t_ar_a2);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile + kPrefetchDistance));
    }
    CUTE_UNROLL
    for (int element = 0; element < cute::size(t_cr_b.tensor()); ++element) {
      auto coordinate = t_cr_b.tv_layout()(lane, element);
      const int column = static_cast<int>(get<0>(coordinate));
      const int key = k_tile * 32 + static_cast<int>(get<1>(coordinate));
      t_cr_b(element) = bfloat16_t(state_slm[column * 128 + key]);
    }
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c1_accumulator);
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c2_accumulator);
    CUTE_UNROLL
    for (int element = 0; element < cute::size(t_cr_b.tensor()); ++element) {
      auto coordinate = t_cr_b.tv_layout()(lane, element);
      const int column = static_cast<int>(get<0>(coordinate));
      const int key = k_tile * 32 + static_cast<int>(get<1>(coordinate));
      const float state_value = state_slm[column * 128 + key];
      const bfloat16_t high = bfloat16_t(state_value);
      t_cr_b(element) = bfloat16_t(state_value - static_cast<float>(high));
    }
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c1_accumulator);
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, c2_accumulator);
    barrier_wait(barrier_scope);
  }
}

template <class ATensor, class BSlmTensor, class BFragment, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_slm_to_b_fragment(
    ATensor const& a,
    BSlmTensor const& b_slm,
    BFragment& result_b,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_b = make_identity_tensor(make_shape(_16{}, _16{}));
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto copy_b_s2r = make_slm_copy(b_slm, t_cr_b);
  auto thr_copy_b_s2r = copy_b_s2r.get_slice(lane);
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_bs_b = thr_copy_b_s2r.partition_S(b_slm);
  auto t_cr_b_in = thr_copy_b_s2r.retile_D(t_cr_b);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_a(_, _, 0));
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  copy(copy_b_s2r, t_bs_b, t_cr_b_in);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, t_cr_b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, result_b);
}

template <class ATensor, class BFragment, class CSlmTensor, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_b_fragment_to_slm(
    ATensor const& a,
    BFragment const& b,
    CSlmTensor& c_slm,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_c = make_identity_tensor(c_slm.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  auto copy_c_r2s = make_slm_copy(t_sr_c, c_slm);
  auto thr_copy_c_r2s = copy_c_r2s.get_slice(lane);
  auto t_cr_c = thr_copy_c_r2s.partition_sg_fragment_S(g_c);
  auto t_cs_c = thr_copy_c_r2s.partition_D(c_slm);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, t_cr_c);
  copy(copy_c_r2s, t_cr_c, t_cs_c);
}

template <class A1Tensor, class A2Tensor, class StateTensor, class C1Tensor,
          class C2Tensor, class TiledMMA, class TiledCopy>
CUTE_DEVICE void kda_chunk_dpas_gemm_fused_2a_slm(
    A1Tensor const& a1,
    A2Tensor const& a2,
    StateTensor const& state_slm,
    C1Tensor& c1,
    C2Tensor& c2,
    TiledMMA const& mma,
    TiledCopy const& copy_b_slm,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a1 = make_identity_tensor(a1.shape());
  Tensor c_a2 = make_identity_tensor(a2.shape());
  Tensor c_b = make_identity_tensor(make_shape(_128{}, _32{}));
  Tensor c_c1 = make_identity_tensor(c1.shape());
  Tensor c_c2 = make_identity_tensor(c2.shape());
  Tensor g_a1 = local_tile(c_a1, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_a2 = local_tile(c_a2, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  Tensor g_c1 = local_tile(c_c1, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  Tensor g_c2 = local_tile(c_c2, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  auto copy_a1 = make_block_2d_copy_A(mma, a1);
  auto copy_a2 = make_block_2d_copy_A(mma, a2);
  auto copy_c1 = make_block_2d_copy_D(mma, c1);
  auto copy_c2 = make_block_2d_copy_D(mma, c2);
  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a1 = copy_a1.get_slice(lane);
  auto thr_copy_a2 = copy_a2.get_slice(lane);
  auto thr_copy_c1 = copy_c1.get_slice(lane);
  auto thr_copy_c2 = copy_c2.get_slice(lane);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(lane);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a1(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto thr_copy_b_slm = copy_b_slm.get_slice(lane);
  auto t_cr_b_in = thr_copy_b_slm.retile_D(t_cr_b);
  auto t_bs_b = thr_copy_b_slm.partition_S(state_slm);
  auto t_ar_a1 = thr_copy_a1.partition_sg_fragment_D(g_a1(_, _, 0));
  auto t_ar_a2 = thr_copy_a2.partition_sg_fragment_D(g_a2(_, _, 0));
  auto t_ag_a1 = thr_copy_a1.partition_S(g_a1);
  auto t_ag_a2 = thr_copy_a2.partition_S(g_a2);
  auto p_ag_a1 = thr_prefetch_a1.partition_S(g_a1);
  auto p_ag_a2 = thr_prefetch_a2.partition_S(g_a2);
  auto t_sr_c1 = thr_mma.partition_sg_fragment_C(g_c1);
  auto t_sr_c2 = thr_mma.partition_sg_fragment_C(g_c2);
  auto t_cr_c1 = thr_copy_c1.partition_sg_fragment_S(g_c1);
  auto t_cr_c2 = thr_copy_c2.partition_sg_fragment_S(g_c2);
  auto t_cg_c1 = thr_copy_c1.partition_D(g_c1);
  auto t_cg_c2 = thr_copy_c2.partition_D(g_c2);
  clear(t_sr_c1);
  clear(t_sr_c2);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  constexpr int kTiles = 4;
  constexpr int kPrefetchDistance = 3;
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kPrefetchDistance; ++k_tile) {
    prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile));
    prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile));
  }
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < kTiles; ++k_tile) {
    barrier_arrive(barrier_scope);
    copy(copy_a1, t_ag_a1(_, _, _, k_tile), t_ar_a1);
    copy(copy_a2, t_ag_a2(_, _, _, k_tile), t_ar_a2);
    copy(copy_b_slm, t_bs_b(_, _, _, k_tile), t_cr_b_in);
    if (k_tile + kPrefetchDistance < kTiles) {
      prefetch(prefetch_a1, p_ag_a1(_, _, _, k_tile + kPrefetchDistance));
      prefetch(prefetch_a2, p_ag_a2(_, _, _, k_tile + kPrefetchDistance));
    }
    reorder(t_ar_a1, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c1);
    reorder(t_ar_a2, t_cr_a);
    gemm(mma, t_cr_a, t_cr_b, t_sr_c2);
    barrier_wait(barrier_scope);
  }
  reorder(t_sr_c1, t_cr_c1);
  reorder(t_sr_c2, t_cr_c2);
  copy(copy_c1, t_cr_c1, t_cg_c1);
  copy(copy_c2, t_cr_c2, t_cg_c2);
}

template <class ATensor, class BTensor, class CTensor, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16(
    ATensor const& a,
    BTensor const& b,
    CTensor& c,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor c_c = make_identity_tensor(c.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  Tensor g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto copy_a = make_block_2d_copy_A(mma, a);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto copy_c = make_block_2d_copy_D(mma, c);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto thr_copy_c = copy_c.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  auto t_cr_c = thr_copy_c.partition_sg_fragment_S(g_c);
  auto t_cg_c = thr_copy_c.partition_D(g_c);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  copy(copy_b, t_bg_b(_, _, _, 0), t_br_b);
  reorder(t_ar_a, t_cr_a);
  reorder(t_br_b, t_cr_b);
  gemm(mma, t_cr_a, t_cr_b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, t_cr_c);
  copy(copy_c, t_cr_c, t_cg_c);
}

// Produces a DPAS result directly in a B fragment so dependent 16x16 products
// can reuse it without a global-memory round trip.
template <class ATensor, class BTensor, class BFragment, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_to_b_fragment(
    ATensor const& a,
    BTensor const& b,
    BFragment& result_b,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));

  auto copy_a = make_block_2d_copy_A(mma, a);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_a(_, _, 0));
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  copy(copy_b, t_bg_b(_, _, _, 0), t_br_b);
  reorder(t_ar_a, t_cr_a);
  reorder(t_br_b, t_cr_b);
  gemm(mma, t_cr_a, t_cr_b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, result_b);
}

template <class ATensor, class BFragment, class CTensor, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_b_fragment(
    ATensor const& a,
    BFragment const& b,
    CTensor& c,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_c = make_identity_tensor(c.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});

  auto copy_a = make_block_2d_copy_A(mma, a);
  auto copy_c = make_block_2d_copy_D(mma, c);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto thr_copy_c = copy_c.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  auto t_cr_c = thr_copy_c.partition_sg_fragment_S(g_c);
  auto t_cg_c = thr_copy_c.partition_D(g_c);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, t_cr_c);
  copy(copy_c, t_cr_c, t_cg_c);
}

template <class ATensor, class BFragment, class ResultBFragment,
          class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_b_to_b_fragment(
    ATensor const& a,
    BFragment const& b,
    ResultBFragment& result_b,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_c = make_identity_tensor(select<0, 1>(wg_tile));
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  Tensor g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, result_b);
}

template <class ATensor, class BFragment, class CAccumulator,
          class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_b_to_c_accumulator(
    ATensor const& a,
    BFragment const& b,
    CAccumulator& accumulator,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  clear(accumulator);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, b, accumulator);
  barrier_wait(barrier_scope);
}

template <class ATensor, class BFragment, class CAccumulator,
          class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_16_from_b_accumulate_c(
    ATensor const& a,
    BFragment const& b,
    CAccumulator& accumulator,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  reorder(t_ar_a, t_cr_a);
  gemm(mma, t_cr_a, b, accumulator);
  barrier_wait(barrier_scope);
}

template <class CFragment, class BFragment>
CUTE_DEVICE void kda_k2_reorder_c_to_b(
    CFragment const& source,
    BFragment& destination) {
  constexpr auto transpose = make_layout(
      make_shape(_16{}, _16{}), make_stride(_16{}, _1{}));
  static_assert([=] {
    for (int row = 0; row < 16; ++row) {
      for (int column = 0; column < 16; ++column) {
        if (transpose(make_coord(row, column)) != column + 16 * row) {
          return false;
        }
      }
    }
    return true;
  }());
  reorder(source.tensor(), destination,
          composition(transpose, source.tv_layout()),
          destination.tv_layout());
}

template <class CAccumulator, class TiledMMA>
CUTE_DEVICE void kda_k2_apply_state_update(
    CAccumulator const& delta_accumulator,
    TiledMMA const& mma,
    sycl::nd_item<1> item,
    int lane,
    int d_tile,
    int64_t public_state_base,
    int64_t total_base,
    const float* g_total,
    float* state,
    float* state_store_scratch) {
  constexpr int kChunk = 16;
  constexpr int kHeadDim = 128;
  auto thr_mma = mma.get_slice(lane);
  auto state_tile = make_tensor(
    make_gmem_ptr(state + public_state_base +
      static_cast<int64_t>(d_tile * kChunk)),
    make_layout(make_shape(_16{}, _16{}),
          make_stride(_1{}, _128{})));
  Tensor c_state = make_identity_tensor(make_shape(_16{}, _16{}));
  auto state_load = make_block_2d_copy_C(mma, state_tile);
  auto thread_state_load = state_load.get_slice(lane);
  auto state_load_source = thread_state_load.partition_S(c_state);
  auto state_load_fragment =
    thread_state_load.partition_sg_fragment_D(c_state);
  auto state_accumulator = thr_mma.partition_sg_fragment_C(c_state);
  copy(state_load, state_load_source, state_load_fragment);
  reorder(state_load_fragment, state_accumulator);
  CUTE_UNROLL
  for (int element = 0;
     element < cute::size(state_accumulator.tensor()); ++element) {
    auto coordinate = state_accumulator.tv_layout()(lane, element);
    const int d = d_tile * kChunk +
      static_cast<int>(get<0>(coordinate));
    const int column = static_cast<int>(get<1>(coordinate));
    state_accumulator(element) = sycl::fma(
      g_total[total_base + d], state_accumulator(element),
      delta_accumulator(element));
    state_store_scratch[column * kChunk + (d - d_tile * kChunk)] =
        state_accumulator(element);
  }
    sycl::group_barrier(item.get_group());
    alignas(16) float store_values[2][8];
    CUTE_UNROLL
    for (int row = 0; row < 8; ++row) {
      store_values[0][row] = state_store_scratch[row * kChunk + lane];
      store_values[1][row] = state_store_scratch[(row + 8) * kChunk + lane];
    }
    using StateStore = XE_2D_U32x8x16_ST_N;
    constexpr int kStateRowBytes = kHeadDim * sizeof(float);
    float* state_base = state + public_state_base;
    StateStore::copy(state_base, kStateRowBytes, kChunk, kStateRowBytes,
        intel::coord_t{d_tile * kChunk, 0}, store_values[0]);
    StateStore::copy(state_base, kStateRowBytes, kChunk, kStateRowBytes,
        intel::coord_t{d_tile * kChunk, 8}, store_values[1]);
    sycl::group_barrier(item.get_group());
#if DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS == 0
  sycl::group_barrier(item.get_group());
#endif
}

template <class CAccumulator>
CUTE_DEVICE void kda_k2_apply_resident_state_update(
    CAccumulator const& delta_accumulator,
    float* state_slm,
    int lane,
    int value_row_base,
    int d_tile,
    int64_t total_base,
    const float* g_total) {
  constexpr int kChunk = 16;
  CUTE_UNROLL
  for (int element = 0;
       element < cute::size(delta_accumulator.tensor()); ++element) {
    auto coordinate = delta_accumulator.tv_layout()(lane, element);
    const int d = d_tile * kChunk +
        static_cast<int>(get<0>(coordinate));
    const int value = value_row_base +
        static_cast<int>(get<1>(coordinate));
    const int state_index = value * 128 + d;
    state_slm[state_index] = sycl::fma(
        g_total[total_base + d], state_slm[state_index],
        delta_accumulator(element));
  }
}

// Produces a wide DPAS result in a B fragment. The result shape comes from b,
// allowing one head-owned workgroup to retain all eight value stripes.
template <class ATensor, class BTensor, class CTensor, class BFragment, class TiledMMA>
CUTE_DEVICE void kda_chunk_dpas_gemm_to_b_fragment(
    ATensor const& a,
    BTensor const& b,
  CTensor const& c,
    BFragment& result_b,
    TiledMMA const& mma,
    int lane) {
  auto wg_tile = mma.tile_mnk();
  Tensor c_a = make_identity_tensor(a.shape());
  Tensor c_b = make_identity_tensor(b.shape());
  Tensor c_c = make_identity_tensor(c.shape());
  auto g_a = local_tile(c_a, select<0, 2>(wg_tile), make_coord(0, _));
  auto g_b = local_tile(c_b, select<1, 2>(wg_tile), make_coord(0, _));
  auto g_c = local_tile(c_c, wg_tile, make_coord(0, 0, 0), Step<_1, _1, X>{});
  auto copy_a = make_block_2d_copy_A(mma, a);
  auto copy_b = make_block_2d_copy_B(mma, b);
  auto thr_mma = mma.get_slice(lane);
  auto thr_copy_a = copy_a.get_slice(lane);
  auto thr_copy_b = copy_b.get_slice(lane);
  auto t_cr_a = thr_mma.partition_sg_fragment_A(g_a(_, _, 0));
  auto t_cr_b = thr_mma.partition_sg_fragment_B(g_b(_, _, 0));
  auto t_ar_a = thr_copy_a.partition_sg_fragment_D(g_a(_, _, 0));
  auto t_br_b = thr_copy_b.partition_sg_fragment_D(g_b(_, _, 0));
  auto t_ag_a = thr_copy_a.partition_S(g_a);
  auto t_bg_b = thr_copy_b.partition_S(g_b);
  auto t_sr_c = thr_mma.partition_sg_fragment_C(g_c);
  clear(t_sr_c);

  constexpr SPIRVScope barrier_scope = ScopeWorkgroup;
  barrier_arrive(barrier_scope);
  copy(copy_a, t_ag_a(_, _, _, 0), t_ar_a);
  copy(copy_b, t_bg_b(_, _, _, 0), t_br_b);
  reorder(t_ar_a, t_cr_a);
  reorder(t_br_b, t_cr_b);
  gemm(mma, t_cr_a, t_cr_b, t_sr_c);
  barrier_wait(barrier_scope);
  reorder(t_sr_c, result_b);
}

template <typename IndexT, int GrfSize>
void launch_kda_prefill_chunk_k2_gdn_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* v,
  const IndexT* cu,
  const IndexT* state_indices,
    const bfloat16_t* q_decayed,
    const bfloat16_t* k_decayed,
    const bfloat16_t* k_restored,
    const float* g_total,
    const float* beta_chunk,
    const bfloat16_t* inverse,
    const bfloat16_t* mqk,
    float* state,
    bfloat16_t* out,
    float* u_scratch,
    float* out_scratch,
    float* delta_scratch,
    bfloat16_t* bf16_scratch,
    int batch,
    int heads,
    int state_rows,
    int tile_capacity) {
  using Element = bfloat16_t;
  using MMAOp = XE_DPAS_TT<8, float, Element>;
  using WideWGTile = Shape<_16, _128, _32>;
  using WideSGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
  using WideMMA = typename TiledMMAHelper<
      MMA_Atom<MMAOp>, Layout<WideWGTile>, WideSGLayout>::TiledMMA;
  using WideMMA16Op = XE_DPAS_TT<8, float, Element>;
  using WideWGTile16 = Shape<_16, _128, _16>;
  using WideMMA16 = typename TiledMMAHelper<
      MMA_Atom<WideMMA16Op>, Layout<WideWGTile16>, WideSGLayout>::TiledMMA;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  WideMMA mma;
  const size_t workgroup_size = static_cast<size_t>(size(mma));

    struct Kernel {
      const bfloat16_t* q_decayed;
      int heads;
      const IndexT* state_indices;
      int state_rows;
      const IndexT* cu;
      float* state;
      int tile_capacity;
      const bfloat16_t* k_decayed;
      float* u_scratch;
      float* out_scratch;
      bfloat16_t* bf16_scratch;
      const bfloat16_t* inverse;
      const bfloat16_t* mqk;
      const bfloat16_t* v;
      const float* beta_chunk;
      bfloat16_t* out;
      const bfloat16_t* k_restored;
      float* delta_scratch;
      const float* g_total;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(static_cast<size_t>(128 * 128) * sizeof(bfloat16_t))};
      }

      void operator()(sycl::nd_item<1> item) const {
        bfloat16_t* state_storage = deepklox::scratch_ptr<bfloat16_t>();
        constexpr int kChunk = 16;
        constexpr int kHeadDim = 128;
        constexpr int kValueTiles = kHeadDim / kChunk;
        const int kernel_workgroup_size =
            static_cast<int>(item.get_local_range(0));
        WideMMA mma;
        WideMMA16 mma16;
        auto state_proxy = make_tensor(
            make_gmem_ptr(q_decayed),
            make_layout(make_shape(_128{}, _32{}), make_stride(_32{}, _1{})));
        auto state_global_copy = make_block_2d_copy_B(mma, state_proxy);
        auto state_copies = make_B_slm_copies(mma, state_global_copy);
        auto state_s2r = std::get<1>(state_copies);
        using StateSlmTiler = typename decltype(state_s2r)::Tiler_MN;
        auto state_slm_layout = make_layout(append<3>(StateSlmTiler{}, _4{}));
        const int head_group = static_cast<int>(item.get_group_linear_id());
        const int lane = static_cast<int>(item.get_local_linear_id());
        const int head = head_group % heads;
        const int batch_index = head_group / heads;
        const int64_t state_slot = state_indices[batch_index];
        if (state_slot < 0 || state_slot >= state_rows) {
          return;
        }

        const int64_t sequence_start = cu[batch_index];
        const int64_t sequence_end = cu[batch_index + 1];
        int tile_base = 0;
        for (int b = 0; b < batch_index; ++b) {
          tile_base += ceil_div(static_cast<int>(cu[b + 1] - cu[b]), kChunk);
        }
        const int chunk_count = ceil_div(static_cast<int>(sequence_end - sequence_start), kChunk);
        const int64_t state_base =
            (state_slot * static_cast<int64_t>(heads) + head) * kHeadDim * kHeadDim;
        const int64_t scratch_base = static_cast<int64_t>(head_group) * kChunk * kHeadDim;
        auto state_slm = make_tensor(
            make_smem_ptr(state_storage),
            state_slm_layout);

        for (int linear = lane; linear < kHeadDim * kHeadDim;
            linear += kernel_workgroup_size) {
          const int value = linear / kHeadDim;
          const int key = linear % kHeadDim;
          state_slm(value, key % 32, key / 32) =
              bfloat16_t(state[state_base + linear]);
        }
        sycl::group_barrier(item.get_group());

        for (int chunk = 0; chunk < chunk_count; ++chunk) {
          const int workspace_tile = head * tile_capacity + tile_base + chunk;
          const int64_t factor_base = static_cast<int64_t>(workspace_tile) * kChunk * kHeadDim;
          const int64_t matrix_base = static_cast<int64_t>(workspace_tile) * kChunk * kChunk;
          const int64_t total_base = static_cast<int64_t>(workspace_tile) * kHeadDim;
          const int64_t token_base = sequence_start + static_cast<int64_t>(chunk) * kChunk;
          auto kd = make_tensor(make_gmem_ptr(k_decayed + factor_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto qd = make_tensor(make_gmem_ptr(q_decayed + factor_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto u = make_tensor(make_gmem_ptr(u_scratch + scratch_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto out_acc = make_tensor(make_gmem_ptr(out_scratch + scratch_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto u_bf16 = make_tensor(make_gmem_ptr(bf16_scratch + scratch_base),
              make_layout(make_shape(_128{}, _16{}), make_stride(_1{}, _128{})));
          auto inv = make_tensor(make_gmem_ptr(inverse + matrix_base),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          auto m = make_tensor(make_gmem_ptr(mqk + matrix_base),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          Tensor c_u_bf16 = make_identity_tensor(u_bf16.shape());
          auto g_u_bf16 = local_tile(c_u_bf16, select<1, 2>(mma16.tile_mnk()), make_coord(0, _));
          auto thr_mma16 = mma16.get_slice(lane);
          auto t_cr_b_u = thr_mma16.partition_sg_fragment_B(g_u_bf16(_, _, 0));

          kda_chunk_dpas_gemm_fused_2a_slm(
              kd, qd, state_slm, u, out_acc, mma, state_s2r, lane);
          for (int linear = lane; linear < kChunk * kHeadDim; linear += kernel_workgroup_size) {
            const int row = linear / kHeadDim;
            const int column = linear % kHeadDim;
            const int64_t token = token_base + row;
            const float value = token < sequence_end
                ? static_cast<float>(v[(token * static_cast<int64_t>(heads) + head) * kHeadDim + column])
                : 0.0f;
            bf16_scratch[scratch_base + linear] = bfloat16_t(
                (value - u_scratch[scratch_base + linear]) *
                beta_chunk[static_cast<int64_t>(workspace_tile) * kChunk + row]);
          }
          sycl::group_barrier(item.get_group());
          kda_chunk_dpas_gemm_to_b_fragment(inv, u_bf16, u, t_cr_b_u, mma16, lane);
          kda_chunk_dpas_gemm_16_from_b_fragment(m, t_cr_b_u, u, mma16, lane);
          for (int linear = lane; linear < kChunk * kHeadDim; linear += kernel_workgroup_size) {
            const int row = linear / kHeadDim;
            const int column = linear % kHeadDim;
            const int64_t token = token_base + row;
            if (token < sequence_end) {
              out[(token * static_cast<int64_t>(heads) + head) * kHeadDim + column] =
                  bfloat16_t(out_scratch[scratch_base + linear] + u_scratch[scratch_base + linear]);
            }
          }
          for (int d_tile = 0; d_tile < kValueTiles; ++d_tile) {
            auto kr = make_tensor(make_gmem_ptr(k_restored + factor_base + static_cast<int64_t>(d_tile * kChunk)),
                make_layout(make_shape(_16{}, _16{}), make_stride(_1{}, _128{})));
            auto delta = make_tensor(make_gmem_ptr(delta_scratch + scratch_base +
                    static_cast<int64_t>(d_tile) * kChunk * kHeadDim),
                make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
            kda_chunk_dpas_gemm_16_from_b_fragment(kr, t_cr_b_u, delta, mma16, lane);
            for (int linear = lane; linear < kChunk * kHeadDim; linear += kernel_workgroup_size) {
              const int d = d_tile * kChunk + linear / kHeadDim;
              const int column = linear % kHeadDim;
              state_slm(column, d % 32, d / 32) = bfloat16_t(
                  g_total[total_base + d] *
                      static_cast<float>(state_slm(column, d % 32, d / 32)) +
                  delta_scratch[scratch_base +
                      static_cast<int64_t>(d_tile) * kChunk * kHeadDim + linear]);
            }
            sycl::group_barrier(item.get_group());
          }
        }
        for (int linear = lane; linear < kHeadDim * kHeadDim;
             linear += kernel_workgroup_size) {
          const int value = linear / kHeadDim;
          const int key = linear % kHeadDim;
          state[state_base + linear] = static_cast<float>(
              state_slm(value, key % 32, key / 32));
        }
      }
    };
    deepklox::nd_launch<KdaPrefillChunkK2GdnKernel<IndexT>>(
      queue,
      sycl::nd_range<1>(
        sycl::range<1>(static_cast<size_t>(batch) * heads * workgroup_size),
        sycl::range<1>(workgroup_size)),
      Kernel{q_decayed, heads, state_indices, state_rows, cu, state,
             tile_capacity, k_decayed, u_scratch, out_scratch, bf16_scratch,
             inverse, mqk, v, beta_chunk, out, k_restored, delta_scratch,
             g_total});
}

template <int GrfSize>
void launch_kda_prefill_chunk_gram_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* k_decayed,
    const bfloat16_t* q_decayed,
    const bfloat16_t* k_inverse,
    const float* beta_chunk,
    bfloat16_t* inverse,
    bfloat16_t* mqk,
    const uint8_t* valid_tiles,
    int tile_capacity,
    int heads,
    bool use_two_row_inverse) {
  using Element = bfloat16_t;
  using MMAOp = XE_DPAS_TT<8, float, Element>;
  using WGTile = Shape<_16, _16, _32>;
  using SGLayout = Layout<Shape<_1, _1, _1>>;
  using TiledMMA = typename TiledMMAHelper<
      MMA_Atom<MMAOp>, Layout<WGTile>, SGLayout>::TiledMMA;
    using MMA16Op = XE_DPAS_TT<8, float, Element>;
    using WGTile16 = Shape<_16, _16, _16>;
    using TiledMMA16 = typename TiledMMAHelper<
      MMA_Atom<MMA16Op>, Layout<WGTile16>, SGLayout>::TiledMMA;
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  TiledMMA mma;
  const size_t workgroup_size = static_cast<size_t>(size(mma));

    struct Kernel {
      const uint8_t* valid_tiles;
      const bfloat16_t* k_decayed;
      const bfloat16_t* q_decayed;
      const bfloat16_t* k_inverse;
      TiledMMA mma;
      const float* beta_chunk;
      bfloat16_t* mqk;
      bfloat16_t* inverse;
      bool use_two_row_inverse;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(
                static_cast<size_t>(16 * 128) * sizeof(bfloat16_t) +
                static_cast<size_t>(2 * 16 * 16) * sizeof(float)
  #if DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE == 0
                + static_cast<size_t>(16 * 16) * sizeof(bfloat16_t)
  #endif
                )};
      }

      void operator()(sycl::nd_item<1> item) const {
        bfloat16_t* ki_storage = deepklox::scratch_ptr<bfloat16_t>();
        float* lower_storage = reinterpret_cast<float*>(ki_storage + static_cast<int64_t>(16 * 128));
        float* qk_storage = lower_storage + static_cast<int64_t>(16 * 16);
  #if DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE == 0
        bfloat16_t* inverse_storage =
            reinterpret_cast<bfloat16_t*>(qk_storage + static_cast<int64_t>(16 * 16));
  #endif
        const int group = static_cast<int>(item.get_group_linear_id());
        const int lane = static_cast<int>(item.get_local_linear_id());
        if (valid_tiles[group] == 0) {
          return;
        }
        const int64_t factor_base = static_cast<int64_t>(group) * 16 * 128;
        const int64_t matrix_base = static_cast<int64_t>(group) * 16 * 16;
        const int64_t beta_base = static_cast<int64_t>(group) * 16;
        auto kd = make_tensor(make_gmem_ptr(k_decayed + factor_base),
            make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto qd = make_tensor(make_gmem_ptr(q_decayed + factor_base),
            make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto ki = make_tensor(make_gmem_ptr(k_inverse + factor_base),
            make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto ki_global_copy = make_coop_block_2d_copy_B(mma, ki);
        auto ki_copies = make_B_slm_copies(mma, ki_global_copy);
        auto ki_r2s = std::get<0>(ki_copies);
        using KiSlmTiler = typename decltype(ki_r2s)::Tiler_MN;
        auto ki_slm_layout = make_layout(append<3>(KiSlmTiler{}, _4{}));
        auto ki_slm = make_tensor(
            make_smem_ptr(ki_storage),
            ki_slm_layout);
        kda_chunk_dpas_gemm_gram_b_slm_sequential(
            kd, qd, ki, ki_slm,
            lower_storage,
            qk_storage,
            mma, lane);
        sycl::group_barrier(item.get_group());
        for (int col = 0; col < 16; ++col) {
          const float value = lower_storage[lane * 16 + col];
          lower_storage[lane * 16 + col] =
              col < lane ? value * beta_chunk[beta_base + lane] : 0.0f;
          mqk[matrix_base + static_cast<int64_t>(lane * 16) + col] = bfloat16_t(
              col <= lane ? qk_storage[lane * 16 + col] : 0.0f);
#if DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE == 0
          inverse_storage[lane * 16 + col] =
              bfloat16_t(lane == col ? 1.0f : 0.0f);
#endif
        }
        sycl::group_barrier(item.get_group());
#if DEEPKLOX_KDA_GRAM_REGISTER_COLUMN_INVERSE == 1
        bfloat16_t inverse_column[16];
        #pragma unroll
        for (int row = 0; row < 16; ++row) {
          inverse_column[row] = bfloat16_t(row == lane ? 1.0f : 0.0f);
        }
        #pragma unroll
        for (int row = 1; row < 16; ++row) {
          if (lane < row) {
            float value = -lower_storage[row * 16 + lane];
            #pragma unroll
            for (int mid = lane + 1; mid < row; ++mid) {
              value = sycl::fma(
                  -lower_storage[row * 16 + mid],
                  static_cast<float>(inverse_column[mid]), value);
            }
            inverse_column[row] = bfloat16_t(value);
          }
        }
        #pragma unroll
        for (int row = 0; row < 16; ++row) {
          inverse[matrix_base + row * 16 + lane] = inverse_column[row];
        }
#else
#if DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE == 1
        if (use_two_row_inverse) {
          for (int first_row = 1; first_row < 15; first_row += 2) {
            bfloat16_t first_inverse = bfloat16_t(0.0f);
            if (lane < first_row) {
              float value = -lower_storage[first_row * 16 + lane];
              for (int mid = lane + 1; mid < first_row; ++mid) {
                value = sycl::fma(
                    -lower_storage[first_row * 16 + mid],
                    static_cast<float>(inverse_storage[mid * 16 + lane]),
                    value);
              }
              first_inverse = bfloat16_t(value);
              inverse_storage[first_row * 16 + lane] = first_inverse;
            }

            const int second_row = first_row + 1;
            if (lane < second_row) {
              float value = -lower_storage[second_row * 16 + lane];
              for (int mid = lane + 1; mid < second_row; ++mid) {
                const float inverse_value = mid == first_row
                    ? static_cast<float>(first_inverse)
                    : static_cast<float>(
                          inverse_storage[mid * 16 + lane]);
                value = sycl::fma(
                    -lower_storage[second_row * 16 + mid],
                    inverse_value, value);
              }
              inverse_storage[second_row * 16 + lane] = bfloat16_t(value);
            }
            sycl::group_barrier(item.get_group());
          }

          constexpr int kLastRow = 15;
          if (lane < kLastRow) {
            float value = -lower_storage[kLastRow * 16 + lane];
            for (int mid = lane + 1; mid < kLastRow; ++mid) {
              value = sycl::fma(
                  -lower_storage[kLastRow * 16 + mid],
                  static_cast<float>(inverse_storage[mid * 16 + lane]),
                  value);
            }
            inverse_storage[kLastRow * 16 + lane] = bfloat16_t(value);
          }
          sycl::group_barrier(item.get_group());
        } else {
          for (int row = 1; row < 16; ++row) {
            if (lane < row) {
              float value = -lower_storage[row * 16 + lane];
              for (int mid = lane + 1; mid < row; ++mid) {
                value = sycl::fma(
                    -lower_storage[row * 16 + mid],
                    static_cast<float>(inverse_storage[mid * 16 + lane]),
                    value);
              }
              inverse_storage[row * 16 + lane] = bfloat16_t(value);
            }
            sycl::group_barrier(item.get_group());
          }
        }
#else
        for (int row = 1; row < 16; ++row) {
          if (lane < row) {
            float value = -lower_storage[row * 16 + lane];
            for (int mid = lane + 1; mid < row; ++mid) {
              value = sycl::fma(
                  -lower_storage[row * 16 + mid],
                  static_cast<float>(inverse_storage[mid * 16 + lane]),
                  value);
            }
            inverse_storage[row * 16 + lane] = bfloat16_t(value);
          }
          sycl::group_barrier(item.get_group());
        }
#endif
        for (int col = 0; col < 16; ++col) {
          inverse[matrix_base + static_cast<int64_t>(lane * 16) + col] =
              inverse_storage[lane * 16 + col];
        }
#endif
      }
    };
    deepklox::nd_launch<KdaPrefillChunkGram128Kernel<GrfSize>>(
        queue,
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(tile_capacity) * heads * workgroup_size),
            sycl::range<1>(workgroup_size)),
        Kernel{valid_tiles, k_decayed, q_decayed, k_inverse, mma, beta_chunk,
               mqk, inverse, use_two_row_inverse});
}

inline void launch_kda_index_int32_to_int64_kernel(
    sycl::queue& queue, const int32_t* source, int64_t* destination, int64_t count) {
  constexpr int kWorkgroupSize = 256;
  struct Kernel {
    int64_t count;
    int64_t* destination;
    const int32_t* source;

    void operator()(sycl::nd_item<1> item) const {
        const int64_t index = static_cast<int64_t>(item.get_global_linear_id());
        if (index < count) {
          destination[index] = static_cast<int64_t>(source[index]);
        }
    }
  };
  deepklox::nd_launch_1d<KdaIndexInt32ToInt64Kernel>(
      queue, static_cast<size_t>(count), Kernel{count, destination, source},
      kWorkgroupSize);
}

template <typename IndexT>
inline void launch_kda_prefill_tile_offsets_kernel(
    sycl::queue& queue, const IndexT* cu, int32_t* tile_offsets, int batch) {
  struct Kernel {
    const IndexT* cu;
    int32_t* tile_offsets;
    int batch;
    void operator()(sycl::nd_item<1>) const {
    int32_t offset = 0;
    tile_offsets[0] = 0;
    for (int batch_index = 0; batch_index < batch; ++batch_index) {
      const int sequence_length =
          static_cast<int>(cu[batch_index + 1] - cu[batch_index]);
      offset += ceil_div(sequence_length, 16);
      tile_offsets[batch_index + 1] = offset;
    }
    }
  };
  deepklox::nd_launch<KdaPrefillTileOffsetsKernel<IndexT>>(
      queue, sycl::range<1>(1), sycl::range<1>(1),
      Kernel{cu, tile_offsets, batch});
}

inline void launch_kda_decode_prepare_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* q, const bfloat16_t* k, const bfloat16_t* g,
    const float* beta, const float* a_log, const float* dt_bias,
    bfloat16_t* q_decayed, bfloat16_t* k_decayed, bfloat16_t* k_restored,
    float* g_total, float* beta_out, float* qk_out, int batch, int heads, float scale,
    bool has_lower_bound, float lower_bound, bool need_sigmoid, bool use_qk_l2norm) {
    struct Kernel {
      int heads;
      const bfloat16_t* q;
      const bfloat16_t* k;
      bool use_qk_l2norm;
      bfloat16_t* q_decayed;
      bfloat16_t* k_decayed;
      bfloat16_t* k_restored;
      float scale;
      const float* a_log;
      const bfloat16_t* g;
      const float* dt_bias;
      bool has_lower_bound;
      float lower_bound;
      float* g_total;
      float* beta_out;
      bool need_sigmoid;
      const float* beta;
      float* qk_out;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::work_group_scratch_size(
                2 * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
          float* norms = deepklox::scratch_ptr<float>();
          constexpr int kD = 128;
          constexpr int kThreads = 256;
          const int group = static_cast<int>(item.get_group_linear_id());
          const int lane = static_cast<int>(item.get_local_linear_id());
          const int h_idx = group % heads;
          const int b = group / heads;
          const int64_t input_base = static_cast<int64_t>(group) * kD;
          float q_sq = 0.0f;
          float k_sq = 0.0f;
          if (lane < kD) {
            const float q_value = static_cast<float>(q[input_base + lane]);
            const float k_value = static_cast<float>(k[input_base + lane]);
            q_sq = q_value * q_value;
            k_sq = k_value * k_value;
          }
          if (use_qk_l2norm) {
            const float q_norm = sycl::reduce_over_group(item.get_group(), q_sq, sycl::plus<float>{});
            const float k_norm = sycl::reduce_over_group(item.get_group(), k_sq, sycl::plus<float>{});
            if (lane == 0) {
              norms[0] = sycl::rsqrt(sycl::fmax(q_norm, 1e-12f));
              norms[1] = sycl::rsqrt(sycl::fmax(k_norm, 1e-12f));
            }
          }
          sycl::group_barrier(item.get_group());
          const int64_t padded_base = static_cast<int64_t>(group) * 16 * kD;
          const int64_t restored_base = static_cast<int64_t>(group) * kD * 16;
          for (int index = lane; index < 16 * kD; index += kThreads) {
            q_decayed[padded_base + index] = bfloat16_t(0.0f);
            k_decayed[padded_base + index] = bfloat16_t(0.0f);
            k_restored[restored_base + index] = bfloat16_t(0.0f);
          }
          sycl::group_barrier(item.get_group());
          float qk_value = 0.0f;
          if (lane < kD) {
            const float q_value = static_cast<float>(q[input_base + lane]) * scale *
                (use_qk_l2norm ? norms[0] : 1.0f);
            const float k_value = static_cast<float>(k[input_base + lane]) *
                (use_qk_l2norm ? norms[1] : 1.0f);
            qk_value = q_value * k_value;
            const float a = sycl::native::exp(a_log[h_idx]);
            const float x = static_cast<float>(g[input_base + lane]) + dt_bias[h_idx * kD + lane];
            const float gate_log = has_lower_bound
                ? lower_bound / (1.0f + sycl::native::exp(-a * x))
                : -a * (sycl::fmax(x, 0.0f) +
                        sycl::native::log(1.0f + sycl::native::exp(-sycl::fabs(x))));
            const float gate = sycl::native::exp(gate_log);
            q_decayed[padded_base + lane] = bfloat16_t(q_value * gate);
            k_decayed[padded_base + lane] = bfloat16_t(k_value * gate);
            k_restored[restored_base + static_cast<int64_t>(lane * 16)] = bfloat16_t(k_value);
            g_total[input_base + lane] = gate;
          }
          qk_value = sycl::reduce_over_group(item.get_group(), qk_value, sycl::plus<float>{});
          if (lane == 0) {
            beta_out[group] = need_sigmoid
                ? 1.0f / (1.0f + sycl::native::exp(-beta[group])) : beta[group];
            qk_out[group] = qk_value;
          }
      }
    };
    deepklox::nd_launch<KdaDecodePrepare128Kernel>(
        queue,
        sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch) * heads * 256),
                          sycl::range<1>(256)),
        Kernel{heads, q, k, use_qk_l2norm, q_decayed, k_decayed, k_restored,
               scale, a_log, g, dt_bias, has_lower_bound, lower_bound, g_total,
               beta_out, need_sigmoid, beta, qk_out});
}

template <int GrfSize>
void launch_kda_decode_dpas_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* v,
    const int64_t* state_indices,
    const bfloat16_t* q_decayed,
    const bfloat16_t* k_decayed,
    const bfloat16_t* k_restored,
    const float* g_total,
    const float* beta,
    const float* qk,
    bfloat16_t* out,
    float* projection_scratch,
    float* state,
    int batch,
    int heads,
    int state_rows) {
  using Element = bfloat16_t;
  using MMAOp = XE_DPAS_TT<8, float, Element>;
  using WGTile = Shape<_16, _16, _32>;
  using SGLayout = Layout<Shape<_1, _1, _1>>;
  using TiledMMA = typename TiledMMAHelper<

      MMA_Atom<MMAOp>, Layout<WGTile>, SGLayout>::TiledMMA;
  using MMA16Op = XE_DPAS_TT<8, float, Element>;
  using WGTile16 = Shape<_16, _16, _16>;
  using TiledMMA16 = typename TiledMMAHelper<
      MMA_Atom<MMA16Op>, Layout<WGTile16>, SGLayout>::TiledMMA;
  struct Kernel {
    int heads;
    const int64_t* state_indices;
    int state_rows;
    bfloat16_t* out;
    const bfloat16_t* k_decayed;
    const bfloat16_t* q_decayed;
    float* state;
    float* projection_scratch;
    int batch;
    const float* beta;
    const bfloat16_t* v;
    const float* qk;
    const bfloat16_t* k_restored;
    const float* g_total;

    void operator()(sycl::nd_item<1> item) const {
      constexpr int kD = 128;
      constexpr int kTile = 16;
      TiledMMA mma;
      TiledMMA16 mma16;
      constexpr int kWorkgroupSize = 16;
        const int group = static_cast<int>(item.get_group_linear_id());
        const int lane = static_cast<int>(item.get_local_linear_id());
        const int value_tile = group % 8;
        const int head_group = group / 8;
        const int h_idx = head_group % heads;
        const int b = head_group / heads;
        if (state_indices[b] < 0 || state_indices[b] >= state_rows) {
          out[(static_cast<int64_t>(head_group) * kD) + static_cast<int64_t>(value_tile * kTile) + lane] =
              bfloat16_t(0.0f);
          return;
        }
        const int64_t factor_base = static_cast<int64_t>(head_group) * kTile * kD;
        const int64_t public_state_base =
          (state_indices[b] * static_cast<int64_t>(heads) + h_idx) * kD * kD +
          static_cast<int64_t>(value_tile * kTile) * kD;
        const int64_t scratch_base = static_cast<int64_t>(group) * kTile * kTile;
        auto kd = make_tensor(make_gmem_ptr(k_decayed + factor_base),
            make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto qd = make_tensor(make_gmem_ptr(q_decayed + factor_base),
            make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto state_t = make_tensor(make_gmem_ptr(state + public_state_base),
          make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
        auto vhat = make_tensor(make_gmem_ptr(projection_scratch + scratch_base),
            make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
        auto out_acc = make_tensor(make_gmem_ptr(projection_scratch + scratch_base +
                static_cast<int64_t>(batch) * heads * 8 * kTile * kTile),
            make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
        kda_chunk_dpas_gemm(kd, state_t, vhat, mma, lane);
        kda_chunk_dpas_gemm(qd, state_t, out_acc, mma, lane);
        for (int linear = lane; linear < kTile * kTile; linear += kWorkgroupSize) {
          const int row = linear / kTile;
          const int column = linear % kTile;
          projection_scratch[scratch_base + linear] =
              row == 0 ? beta[head_group] *
                  (static_cast<float>(v[(static_cast<int64_t>(head_group) * kD) + static_cast<int64_t>(value_tile * kTile) + column]) -
                   projection_scratch[scratch_base + column]) : 0.0f;
        }
        sycl::group_barrier(item.get_group());
        for (int column = lane; column < kTile; column += kWorkgroupSize) {
          out[(static_cast<int64_t>(head_group) * kD) + static_cast<int64_t>(value_tile * kTile) + column] =
              bfloat16_t(projection_scratch[scratch_base +
                  static_cast<int64_t>(batch) * heads * 8 * kTile * kTile + column] +
                qk[head_group] * projection_scratch[scratch_base + column]);
        }
        for (int d_tile = 0; d_tile < 8; ++d_tile) {
          auto kr = make_tensor(make_gmem_ptr(k_restored +
                  static_cast<int64_t>(head_group) * kD * kTile + static_cast<int64_t>(d_tile * kTile * kTile)),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          auto delta = make_tensor(make_gmem_ptr(projection_scratch + scratch_base),
              make_layout(make_shape(_16{}, _16{}), make_stride(_1{}, _16{})));
          auto update = make_tensor(make_gmem_ptr(projection_scratch + scratch_base +
                  static_cast<int64_t>(batch) * heads * 8 * kTile * kTile),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          kda_chunk_dpas_gemm_16(kr, delta, update, mma16, lane);
          for (int linear = lane; linear < kTile * kTile; linear += kWorkgroupSize) {
            const int d = d_tile * kTile + linear / kTile;
            const int column = linear % kTile;
            const int64_t state_index = public_state_base +
              static_cast<int64_t>(column) * kD + d;
            state[state_index] =
                g_total[static_cast<int64_t>(head_group) * kD + d] * state[state_index] +
                projection_scratch[scratch_base + static_cast<int64_t>(batch) * heads * 8 * kTile * kTile + linear];
          }
          sycl::group_barrier(item.get_group());
        }
    }
  };
  deepklox::nd_launch<KdaDecodeDpas128Kernel>(
      queue,
      sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(batch) * heads * 8 * 16),
              sycl::range<1>(16)),
      Kernel{heads, state_indices, state_rows, out, k_decayed, q_decayed,
             state, projection_scratch, batch, beta, v, qk, k_restored,
             g_total});
}

// K2 follows FlashKDA's chunk recurrence. Each subgroup owns one 16-value
// stripe; Xe3 global-state K2 can pack multiple stripes per workgroup.
template <typename IndexT, int GrfSize, int ValueTilesPerGroup,
          bool UsePipeline, bool ResidentState, int CarryChunks = 0>
struct KdaPrefillChunkK2Functor {
  const bfloat16_t* v;
  const IndexT* cu;
  const int32_t* tile_offsets;
  const IndexT* state_indices;
  const bfloat16_t* q_decayed;
  const bfloat16_t* k_decayed;
  const bfloat16_t* k_restored;
  const float* g_total;
  const float* beta_chunk;
  const bfloat16_t* inverse;
  const bfloat16_t* mqk;
  float* state;
  bfloat16_t* out;
  int heads;
  int state_rows;
  int tile_capacity;
  bool distribute_factor_prefetch;

  static constexpr int kStateScratchElements = ResidentState
      ? ValueTilesPerGroup * DEEPKLOX_KDA_K2_VALUE_STRIPE * 128
      : ValueTilesPerGroup * 16 * 16;

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<16>,
        DEEPKLOX_GRF_PROP(GrfSize),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            kStateScratchElements * sizeof(float))};
  }

  CUTE_DEVICE void operator()(sycl::nd_item<1> item) const {
    using cute::get;
    float* state_scratch = deepklox::scratch_ptr<float>();
    using Element = bfloat16_t;
    using MMAOp = XE_DPAS_TT<8, float, Element>;
    static constexpr int kValueStripe = DEEPKLOX_KDA_K2_VALUE_STRIPE;
    static_assert(kValueStripe == 16,
      "FP32 state-resident K2 requires a 16-column stripe");
    static constexpr int kSubgroupSize = 16;
    static constexpr int kValueTiles = 128 / kValueStripe;
    static constexpr int kPipelines = ValueTilesPerGroup;
    static_assert(kPipelines > 0 && kValueTiles % kPipelines == 0);
    static constexpr int kValueGroups = kValueTiles / kPipelines;
    static constexpr int kWorkgroupSize = kPipelines * kSubgroupSize;
    static constexpr int kResidentRows = kPipelines * kValueStripe;
    static_assert(CarryChunks == 0 || (ResidentState && CarryChunks == 2));
#if DEEPKLOX_KDA_K2_ELIDE_UPDATE_BARRIERS == 1
    static_assert(kWorkgroupSize == kSubgroupSize,
      "K2 update barriers can only be elided for one-subgroup workgroups");
#endif
    using WGTile = Shape<_16, _16, _32>;
    using SGLayout = Layout<Shape<_1, _1, _1>>;
    using TiledMMA = typename TiledMMAHelper<
      MMA_Atom<MMAOp>, Layout<WGTile>, SGLayout>::TiledMMA;
    using MMA16Op = XE_DPAS_TT<8, float, Element>;
    using WGTile16 = Shape<_16, _16, _16>;
    using TiledMMA16 = typename TiledMMAHelper<
      MMA_Atom<MMA16Op>, Layout<WGTile16>, SGLayout>::TiledMMA;
    static constexpr int kChunk = 16;
    static constexpr int kHeadDim = 128;
    static constexpr int kKeyTiles = kHeadDim / kChunk;
    TiledMMA mma;
    TiledMMA16 mma16;
    static_assert(size(TiledMMA{}) == kSubgroupSize);
    const int group = static_cast<int>(item.get_group_linear_id());
    const int local_id = static_cast<int>(item.get_local_linear_id());
    const int pipeline = local_id / kSubgroupSize;
    const int lane = local_id % kSubgroupSize;
    const int value_group = group % kValueGroups;
    const int value_tile = value_group * kPipelines + pipeline;
    const int head_group = group / kValueGroups;
    const int head = head_group % heads;
    const int batch_index = head_group / heads;
    const int64_t state_slot = state_indices[batch_index];
    if (state_slot < 0 || state_slot >= state_rows) {
      return;
    }

    const int64_t sequence_start = cu[batch_index];
    const int64_t sequence_end = cu[batch_index + 1];
    const int tile_base = tile_offsets[batch_index];
    const int chunk_count = ceil_div(
      static_cast<int>(sequence_end - sequence_start), kChunk);
    const int stripe_column = value_tile * kValueStripe;
    const int64_t head_state_base =
      (state_slot * static_cast<int64_t>(heads) + head) *
      kHeadDim * kHeadDim;
    const int64_t state_group_base = head_state_base +
      static_cast<int64_t>(value_group * kResidentRows) * kHeadDim;
    const int64_t public_state_base = head_state_base +
      static_cast<int64_t>(stripe_column) * kHeadDim;
    auto* resident_state_ptr = state_scratch;
    auto* state_store_ptr = resident_state_ptr + static_cast<int64_t>(pipeline * kChunk * kChunk);
    if constexpr (ResidentState && CarryChunks == 0) {
      for (int linear = local_id; linear < kResidentRows * kHeadDim;
           linear += kWorkgroupSize) {
        resident_state_ptr[linear] = state[state_group_base + linear];
      }
      sycl::group_barrier(item.get_group());
    }

    for (int chunk = 0; chunk < chunk_count; ++chunk) {
          if constexpr (CarryChunks == 2) {
            if ((chunk & 1) == 0) {
              for (int linear = local_id; linear < kResidentRows * kHeadDim;
                   linear += kWorkgroupSize) {
                resident_state_ptr[linear] = state[state_group_base + linear];
              }
              sycl::group_barrier(item.get_group());
            }
          }
          const int workspace_tile = head * tile_capacity + tile_base + chunk;
          const int64_t factor_base = static_cast<int64_t>(workspace_tile) * kChunk * kHeadDim;
          const int64_t matrix_base = static_cast<int64_t>(workspace_tile) * kChunk * kChunk;
          const int64_t total_base = static_cast<int64_t>(workspace_tile) * kHeadDim;
          const int64_t token_base = sequence_start + static_cast<int64_t>(chunk) * kChunk;

#if DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH == 1
          if (chunk + 1 < chunk_count) {
            const int next_workspace_tile = workspace_tile + 1;
            const int64_t next_factor_base =
                static_cast<int64_t>(next_workspace_tile) * kChunk * kHeadDim;
            auto next_kd = make_tensor(
              make_gmem_ptr(k_decayed + next_factor_base),
              make_layout(make_shape(_16{}, _128{}),
                    make_stride(_128{}, _1{})));
            auto next_qd = make_tensor(
              make_gmem_ptr(q_decayed + next_factor_base),
              make_layout(make_shape(_16{}, _128{}),
                    make_stride(_128{}, _1{})));
                  if (distribute_factor_prefetch) {
                    kda_prefetch_a_tiles_striped<4, kPipelines, 0>(
                        next_kd, mma, lane, pipeline);
                    kda_prefetch_a_tiles_striped<4, kPipelines, 4>(
                        next_qd, mma, lane, pipeline);
                  } else if (pipeline == 0) {
                    kda_prefetch_a_tiles<4>(next_kd, mma, lane);
                    kda_prefetch_a_tiles<4>(next_qd, mma, lane);
                  }
#if DEEPKLOX_KDA_K2_NEXT_CHUNK_PREFETCH_LATE_OPERANDS == 1
            const int64_t next_matrix_base =
                static_cast<int64_t>(next_workspace_tile) * kChunk * kChunk;
            if (pipeline == 0) {
              auto next_inv = make_tensor(
                  make_gmem_ptr(inverse + next_matrix_base),
                  make_layout(make_shape(_16{}, _16{}),
                              make_stride(_16{}, _1{})));
              auto next_mqk = make_tensor(
                  make_gmem_ptr(mqk + next_matrix_base),
                  make_layout(make_shape(_16{}, _16{}),
                              make_stride(_16{}, _1{})));
              kda_prefetch_a_tiles<1>(next_inv, mma16, lane);
              kda_prefetch_a_tiles<1>(next_mqk, mma16, lane);
            }
            const int64_t next_token_base = token_base + kChunk;
            if (next_token_base + kChunk <= sequence_end) {
              auto next_v = make_tensor(
                  make_gmem_ptr(v +
                      (next_token_base * static_cast<int64_t>(heads) + head) *
                          kHeadDim + stripe_column),
                  make_layout(make_shape(_16{}, _16{}),
                              make_stride(heads * kHeadDim, _1{})));
              kda_prefetch_a_tiles<1>(next_v, mma16, lane);
            }
#endif
          }
#endif

            auto state_key = make_tensor(make_gmem_ptr(
              k_decayed + factor_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto qd = make_tensor(make_gmem_ptr(q_decayed + factor_base),
              make_layout(make_shape(_16{}, _128{}), make_stride(_128{}, _1{})));
          auto state_t = make_tensor(make_gmem_ptr(state + public_state_base),
              make_layout(make_shape(_16{}, _128{}),
                    make_stride(_128{}, _1{})));
          auto inv = make_tensor(make_gmem_ptr(inverse + matrix_base),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          auto m = make_tensor(make_gmem_ptr(mqk + matrix_base),
              make_layout(make_shape(_16{}, _16{}), make_stride(_16{}, _1{})));
          Tensor c_u = make_identity_tensor(make_shape(_16{}, _16{}));
          auto thr_mma = mma.get_slice(lane);
          auto thr_mma16 = mma16.get_slice(lane);
          auto u_accumulator = thr_mma.partition_sg_fragment_C(c_u);
          auto projected_accumulator =
              thr_mma.partition_sg_fragment_C(c_u);
          auto residual_c = make_subgroup_tensor(
              make_fragment_like<bfloat16_t>(u_accumulator.tensor()),
              u_accumulator.tv_layout());
          auto residual_b = thr_mma16.partition_sg_fragment_B(c_u);
          auto t_cr_b_u = thr_mma16.partition_sg_fragment_B(c_u);
          auto t_cr_b_u_low = thr_mma16.partition_sg_fragment_B(c_u);

          if constexpr (ResidentState) {
            kda_chunk_dpas_gemm_fused_2a_fp32_slm(
                state_key, qd,
                resident_state_ptr + static_cast<int64_t>(pipeline * kValueStripe * kHeadDim),
                u_accumulator, projected_accumulator, mma, lane);
          } else {
            kda_chunk_dpas_gemm_fused_2a_keep_c1(
              state_key, qd, state_t, u_accumulator,
              projected_accumulator, mma, lane);
          }
          Tensor c_transformed = make_identity_tensor(make_shape(_16{}, _16{}));
          auto transformed_accumulator =
              thr_mma16.partition_sg_fragment_C(c_transformed);
          const bool full_chunk = token_base + kChunk <= sequence_end;
#if DEEPKLOX_KDA_K2_VECTOR_V_LOAD == 1
          if (full_chunk) {
            auto v_tile = make_tensor(
                make_gmem_ptr(v +
                    (token_base * static_cast<int64_t>(heads) + head) *
                        kHeadDim +
                    stripe_column),
                make_layout(make_shape(_16{}, _16{}),
                            make_stride(heads * kHeadDim, _1{})));
            auto v_load = make_block_2d_copy_C(mma16, v_tile);
            auto thread_v_load = v_load.get_slice(lane);
            auto v_load_source = thread_v_load.partition_S(c_u);
            auto v_load_fragment =
                thread_v_load.partition_sg_fragment_D(c_u);
            copy(v_load, v_load_source, v_load_fragment);
            reorder(v_load_fragment, residual_c);
            CUTE_UNROLL
            for (int element = 0;
                element < cute::size(u_accumulator.tensor()); ++element) {
              auto coordinate = u_accumulator.tv_layout()(lane, element);
              const int row = static_cast<int>(get<0>(coordinate));
              residual_c(element) = bfloat16_t(
                  (static_cast<float>(residual_c(element)) -
                      u_accumulator(element)) *
                  beta_chunk[
                      static_cast<int64_t>(workspace_tile) * kChunk + row]);
            }
          } else {
            CUTE_UNROLL
            for (int element = 0;
                 element < cute::size(u_accumulator.tensor()); ++element) {
              auto coordinate = u_accumulator.tv_layout()(lane, element);
              const int row = static_cast<int>(get<0>(coordinate));
              const int column = static_cast<int>(get<1>(coordinate));
              const int64_t token = token_base + row;
              const float value = token < sequence_end
                  ? static_cast<float>(v[
                        (token * static_cast<int64_t>(heads) + head) *
                            kHeadDim +
                        stripe_column + column])
                  : 0.0f;
              residual_c(element) = bfloat16_t(
                  (value - u_accumulator(element)) *
                  beta_chunk[
                      static_cast<int64_t>(workspace_tile) * kChunk + row]);
            }
          }
#elif DEEPKLOX_KDA_K2_FULL_CHUNK_SPECIALIZATION == 1
          if (full_chunk) {
            CUTE_UNROLL
            for (int element = 0;
                 element < cute::size(u_accumulator.tensor()); ++element) {
              auto coordinate = u_accumulator.tv_layout()(lane, element);
              const int row = static_cast<int>(get<0>(coordinate));
              const int column = static_cast<int>(get<1>(coordinate));
              const int64_t token = token_base + row;
              const float value = static_cast<float>(v[
                  (token * static_cast<int64_t>(heads) + head) * kHeadDim +
                  stripe_column + column]);
              residual_c(element) = bfloat16_t(
                  (value - u_accumulator(element)) *
                  beta_chunk[
                      static_cast<int64_t>(workspace_tile) * kChunk + row]);
            }
          } else {
            CUTE_UNROLL
            for (int element = 0;
                 element < cute::size(u_accumulator.tensor()); ++element) {
              auto coordinate = u_accumulator.tv_layout()(lane, element);
              const int row = static_cast<int>(get<0>(coordinate));
              const int column = static_cast<int>(get<1>(coordinate));
              const int64_t token = token_base + row;
              const float value = token < sequence_end
                  ? static_cast<float>(v[
                        (token * static_cast<int64_t>(heads) + head) *
                            kHeadDim +
                        stripe_column + column])
                  : 0.0f;
              residual_c(element) = bfloat16_t(
                  (value - u_accumulator(element)) *
                  beta_chunk[
                      static_cast<int64_t>(workspace_tile) * kChunk + row]);
            }
          }
  #else
          CUTE_UNROLL
          for (int element = 0;
                 element < cute::size(u_accumulator.tensor()); ++element) {
              auto coordinate = u_accumulator.tv_layout()(lane, element);
              const int row = static_cast<int>(get<0>(coordinate));
              const int column = static_cast<int>(get<1>(coordinate));
              const int64_t token = token_base + row;
              const float value = token < sequence_end
                ? static_cast<float>(v[
                    (token * static_cast<int64_t>(heads) + head) *
                      kHeadDim +
                    stripe_column + column])
                : 0.0f;
              residual_c(element) = bfloat16_t(
                (value - u_accumulator(element)) *
                beta_chunk[
                  static_cast<int64_t>(workspace_tile) * kChunk + row]);
          }
#endif
            kda_k2_reorder_c_to_b(residual_c, residual_b);
            kda_chunk_dpas_gemm_16_from_b_to_c_accumulator(
              inv, residual_b, transformed_accumulator, mma16, lane);
            auto transformed_low = make_subgroup_tensor(
              make_fragment_like<bfloat16_t>(transformed_accumulator.tensor()),
              transformed_accumulator.tv_layout());
            CUTE_UNROLL
            for (int element = 0;
               element < cute::size(transformed_accumulator.tensor()); ++element) {
              const bfloat16_t high =
                bfloat16_t(transformed_accumulator(element));
              transformed_low(element) = bfloat16_t(
                transformed_accumulator(element) - static_cast<float>(high));
            }
            kda_k2_reorder_c_to_b(transformed_accumulator, t_cr_b_u);
            kda_k2_reorder_c_to_b(transformed_low, t_cr_b_u_low);
          Tensor c_correction = make_identity_tensor(make_shape(_16{}, _16{}));
          auto correction_accumulator =
              thr_mma16.partition_sg_fragment_C(c_correction);
          kda_chunk_dpas_gemm_16_from_b_to_c_accumulator(
              m, t_cr_b_u, correction_accumulator, mma16, lane);
      auto projected_output =
        thr_mma16.partition_sg_fragment_C(c_correction);
      reorder(projected_accumulator, projected_output);
#if DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE == 1
          auto output_fragment = make_subgroup_tensor(
              make_fragment_like<bfloat16_t>(correction_accumulator.tensor()),
              correction_accumulator.tv_layout());
#else
          alignas(16) bfloat16_t output_values[2][8]{};
#endif
          CUTE_UNROLL
          for (int element = 0;
               element < cute::size(correction_accumulator.tensor()); ++element) {
            auto coordinate = correction_accumulator.tv_layout()(lane, element);
            const int row = static_cast<int>(get<0>(coordinate));
            const int column = static_cast<int>(get<1>(coordinate));
            const int64_t token = token_base + row;
            const bfloat16_t output_value = bfloat16_t(
                projected_output(element) + correction_accumulator(element));
            if (full_chunk) {
#if DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE == 1
              output_fragment(element) = output_value;
#else
              output_values[row / 8][row % 8] = output_value;
#endif
            } else if (token < sequence_end) {
              out[(token * static_cast<int64_t>(heads) + head) * kHeadDim +
                  stripe_column + column] = output_value;
            }
          }
          if (full_chunk) {
#if DEEPKLOX_KDA_K2_FRAGMENT_OUTPUT_STORE == 1
            const int64_t output_base =
                (token_base * static_cast<int64_t>(heads) + head) *
                    kHeadDim +
                stripe_column;
            auto output_tile = make_tensor(
                make_gmem_ptr(out + output_base),
                make_layout(make_shape(_16{}, _16{}),
                            make_stride(heads * kHeadDim, _1{})));
            auto output_store = make_block_2d_copy_D(mma16, output_tile);
            auto thread_output_store = output_store.get_slice(lane);
            auto output_store_fragment =
                thread_output_store.partition_sg_fragment_S(c_correction);
            auto output_store_destination =
                thread_output_store.partition_D(c_correction);
            reorder(output_fragment, output_store_fragment);
            copy(output_store, output_store_fragment,
                 output_store_destination);
#else
            using OutputStore = XE_2D_U16x8x16_ST_N;
            constexpr int kOutputWidthBytes =
                kHeadDim * sizeof(bfloat16_t);
            const int output_pitch_bytes =
                static_cast<int>(static_cast<size_t>(heads) * kHeadDim * sizeof(bfloat16_t));
            const int64_t output_base =
                (token_base * static_cast<int64_t>(heads) + head) * kHeadDim;
            OutputStore::copy(out + output_base, kOutputWidthBytes, kChunk,
                output_pitch_bytes, intel::coord_t{stripe_column, 0},
                output_values[0]);
            OutputStore::copy(out + output_base, kOutputWidthBytes, kChunk,
                output_pitch_bytes, intel::coord_t{stripe_column, 8},
                output_values[1]);
#endif
          }
#if DEEPKLOX_KDA_K2_UPDATE_FRAGMENT_PIPELINE == 1
          if constexpr (UsePipeline) {
      auto kr_tile = make_tensor(
                make_gmem_ptr(k_restored + factor_base),
        make_layout(make_shape(_16{}, _16{}),
              make_stride(_1{}, _128{})));
      Tensor c_kr = make_identity_tensor(kr_tile.shape());
            Tensor g_kr = local_tile(
                c_kr, select<0, 2>(mma16.tile_mnk()), make_coord(0, _));
      auto kr_copy = make_block_2d_copy_A(mma16, kr_tile);
            auto thread_kr_copy = kr_copy.get_slice(lane);
            auto kr_source = thread_kr_copy.partition_S(g_kr);
            auto kr_copy_fragment_0 =
                thread_kr_copy.partition_sg_fragment_D(g_kr(_, _, 0));
            auto kr_copy_fragment_1 =
                thread_kr_copy.partition_sg_fragment_D(g_kr(_, _, 0));
            auto kr_mma_fragment =
                thr_mma16.partition_sg_fragment_A(g_kr(_, _, 0));
            constexpr SPIRVScope update_barrier_scope = ScopeWorkgroup;
#if DEEPKLOX_KDA_K2_UPDATE_PIPELINE_DISTANCE == 2
            static_assert(kKeyTiles % 2 == 0);
            auto kr_mma_fragment_1 =
                thr_mma16.partition_sg_fragment_A(g_kr(_, _, 0));
            auto load_kr = [&](int d_tile, auto& destination) {
              auto tile = make_tensor(
                  make_gmem_ptr(k_restored + factor_base + d_tile * kChunk),
                  make_layout(make_shape(_16{}, _16{}),
                              make_stride(_1{}, _128{})));
              auto block_copy = make_block_2d_copy_A(mma16, tile);
              auto thread_copy = block_copy.get_slice(lane);
              auto source = thread_copy.partition_S(g_kr);
              copy(block_copy, source(_, _, _, 0), destination);
            };
            barrier_arrive(update_barrier_scope);
            load_kr(0, kr_copy_fragment_0);
            load_kr(1, kr_copy_fragment_1);
            barrier_wait(update_barrier_scope);
            for (int d_tile = 0; d_tile < kKeyTiles; d_tile += 2) {
              Tensor c_delta = make_identity_tensor(make_shape(_16{}, _16{}));
              auto delta_0 = thr_mma16.partition_sg_fragment_C(c_delta);
              auto delta_1 = thr_mma16.partition_sg_fragment_C(c_delta);
              clear(delta_0);
              clear(delta_1);
              reorder(kr_copy_fragment_0, kr_mma_fragment);
              reorder(kr_copy_fragment_1, kr_mma_fragment_1);
              barrier_arrive(update_barrier_scope);
              gemm(mma16, kr_mma_fragment, t_cr_b_u, delta_0);
              gemm(mma16, kr_mma_fragment, t_cr_b_u_low, delta_0);
              gemm(mma16, kr_mma_fragment_1, t_cr_b_u, delta_1);
              gemm(mma16, kr_mma_fragment_1, t_cr_b_u_low, delta_1);
              if (d_tile + 2 < kKeyTiles) {
                load_kr(d_tile + 2, kr_copy_fragment_0);
                load_kr(d_tile + 3, kr_copy_fragment_1);
              }
              barrier_wait(update_barrier_scope);
              if constexpr (ResidentState) {
                kda_k2_apply_resident_state_update(
                    delta_0, resident_state_ptr, lane,
                    pipeline * kValueStripe, d_tile, total_base, g_total);
                kda_k2_apply_resident_state_update(
                    delta_1, resident_state_ptr, lane,
                    pipeline * kValueStripe, d_tile + 1, total_base, g_total);
              } else {
                kda_k2_apply_state_update(
                    delta_0, mma16, item, lane, d_tile,
                    public_state_base, total_base, g_total, state,
                    state_store_ptr);
                kda_k2_apply_state_update(
                    delta_1, mma16, item, lane, d_tile + 1,
                    public_state_base, total_base, g_total, state,
                    state_store_ptr);
              }
            }
#else
            barrier_arrive(update_barrier_scope);
            copy(kr_copy, kr_source(_, _, _, 0), kr_copy_fragment_0);
            barrier_wait(update_barrier_scope);
            for (int d_tile = 0; d_tile < kKeyTiles; ++d_tile) {
              Tensor c_delta = make_identity_tensor(make_shape(_16{}, _16{}));
              auto delta_accumulator =
                  thr_mma16.partition_sg_fragment_C(c_delta);
              clear(delta_accumulator);
              if ((d_tile & 1) == 0) {
                reorder(kr_copy_fragment_0, kr_mma_fragment);
              } else {
                reorder(kr_copy_fragment_1, kr_mma_fragment);
              }
              barrier_arrive(update_barrier_scope);
              gemm(mma16, kr_mma_fragment, t_cr_b_u, delta_accumulator);
              gemm(mma16, kr_mma_fragment, t_cr_b_u_low, delta_accumulator);
              if (d_tile + 1 < kKeyTiles) {
                auto next_kr_tile = make_tensor(
                    make_gmem_ptr(k_restored + factor_base +
                        static_cast<int64_t>((d_tile + 1) * kChunk)),
                    make_layout(make_shape(_16{}, _16{}),
                                make_stride(_1{}, _128{})));
                auto next_kr_copy =
                    make_block_2d_copy_A(mma16, next_kr_tile);
                auto next_thread_kr_copy = next_kr_copy.get_slice(lane);
                auto next_kr_source =
                    next_thread_kr_copy.partition_S(g_kr);
                if ((d_tile & 1) == 0) {
                  copy(next_kr_copy, next_kr_source(_, _, _, 0),
                       kr_copy_fragment_1);
                } else {
                  copy(next_kr_copy, next_kr_source(_, _, _, 0),
                       kr_copy_fragment_0);
                }
              }
              barrier_wait(update_barrier_scope);
              if constexpr (ResidentState) {
                kda_k2_apply_resident_state_update(
                  delta_accumulator, resident_state_ptr, lane,
                    pipeline * kValueStripe, d_tile, total_base, g_total);
              } else {
                kda_k2_apply_state_update(
                    delta_accumulator, mma16, item, lane, d_tile,
                    public_state_base, total_base, g_total, state,
                  state_store_ptr);
              }
            }
#endif
          } else
#endif
          {
            for (int d_tile = 0; d_tile < kKeyTiles; ++d_tile) {
#if DEEPKLOX_KDA_K2_UPDATE_PREFETCH == 1
              if (d_tile + 1 < kKeyTiles) {
                auto next_kr = make_tensor(
                    make_gmem_ptr(k_restored + factor_base +
                        (d_tile + 1) * kChunk),
                    make_layout(make_shape(_16{}, _16{}),
                                make_stride(_1{}, _128{})));
                kda_prefetch_a_tiles<1>(next_kr, mma16, lane);
              }
#endif
              auto kr = make_tensor(
                  make_gmem_ptr(k_restored + factor_base + static_cast<int64_t>(d_tile * kChunk)),
                  make_layout(make_shape(_16{}, _16{}),
                              make_stride(_1{}, _128{})));
              Tensor c_delta = make_identity_tensor(make_shape(_16{}, _16{}));
              auto delta_accumulator =
                  thr_mma16.partition_sg_fragment_C(c_delta);
              kda_chunk_dpas_gemm_16_from_b_to_c_accumulator(
                  kr, t_cr_b_u, delta_accumulator, mma16, lane);
              kda_chunk_dpas_gemm_16_from_b_accumulate_c(
                  kr, t_cr_b_u_low, delta_accumulator, mma16, lane);
              if constexpr (ResidentState) {
                kda_k2_apply_resident_state_update(
                  delta_accumulator, resident_state_ptr, lane,
                    pipeline * kValueStripe, d_tile, total_base, g_total);
              } else {
                kda_k2_apply_state_update(
                    delta_accumulator, mma16, item, lane, d_tile,
                    public_state_base, total_base, g_total, state,
                  state_store_ptr);
              }
            }
          }
          if constexpr (ResidentState) {
            sycl::group_barrier(item.get_group());
          }
          if constexpr (CarryChunks == 2) {
            if ((chunk & 1) == 1 || chunk + 1 == chunk_count) {
              for (int linear = local_id; linear < kResidentRows * kHeadDim;
                   linear += kWorkgroupSize) {
                state[state_group_base + linear] = resident_state_ptr[linear];
              }
              sycl::group_barrier(item.get_group());
            }
          }
        }
    if constexpr (ResidentState && CarryChunks == 0) {
      for (int linear = local_id; linear < kResidentRows * kHeadDim;
           linear += kWorkgroupSize) {
        state[state_group_base + linear] = resident_state_ptr[linear];
      }
    }
  }
};

template <typename IndexT, int GrfSize>
void launch_kda_prefill_chunk_k2_128_kernel(
    sycl::queue& queue,
    const bfloat16_t* v,
    const IndexT* cu,
    const int32_t* tile_offsets,
    const IndexT* state_indices,
    const bfloat16_t* q_decayed,
    const bfloat16_t* k_decayed,
    const bfloat16_t* k_restored,
    const float* g_total,
    const float* beta_chunk,
    const bfloat16_t* inverse,
    const bfloat16_t* mqk,
    float* state,
    bfloat16_t* out,
    int tokens,
    int batch,
    int heads,
    int state_rows,
    int tile_capacity,
    bool use_update_fragment_pipeline) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  static constexpr int kValueStripe = DEEPKLOX_KDA_K2_VALUE_STRIPE;
  static constexpr int kSubgroupSize = 16;
  static constexpr int kValueTiles = 128 / kValueStripe;
  (void)tokens;

  const bool distribute_factor_prefetch =
      !env_flag_on("DEEPKLOX_KDA_DISABLE_XE3_STRIPED_FACTOR_PREFETCH");
#define DEEPKLOX_KDA_K2_FUNCTOR_ARGS \
  v, cu, tile_offsets, state_indices, q_decayed, k_decayed, k_restored, \
  g_total, beta_chunk, inverse, mqk, state, out, heads, \
    state_rows, tile_capacity, distribute_factor_prefetch
  const auto submit = [&](auto value_tiles_tag, auto resident_state_tag,
                          auto carry_chunks_tag) {
    constexpr int kValueTilesPerGroup = decltype(value_tiles_tag)::value;
    constexpr bool kResidentState = decltype(resident_state_tag)::value;
    constexpr int kCarryChunks = decltype(carry_chunks_tag)::value;
    static_assert(kValueTiles % kValueTilesPerGroup == 0);
    constexpr int kGroupsPerHead = kValueTiles / kValueTilesPerGroup;
    constexpr int kWorkgroupSize = kValueTilesPerGroup * kSubgroupSize;
    const sycl::nd_range<1> range(
        sycl::range<1>(static_cast<size_t>(batch) * heads * kGroupsPerHead *
                       kWorkgroupSize),
        sycl::range<1>(kWorkgroupSize));

      if (use_update_fragment_pipeline) {
        deepklox::nd_launch<
            KdaPrefillChunkK2Kernel<
                IndexT, GrfSize, kValueTilesPerGroup, true,
              kResidentState, kCarryChunks>>(
            queue, range,
            KdaPrefillChunkK2Functor<
                IndexT, GrfSize, kValueTilesPerGroup, true,
              kResidentState, kCarryChunks>{
                DEEPKLOX_KDA_K2_FUNCTOR_ARGS});
      } else {
        deepklox::nd_launch<
            KdaPrefillChunkK2ShortKernel<
                IndexT, GrfSize, kValueTilesPerGroup,
              kResidentState, kCarryChunks>>(
            queue, range,
            KdaPrefillChunkK2Functor<
                IndexT, GrfSize, kValueTilesPerGroup, false,
              kResidentState, kCarryChunks>{
                DEEPKLOX_KDA_K2_FUNCTOR_ARGS});
      }
  };
#undef DEEPKLOX_KDA_K2_FUNCTOR_ARGS

  if (env_flag_on("DEEPKLOX_KDA_XE3_PAIR_C16_CARRY")) {
    return submit(std::integral_constant<int, kValueTiles>{},
                  std::true_type{}, std::integral_constant<int, 2>{});
  }
  const bool disable_resident_k2_state =
      std::getenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE") == nullptr ||
      env_flag_on("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_K2_STATE");
  if (disable_resident_k2_state) {
    const char* stripes = std::getenv("DEEPKLOX_KDA_XE3_K2_STRIPES_PER_GROUP");
    if (stripes != nullptr) {
      const std::string value(stripes);
      if (value == "1") {
        return submit(std::integral_constant<int, 1>{}, std::false_type{},
          std::integral_constant<int, 0>{});
      }
      if (value == "2") {
        return submit(std::integral_constant<int, 2>{}, std::false_type{},
          std::integral_constant<int, 0>{});
      }
      if (value == "4") {
        return submit(std::integral_constant<int, 4>{}, std::false_type{},
          std::integral_constant<int, 0>{});
      }
      TORCH_CHECK(value == "8",
          "DEEPKLOX_KDA_XE3_K2_STRIPES_PER_GROUP must be 1, 2, 4, or 8");
    }
    return submit(
        std::integral_constant<int, kValueTiles>{}, std::false_type{},
      std::integral_constant<int, 0>{});
  }
  return submit(
      std::integral_constant<int, kValueTiles>{}, std::true_type{},
    std::integral_constant<int, 0>{});
}

template <typename InT, typename OutT, int GrfSize, int WorkgroupSize,
          typename IndexT, typename StateT>
void launch_kda_decode_fused_128_kernel(
    sycl::queue& queue, const InT* q_ptr, const InT* k_ptr, const OutT* v_ptr,
  const InT* g_ptr, const float* beta_ptr, const IndexT* idx_ptr,
    const float* a_log_ptr, const float* dt_bias_ptr, StateT* state_ptr,
    int64_t state_stride_0, OutT* out_ptr,
    int batch, int heads, int state_rows, float scale, bool has_lower_bound,
    float lower_bound, bool need_sigmoid, bool use_qk_l2norm) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  static_assert(WorkgroupSize >= 16 && WorkgroupSize <= 128);
  static_assert(WorkgroupSize % 16 == 0);
  static_assert(128 % WorkgroupSize == 0);

    struct Kernel {
      int heads;
      const IndexT* idx_ptr;
      int state_rows;
      OutT* out_ptr;
      const float* a_log_ptr;
      const InT* q_ptr;
      float scale;
      const InT* k_ptr;
      const InT* g_ptr;
      const float* dt_bias_ptr;
      bool has_lower_bound;
      float lower_bound;
      bool use_qk_l2norm;
      const float* beta_ptr;
      bool need_sigmoid;
      StateT* state_ptr;
      int64_t state_stride_0;
      const OutT* v_ptr;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<16>, DEEPKLOX_GRF_PROP(GrfSize),
            syclex::work_group_scratch_size(static_cast<size_t>(3 * 128) * sizeof(float))};
      }

      void operator()(sycl::nd_item<1> item) const {
          float* q_tile = deepklox::scratch_ptr<float>();
          float* k_tile = q_tile + 128;
          float* gate_tile = k_tile + 128;
          constexpr int kHeadDim = 128;
          const int group = static_cast<int>(item.get_group_linear_id());
          const int lid = static_cast<int>(item.get_local_linear_id());
          const int value_tiles = kHeadDim / WorkgroupSize;
          const int value_tile = group % value_tiles;
          const int head_group = group / value_tiles;
          const int b = head_group / heads;
          const int h_idx = head_group % heads;
          const int value = value_tile * WorkgroupSize + lid;
          const int64_t slot = idx_ptr[b];
          if (slot < 0 || slot >= state_rows) {
            out_ptr[static_cast<int64_t>(head_group) * kHeadDim + value] =
                static_cast<OutT>(0.0f);
            return;
          }

          const int64_t qk_base = static_cast<int64_t>(head_group) * kHeadDim;
          const int64_t state_base = slot * state_stride_0 +
              static_cast<int64_t>(h_idx) * kHeadDim * kHeadDim;
          const float a = sycl::native::exp(a_log_ptr[h_idx]);
          constexpr int kElems = kHeadDim / WorkgroupSize;
          float q_reg[kElems];
          float k_reg[kElems];
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            const int d = lid + e * WorkgroupSize;
            q_reg[e] = static_cast<float>(q_ptr[qk_base + d]);
            k_reg[e] = static_cast<float>(k_ptr[qk_base + d]);
            const float x = static_cast<float>(g_ptr[qk_base + d]) +
                dt_bias_ptr[h_idx * kHeadDim + d];
            gate_tile[d] = kda_decode_decay(a, x, has_lower_bound, lower_bound);
          }
          float q_mul = 1.0f;
          float k_mul = 1.0f;
          if (use_qk_l2norm) {
            kda_l2norm_qk_mul(q_reg, k_reg, 1.0f,
                              [&](float& q_sq, float& k_sq) {
                                q_sq = sycl::reduce_over_group(
                                    item.get_group(), q_sq,
                                    sycl::plus<float>{});
                                k_sq = sycl::reduce_over_group(
                                    item.get_group(), k_sq,
                                    sycl::plus<float>{});
                              },
                              q_mul, k_mul);
          }
          #pragma unroll
          for (int e = 0; e < kElems; ++e) {
            const int d = lid + e * WorkgroupSize;
            q_tile[d] = kda_no_fold(q_reg[e] * q_mul) * scale;
            k_tile[d] = k_reg[e] * k_mul;
          }
          sycl::group_barrier(item.get_group());
          const float beta_raw = beta_ptr[head_group];
          const float beta_value = need_sigmoid
              ? 1.0f / (1.0f + sycl::native::exp(-beta_raw)) : beta_raw;
          float state_registers[kHeadDim];
          float v_hat = 0.0f;
          #pragma unroll 8
          for (int d = 0; d < kHeadDim; ++d) {
            const int64_t state_index =
              state_base + static_cast<int64_t>(value) * kHeadDim + d;
            const float decayed = static_cast<float>(state_ptr[state_index]) * gate_tile[d];
            state_registers[d] = decayed;
            v_hat = sycl::fma(decayed, k_tile[d], v_hat);
          }
          const float delta = beta_value *
              (static_cast<float>(v_ptr[qk_base + value]) - v_hat);
          float output = 0.0f;
          #pragma unroll 8
          for (int d = 0; d < kHeadDim; ++d) {
            const float updated = sycl::fma(k_tile[d], delta, state_registers[d]);
            state_ptr[state_base + static_cast<int64_t>(value) * kHeadDim + d] =
                static_cast<StateT>(updated);
            output = sycl::fma(q_tile[d], updated, output);
          }
          out_ptr[qk_base + value] = static_cast<OutT>(output);
      }
    };
    deepklox::nd_launch<KdaDecodeFused128Kernel<
      InT, OutT, GrfSize, WorkgroupSize, IndexT, StateT>>(
        queue,
        sycl::nd_range<1>(
            sycl::range<1>(static_cast<size_t>(batch) * heads * 128),
            sycl::range<1>(WorkgroupSize)),
        Kernel{heads, idx_ptr, state_rows, out_ptr, a_log_ptr, q_ptr, scale,
               k_ptr, g_ptr, dt_bias_ptr, has_lower_bound, lower_bound,
               use_qk_l2norm, beta_ptr, need_sigmoid, state_ptr, state_stride_0,
               v_ptr});
}

// ---------------------------------------------------------------------------
// Row I/O for the lane<->key decode kernel. Lane L owns the contiguous keys
// [8 L, 8 L + 8) of a 128-element row, so the 16 lanes of a sub-group cover
// the row with adjacent 16-byte vector accesses. Rows must be 16-byte aligned.
//
// Every access is expressed as a sub-group-uniform row pointer plus a per-lane
// 32-bit byte offset, so the uniform part of the address is computed once on
// the scalar pipe and the per-lane part is a 32-bit add.  The inline-vISA
// variants carry the cache hints the compiler would otherwise drop.  Two LSC
// address forms are used: the per-lane 64-bit `flat[addr]:a64` (two GRFs of
// addresses) and the "scalar base + a32 offset" `flat(base)[off]:a32u` (one
// GRF; base declared uniform via "rw.u" so IGC feeds the send's scalar base
// register directly).  The a32u form is used only for the state rows of the
// single-wave `.st` band; every other access is a64.  The state helpers take
// an `A32` flag, which the kernel derives from the same band switch as the
// activation cache hint.
// ---------------------------------------------------------------------------
template <typename T>
inline const T* kda_decode_row_at(const T* row, uint32_t byte_off) {
  return reinterpret_cast<const T*>(
      reinterpret_cast<const char*>(row) + byte_off);
}

template <typename T>
inline T* kda_decode_row_at(T* row, uint32_t byte_off) {
  return reinterpret_cast<T*>(reinterpret_cast<char*>(row) + byte_off);
}

template <typename ElemT>
inline void kda_decode_load_row(const ElemT* row, uint32_t byte_off,
                                float (&dst)[8]) {
  if constexpr (std::is_same_v<ElemT, float>) {
    const auto* p = reinterpret_cast<const sycl::float4*>(
        kda_decode_row_at(row, byte_off));
    const sycl::float4 lo = p[0];
    const sycl::float4 hi = p[1];
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      dst[e] = lo[e];
      dst[4 + e] = hi[e];
    }
  } else {
    static_assert(sizeof(ElemT) == 2, "16-bit rows must be bfloat16");
    const auto& bits = *reinterpret_cast<const kda_state_u32v<4>*>(
        kda_decode_row_at(row, byte_off));
    kda_unpack_state8<ElemT>(bits, dst);
  }
}

template <typename StateT>
inline void kda_decode_store_row(StateT* row, uint32_t byte_off,
                                 const float (&src)[8]) {
  if constexpr (std::is_same_v<StateT, float>) {
    auto* p = reinterpret_cast<sycl::float4*>(kda_decode_row_at(row, byte_off));
    p[0] = sycl::float4(src[0], src[1], src[2], src[3]);
    p[1] = sycl::float4(src[4], src[5], src[6], src[7]);
  } else {
    static_assert(sizeof(StateT) == 2, "16-bit state must be bfloat16");
    sycl::ushort8 bits;
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      bits[e] = sycl::bit_cast<uint16_t>(static_cast<StateT>(src[e]));
    }
    *reinterpret_cast<sycl::ushort8*>(kda_decode_row_at(row, byte_off)) =
        bits;
  }
}

// State rows are read once and rewritten in place, so they bypass the caches
// they would only pollute (controls are L1.L2): loads stream through L1 and
// skip L2 (.st.uc), stores skip L1 and write back to L2 (.uc.wb). The a64
// store is the kda_state_load.h helper shared with MTP.
// Activation rows (q/k/g/dt_bias) are shared by every sub-group of the head.
// In the single-wave band all of them load the rows at once, so there is no
// L1 reuse: keep the rows in L2 (.ca) but stream them through L1 (.st) where
// they would only displace state.  With more waves the later sub-groups do
// hit them in L1, so StreamL1 = false takes the default-policy load.
template <bool StreamL1, typename ElemT>
inline void kda_decode_load_act_row(const ElemT* row, uint32_t byte_off,
                                    float (&dst)[8]) {
#if defined(__SYCL_DEVICE_ONLY__)
  if constexpr (StreamL1) {
    constexpr int kWords = 2 * sizeof(ElemT);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row) + byte_off;
    kda_state_u32v<kWords> data;
    asm volatile("{\nlsc_load.ugm.st.ca (M1, 16) %0:d32x%2 flat[%1]:a64 \n}\n"
                 : "=rw"(data)
                 : "rw"(addr), "P"(kWords)
                 : "memory");
    kda_unpack_state8<ElemT>(data, dst);
    return;
  }
#endif
  kda_decode_load_row(row, byte_off, dst);
}

template <bool A32, typename StateT>
inline void kda_decode_load_state_row(const StateT* row, uint32_t byte_off,
                                      float (&dst)[8]) {
#if defined(__SYCL_DEVICE_ONLY__)
  // Both forms load into one value and unpack once: routing the a64 form
  // through kda_load_state8 schedules the bf16 large-batch kernel worse.
  constexpr int kWords = 2 * sizeof(StateT);
  kda_state_u32v<kWords> data;
  if constexpr (A32) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(row);
    asm volatile("{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%3 flat(%1)[%2]:a32u \n}\n"
                 : "=rw"(data)
                 : "rw.u"(base), "rw"(byte_off), "P"(kWords)
                 : "memory");
  } else {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(row) + byte_off;
    asm volatile("{\nlsc_load.ugm.st.uc (M1, 16) %0:d32x%2 flat[%1]:a64 \n}\n"
                 : "=rw"(data)
                 : "rw"(addr), "P"(kWords)
                 : "memory");
  }
  kda_unpack_state8<StateT>(data, dst);
#else
  kda_load_state8(kda_decode_row_at(row, byte_off), dst);
#endif
}

template <bool A32, bool StoreUc, typename StateT>
inline void kda_decode_store_state_row(StateT* row, uint32_t byte_off,
                                       const float (&src)[8]) {
#if defined(__SYCL_DEVICE_ONLY__)
  constexpr int kWords = 2 * sizeof(StateT);
  kda_state_u32v<kWords> data;
  if constexpr (std::is_same_v<StateT, float>) {
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
      data[e] = sycl::bit_cast<uint32_t>(src[e]);
    }
  } else {
    static_assert(sizeof(StateT) == 2, "16-bit state must be bfloat16");
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
      const uint32_t lo =
          sycl::bit_cast<uint16_t>(static_cast<StateT>(src[static_cast<size_t>(2 * e)]));
      const uint32_t hi =
          sycl::bit_cast<uint16_t>(static_cast<StateT>(src[2 * e + 1]));
      data[e] = lo | (hi << 16);
    }
  }
  if constexpr (A32) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(row);
    if constexpr (StoreUc) {
      asm volatile("{\nlsc_store.ugm.uc.uc (M1, 16) flat(%1)[%2]:a32u %0:d32x%3 \n}\n"
                   ::"rw"(data), "rw.u"(base), "rw"(byte_off), "P"(kWords)
                   : "memory");
    } else {
      asm volatile("{\nlsc_store.ugm.uc.wb (M1, 16) flat(%1)[%2]:a32u %0:d32x%3 \n}\n"
                   ::"rw"(data), "rw.u"(base), "rw"(byte_off), "P"(kWords)
                   : "memory");
    }
  } else {
    constexpr KdaStateStore kPolicy =
        StoreUc ? KdaStateStore::kUcUc : KdaStateStore::kUcWb;
    kda_store_state_words<kPolicy, kWords>(
        reinterpret_cast<uintptr_t>(row) + byte_off, data);
  }
#else
  kda_decode_store_row(row, byte_off, src);
#endif
}

// Lane<->key decode for D = Dv = 128. The state slot keeps its [V, K]
// (key-contiguous) layout. Each SG16 owns RowsPerSg value rows; lane L holds
// keys [8 L, 8 L + 8) of every owned row, so each row is one contiguous
// 16-lane vector access. Per row:
//   s~ = s * gamma,  v^ = <s~, k^>,  y = <s~, q^>,
//   delta = beta (v - v^),  o = y + delta <k^, q^>,  s' = s~ + delta k^.
// The two row dot products are independent, so their reductions overlap.
// q/k/v/g/beta/out are read per token at a batch stride (e.g. views into a
// fused projection output); within a token, heads and features are dense.
template <typename InT, typename OutT, int GrfSize, int RowsPerSg,
          int SgPerWg, bool ActStreamL1, bool HasLowerBound, bool StateStoreUc,
          typename IndexT, typename StateT, typename BetaT>
void launch_kda_decode_lane_k_128_kernel(
    sycl::queue& queue, const InT* q_ptr, const InT* k_ptr, const OutT* v_ptr,
    const InT* g_ptr, const BetaT* beta_ptr, const IndexT* idx_ptr,
    const float* a_log_ptr, const float* dt_bias_ptr, StateT* state_ptr,
    int64_t state_stride_0, OutT* out_ptr, int64_t q_stride,
    int64_t k_stride, int64_t v_stride, int64_t g_stride,
    int64_t beta_stride, int64_t out_stride, int batch, int heads,
    int state_rows, float scale, float lower_bound, bool need_sigmoid,
    bool use_qk_l2norm) {
  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;
  // static constexpr: never captured, so host and device lambda layouts match.
  static constexpr int kHeadDim = 128;
  static constexpr int kSgSize = 16;
  static constexpr int kLaneElems = kHeadDim / kSgSize;
  static constexpr int kRowsPerWg = RowsPerSg * SgPerWg;
  static_assert(RowsPerSg >= 1 && RowsPerSg <= kSgSize);
  static_assert(kHeadDim % kRowsPerWg == 0);
  static_assert(sizeof(InT) == 2, "q/k/g must be bfloat16");
  static_assert(std::is_same_v<StateT, float> || sizeof(StateT) == 2,
                "state must be float32 or bfloat16");
  static constexpr int kWgPerHead = kHeadDim / kRowsPerWg;
  static constexpr int kWgSize = kSgSize * SgPerWg;
  // The transposed sum trades more ALU instructions for a dependency chain
  // roughly a third as long.  That wins for the 2-row instance, which runs
  // latency-bound with at most one sub-group per EU (B*H <= 32), and loses
  // for the issue-bound larger-row instances.
  static constexpr bool kSegRed = RowsPerSg <= 2;
  static constexpr bool kStateA32 = true;

    struct Kernel {
      const IndexT* idx_ptr;
      int state_rows;
      OutT* out_ptr;
      StateT* state_ptr;
      int64_t state_stride_0;
      const InT* q_ptr;
      const InT* k_ptr;
      const InT* g_ptr;
      const float* dt_bias_ptr;
      const OutT* v_ptr;
      const BetaT* beta_ptr;
      const float* a_log_ptr;
      int64_t q_stride;
      int64_t k_stride;
      int64_t v_stride;
      int64_t g_stride;
      int64_t beta_stride;
      int64_t out_stride;
      float scale;
      bool use_qk_l2norm;
      float lower_bound;
      bool need_sigmoid;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<kSgSize>, DEEPKLOX_GRF_PROP(GrfSize)};
      }

      void operator()(sycl::nd_item<2> item) const {
          const auto sg = item.get_sub_group();
          const int lane = static_cast<int>(sg.get_local_linear_id());
          const int sg_id = static_cast<int>(sg.get_group_linear_id());
          // 2-D grid (sequence, head * row tile): the sequence/head split comes
          // from the group ids, so the entry chain has no runtime division by
          // `heads`.
          const int b = static_cast<int>(item.get_group(0));
          const int head_tile = static_cast<int>(item.get_group(1));
          const int h_idx = head_tile / kWgPerHead;
          const int row_tile = head_tile % kWgPerHead;
          const int v0 = row_tile * kRowsPerWg + sg_id * RowsPerSg;
          // Token offsets are int32: the host admits this kernel only when
          // (B - 1) * stride(0) + H * D fits (see `token_rows` in
          // kda_decode_fwd), and a 64-bit head_vec would turn every
          // q/k/g/v/out address into an int64 add and the activation sends
          // into 2-GRF a64 offsets.  The state row offset is formed once per
          // sub-group and stays int64: the pool can exceed 2^31 elements.
          const int head_vec = h_idx * kHeadDim;
          const int q_off = b * static_cast<int>(q_stride);
          const int k_off = b * static_cast<int>(k_stride);
          const int g_off = b * static_cast<int>(g_stride);
          const int v_off = b * static_cast<int>(v_stride);
          const int beta_off = b * static_cast<int>(beta_stride);
          const int out_off = b * static_cast<int>(out_stride);
          OutT* const out_row = out_ptr + out_off + head_vec + v0;
          const int64_t slot = static_cast<int64_t>(idx_ptr[b]);
          if (slot < 0 || slot >= state_rows) {
            if (lane < RowsPerSg) {
              out_row[lane] = static_cast<OutT>(0.0f);
            }
            return;
          }

          StateT* const rows = state_ptr + slot * state_stride_0 +
              static_cast<int64_t>(head_vec + v0) * kHeadDim;

          // Per-lane byte offsets into a 128-element row (uniform pointer +
          // a32 offset, see the row I/O helpers).
          const uint32_t act_off = static_cast<uint32_t>(lane) *
              (kLaneElems * sizeof(InT));
          const uint32_t dt_off = static_cast<uint32_t>(lane) *
              (kLaneElems * sizeof(float));
          const uint32_t st_off = static_cast<uint32_t>(lane) *
              (kLaneElems * sizeof(StateT));
          constexpr uint32_t kStateRowBytes = kHeadDim * sizeof(StateT);

          // State traffic dominates: issue the row loads first.
          float s[RowsPerSg][kLaneElems];
          #pragma unroll
          for (int i = 0; i < RowsPerSg; ++i) {
            kda_decode_load_state_row<kStateA32>(
                rows, st_off + i * kStateRowBytes, s[i]);
          }

          float q[kLaneElems];
          float k[kLaneElems];
          float g[kLaneElems];
          float dt[kLaneElems];
          kda_decode_load_act_row<ActStreamL1>(q_ptr + q_off + head_vec,
                                               act_off, q);
          kda_decode_load_act_row<ActStreamL1>(k_ptr + k_off + head_vec,
                                               act_off, k);
          kda_decode_load_act_row<ActStreamL1>(g_ptr + g_off + head_vec,
                                               act_off, g);
          kda_decode_load_act_row<ActStreamL1>(dt_bias_ptr + head_vec,
                                               dt_off, dt);
          const OutT* const v_row = v_ptr + v_off + head_vec + v0;
          float v_in[RowsPerSg];
          #pragma unroll
          for (int i = 0; i < RowsPerSg; ++i) {
            v_in[i] = static_cast<float>(v_row[i]);
          }
          const float beta_raw =
              static_cast<float>(beta_ptr[beta_off + h_idx]);
          const float a = sycl::native::exp(a_log_ptr[h_idx]);

          // The single-wave band computes the decay of a bf16 state ahead of
          // the l2norm reductions; the other cases compute it in the k.q loop.
          constexpr bool kGammaAhead =
              ActStreamL1 && !std::is_same_v<StateT, float>;
          // q is normalized before scale is applied (see kda_l2norm_qk). The
          // single-wave bands keep that ordered form in the k.q loop, where it
          // schedules better; the multi-wave band uses one multiply when
          // q_mul * scale is itself a normal float.
          constexpr bool kOrderedQ = ActStreamL1 || RowsPerSg == 2;
          float gamma[kLaneElems];
          if constexpr (kGammaAhead) {
            #pragma unroll
            for (int e = 0; e < kLaneElems; ++e) {
              gamma[e] = kda_decode_decay(a, g[e] + dt[e], HasLowerBound,
                                          lower_bound);
            }
          }

          float q_mul = 1.0f;
          float k_mul = 1.0f;
          if (use_qk_l2norm) {
            kda_l2norm_qk_mul(q, k, 1.0f, [&](float& q_sq, float& k_sq) {
              if constexpr (kSegRed) {
                kda_reduce::qk_norm_sums<kSgSize>(sg, lane, q_sq, k_sq);
              } else {
                q_sq = sycl::reduce_over_group(sg, q_sq, sycl::plus<float>{});
                k_sq = sycl::reduce_over_group(sg, k_sq, sycl::plus<float>{});
              }
            }, q_mul, k_mul);
          }

          if constexpr (!kOrderedQ) {
            const float q_scale = q_mul * scale;
            if (sycl::isnormal(q_scale)) {
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                q[e] *= q_scale;
              }
            } else {
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                q[e] = kda_no_fold(q[e] * q_mul) * scale;
              }
            }
          }
          float kq = 0.0f;
          #pragma unroll
          for (int e = 0; e < kLaneElems; ++e) {
            if constexpr (kOrderedQ) {
              q[e] = kda_no_fold(q[e] * q_mul) * scale;
            }
            k[e] *= k_mul;
            kq = sycl::fma(k[e], q[e], kq);
            if constexpr (!kGammaAhead) {
              gamma[e] = kda_decode_decay(a, g[e] + dt[e], HasLowerBound,
                                          lower_bound);
            }
          }

          const float beta_value = need_sigmoid
              ? 1.0f / (1.0f + sycl::native::exp(-beta_raw)) : beta_raw;
          float out_lane = 0.0f;
          if constexpr (kSegRed) {
            float v_hat[RowsPerSg];
            float y[RowsPerSg];
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              v_hat[i] = 0.0f;
              y[i] = 0.0f;
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                s[i][e] *= gamma[e];
                v_hat[i] = sycl::fma(s[i][e], k[e], v_hat[i]);
                y[i] = sycl::fma(s[i][e], q[e], y[i]);
              }
            }
            // Reduce kq, v_hat[0..R), y[0..R) together: value j ends up in
            // lane(s) j * kLanesPerVal.  Then broadcast kq and the R deltas
            // (needed by every lane for the state update) and gather the R
            // outputs to lanes 0..R-1 with one shuffle.
            constexpr int kNumRed = 1 + 2 * RowsPerSg;
            static_assert(kNumRed <= kSgSize);
            constexpr int kP = kNumRed <= 8 ? 8 : 16;
            constexpr int kLanesPerVal = kSgSize / kP;
            float red[kP];
            red[0] = kq;
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              red[1 + i] = v_hat[i];
              red[1 + RowsPerSg + i] = y[i];
            }
            #pragma unroll
            for (int j = kNumRed; j < kP; ++j) {
              red[j] = 0.0f;
            }
            const float mine =
                kda_reduce::sg_transpose_sum<kP, 8>(sg, lane, red);
            const float kq_all = sycl::group_broadcast(sg, mine, 0u);
            float delta[RowsPerSg];
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              const float d_i = beta_value * (v_in[i] - mine);
              delta[i] = sycl::group_broadcast(
                  sg, d_i, static_cast<unsigned>((1 + i) * kLanesPerVal));
            }
            float o_mine = 0.0f;
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              const int y_owner = (1 + RowsPerSg + i) * kLanesPerVal;
              o_mine = lane == y_owner ? sycl::fma(delta[i], kq_all, mine)
                                       : o_mine;
            }
            const int src = lane < RowsPerSg
                ? (1 + RowsPerSg + lane) * kLanesPerVal : 0;
            out_lane = sycl::select_from_group(
                sg, o_mine, static_cast<unsigned>(src));
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                s[i][e] = sycl::fma(k[e], delta[i], s[i][e]);
              }
              kda_decode_store_state_row<kStateA32, StateStoreUc>(
                  rows, st_off + i * kStateRowBytes, s[i]);
            }
          } else {
            kq = sycl::reduce_over_group(sg, kq, sycl::plus<float>{});
            float v_hat[RowsPerSg];
            float y[RowsPerSg];
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              v_hat[i] = 0.0f;
              y[i] = 0.0f;
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                s[i][e] *= gamma[e];
                v_hat[i] = sycl::fma(s[i][e], k[e], v_hat[i]);
                y[i] = sycl::fma(s[i][e], q[e], y[i]);
              }
            }
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              v_hat[i] =
                  sycl::reduce_over_group(sg, v_hat[i], sycl::plus<float>{});
              y[i] = sycl::reduce_over_group(sg, y[i], sycl::plus<float>{});
            }
            #pragma unroll
            for (int i = 0; i < RowsPerSg; ++i) {
              const float delta = beta_value * (v_in[i] - v_hat[i]);
              const float o = sycl::fma(delta, kq, y[i]);
              out_lane = lane == i ? o : out_lane;
              #pragma unroll
              for (int e = 0; e < kLaneElems; ++e) {
                s[i][e] = sycl::fma(k[e], delta, s[i][e]);
              }
              kda_decode_store_state_row<kStateA32, StateStoreUc>(
                  rows, st_off + i * kStateRowBytes, s[i]);
            }
          }
          if (lane < RowsPerSg) {
            out_row[lane] = static_cast<OutT>(out_lane);
          }
      }
    };
    deepklox::nd_launch<KdaDecodeLaneK128Kernel<
        InT, OutT, GrfSize, RowsPerSg, SgPerWg, ActStreamL1, HasLowerBound,
        StateStoreUc, IndexT, StateT, BetaT>>(
        queue,
        sycl::nd_range<2>(
            sycl::range<2>(static_cast<size_t>(batch),
                           static_cast<size_t>(heads) * kWgPerHead * kWgSize),
            sycl::range<2>(1, kWgSize)),
        Kernel{idx_ptr, state_rows, out_ptr, state_ptr, state_stride_0,
               q_ptr, k_ptr, g_ptr, dt_bias_ptr, v_ptr, beta_ptr, a_log_ptr,
               q_stride, k_stride, v_stride, g_stride, beta_stride,
               out_stride, scale, use_qk_l2norm, lower_bound, need_sigmoid});
}

} // namespace

namespace FLASH_NAMESPACE {

namespace {

// DeepKloX Xe3 prefill fuses preparation, W/U construction, and the sequential
// carry under one sequence/head owner. The staged kernels remain available for
// decay-range checks that require a host decision after preparation.

using namespace cute;

namespace activation {

CUTE_DEVICE float softplus(float value) {
  const float saturated =
      sycl::native::log(1.0f + sycl::native::exp(value));
  return value < 20.0f ? saturated : value;
}

CUTE_DEVICE float sigmoid(float value) {
  return sycl::native::recip(1.0f + sycl::native::exp(-value));
}

CUTE_DEVICE float beta_from_logit(float raw_beta) {
  return sigmoid(raw_beta);
}

CUTE_DEVICE float log_gate(
    float value, float head_a, float lower_bound) {
  return lower_bound < 0.0f
      ? lower_bound * sigmoid(-head_a * value)
      : head_a * softplus(value);
}

} // namespace activation

namespace mma_helpers {

using ::mma_helpers::store_accumulator_to_slm_packed;

template <int KTileCount, class ATensor, class TiledMMA>
CUTE_DEVICE void prefetch_a(
    ATensor const& A,
    int wg_m,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  Tensor cA = make_identity_tensor(A.shape());
  Tensor gA = local_tile(
      cA, select<0, 2>(mma.tile_mnk()), make_coord(wg_m, _));
  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto pAgA = prefetch_a.get_slice(local_id).partition_S(gA);
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < KTileCount; ++k_tile) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile));
  }
}

template <int KTileCount, class BTensor, class TiledMMA>
CUTE_DEVICE void prefetch_b(
    BTensor const& B,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  Tensor cB = make_identity_tensor(B.shape());
  Tensor gB = local_tile(
      cB, select<1, 2>(mma.tile_mnk()), make_coord(wg_n, _));
  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto pBgB = prefetch_b.get_slice(local_id).partition_S(gB);
  CUTE_UNROLL
  for (int k_tile = 0; k_tile < KTileCount; ++k_tile) {
    prefetch(prefetch_b, pBgB(_, _, _, k_tile));
  }
}

template <
    SPIRVScope barrier_scope = ScopeWorkgroup,
    class ATensor,
    class BTensor,
    class SGCTensor,
    class TiledMMA>
CUTE_DEVICE void run_gemm(
    ATensor const& A,
    BTensor const& B,
    SGCTensor& tCrC,
    int wg_m,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = item.get_local_linear_id() % cute::size(mma);

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_prefetch_a = prefetch_a.get_slice(local_id);
  auto thr_prefetch_b = prefetch_b.get_slice(local_id);
  auto pAgA = thr_prefetch_a.partition_S(gA);
  auto pBgB = thr_prefetch_b.partition_S(gB);

  constexpr int prefetch_distance = 3;
  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  int k_tile_prefetch = 0;
  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_distance; ++k_tile_prefetch) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }

  for (int k_tile = 0; k_tile < k_tile_count;
       ++k_tile, ++k_tile_prefetch) {
    barrier_arrive(barrier_scope);
    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }
    reorder(tArA, tCrA);
    reorder(tBrB, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC);
    barrier_wait(barrier_scope);
  }
}

  template <class ATensor, class BTensor, class SGCTensor, class TiledMMA>
  CUTE_DEVICE void run_gemm_single_k(
    ATensor const& A,
    BTensor const& B,
    SGCTensor& accumulator,
    int wg_m,
    int wg_n,
    TiledMMA const& mma) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int local_id = item.get_local_linear_id() % cute::size(mma);
    auto wg_tile = mma.tile_mnk();
    Tensor cA = make_identity_tensor(A.shape());
    Tensor cB = make_identity_tensor(B.shape());
    Tensor gA = local_tile(
        cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
    Tensor gB = local_tile(
        cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
    auto copy_a = get_block_2d_copy_A<void>(mma, A);
    auto copy_b = get_block_2d_copy_B<void>(mma, B);
    auto thread_mma = mma.get_slice(local_id);
    auto thread_copy_a = copy_a.get_slice(local_id);
    auto thread_copy_b = copy_b.get_slice(local_id);
    auto mma_a = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto mma_b = thread_mma.partition_sg_fragment_B(gB(_, _, 0));
    auto loaded_a = thread_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto loaded_b = thread_copy_b.partition_sg_fragment_D(gB(_, _, 0));
    Tensor source_a = thread_copy_a.partition_S(gA);
    Tensor source_b = thread_copy_b.partition_S(gB);

    barrier_arrive(ScopeWorkgroup);
    copy(copy_a, source_a(_, _, _, 0), loaded_a);
    copy(copy_b, source_b(_, _, _, 0), loaded_b);
    reorder(loaded_a, mma_a);
    reorder(loaded_b, mma_b);
    cute::gemm(mma, mma_a, mma_b, accumulator);
    barrier_wait(ScopeWorkgroup);
  }

  template <
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
  CUTE_DEVICE void run_fused_b_gemm_single_k(
    ATensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    SGCTensor1& accumulator1,
    SGCTensor2& accumulator2,
    TiledMMA const& mma) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int local_id = item.get_local_linear_id() % cute::size(mma);
    auto wg_tile = mma.tile_mnk();
    Tensor cA = make_identity_tensor(A.shape());
    Tensor cB1 = make_identity_tensor(B1.shape());
    Tensor cB2 = make_identity_tensor(B2.shape());
    Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(0, _));
    Tensor gB1 = local_tile(
      cB1, select<1, 2>(wg_tile), make_coord(0, _));
    Tensor gB2 = local_tile(
      cB2, select<1, 2>(wg_tile), make_coord(0, _));
    auto copy_a = get_block_2d_copy_A<void>(mma, A);
    auto copy_b1 = get_block_2d_copy_B<void>(mma, B1);
    auto copy_b2 = get_block_2d_copy_B<void>(mma, B2);
    auto thread_mma = mma.get_slice(local_id);
    auto thread_copy_a = copy_a.get_slice(local_id);
    auto thread_copy_b1 = copy_b1.get_slice(local_id);
    auto thread_copy_b2 = copy_b2.get_slice(local_id);
    auto mma_a = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto mma_b = thread_mma.partition_sg_fragment_B(gB1(_, _, 0));
    auto loaded_a = thread_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    auto loaded_b1 = thread_copy_b1.partition_sg_fragment_D(gB1(_, _, 0));
    auto loaded_b2 = thread_copy_b2.partition_sg_fragment_D(gB2(_, _, 0));
    Tensor source_a = thread_copy_a.partition_S(gA);
    Tensor source_b1 = thread_copy_b1.partition_S(gB1);
    Tensor source_b2 = thread_copy_b2.partition_S(gB2);

    barrier_arrive(ScopeWorkgroup);
    copy(copy_a, source_a(_, _, _, 0), loaded_a);
    copy(copy_b1, source_b1(_, _, _, 0), loaded_b1);
    copy(copy_b2, source_b2(_, _, _, 0), loaded_b2);
    reorder(loaded_a, mma_a);
    reorder(loaded_b1, mma_b);
    cute::gemm(mma, mma_a, mma_b, accumulator1);
    reorder(loaded_b2, mma_b);
    cute::gemm(mma, mma_a, mma_b, accumulator2);
    barrier_wait(ScopeWorkgroup);
  }

template <class SlmTensor, class ReferenceCopy>
CUTE_HOST_DEVICE auto make_workgroup_slm_copy(
    SlmTensor const&,
    ReferenceCopy const&) {
  // The two-argument make_slm_copy covers one subgroup; preserve the block
  // copy's full workgroup mapping so all eight subgroups use disjoint tiles.
  using Element = typename SlmTensor::value_type;
  using CopyAtom = Copy_Atom<UniversalCopy<Element>, Element>;
  using CopyTiler = typename ReferenceCopy::Tiler_MN;
  using CopyLayout = typename ReferenceCopy::TiledLayout_TV;
  return TiledCopy<CopyAtom, CopyLayout, CopyTiler>{};
}

template <class SGCTensor, class SlmTensor, class TiledMMA>
CUTE_DEVICE void store_accumulator_to_slm(
    SGCTensor const& accumulator,
    SlmTensor& destination,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  Tensor destination_identity = make_identity_tensor(destination.shape());
  Tensor destination_tile = local_tile(
      destination_identity,
      mma.tile_mnk(),
      make_coord(0, 0, 0),
      Step<_1, _1, X>{});
  using Element = typename SlmTensor::value_type;
  auto destination_proxy = make_tensor(
      make_gmem_ptr(static_cast<Element*>(nullptr)), destination.layout());
  auto reference_copy = get_block_2d_copy_D<void>(mma, destination_proxy);
  auto reference_thread = reference_copy.get_slice(local_id);
  auto reference_fragment =
      reference_thread.partition_sg_fragment_S(destination_tile);
  auto slm_store = make_workgroup_slm_copy(destination, reference_copy);
  auto thread_store = slm_store.get_slice(local_id);
  auto source = thread_store.retile_S(reference_fragment);
  auto target = thread_store.partition_D(destination);
  reorder(accumulator, reference_fragment);
  copy(slm_store, source, target);
}

template <class ASlmTensor, class BTensor, class SGCTensor, class TiledMMA>
CUTE_DEVICE void run_gemm_slm_a(
    ASlmTensor const& A,
    BTensor const& B,
    SGCTensor& accumulator,
    int wg_m,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor a_tile = local_tile(
      A, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  auto thread_mma = mma.get_slice(local_id);
  auto a_fragment = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto b_fragment = thread_mma.partition_sg_fragment_B(gB(_, _, 0));
    using AElement = typename ASlmTensor::value_type;
    auto a_proxy = make_tensor(
      make_gmem_ptr(static_cast<AElement*>(nullptr)), A.layout());
    auto reference_a_copy = get_block_2d_copy_A<void>(mma, a_proxy);
    auto reference_a_thread = reference_a_copy.get_slice(local_id);
    auto a_loaded =
      reference_a_thread.partition_sg_fragment_D(gA(_, _, 0));
    auto slm_load =
      make_workgroup_slm_copy(A, reference_a_copy);
  auto thread_slm_load = slm_load.get_slice(local_id);
  auto a_source = thread_slm_load.partition_S(a_tile);
    auto a_destination = thread_slm_load.retile_D(a_loaded);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thread_copy_b = copy_b.get_slice(local_id);
  auto b_source = thread_copy_b.partition_S(gB);
  auto b_loaded = thread_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(slm_load, a_source(_, _, _, k_tile), a_destination);
    copy(copy_b, b_source(_, _, _, k_tile), b_loaded);
    reorder(a_loaded, a_fragment);
    reorder(b_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator);
    barrier_wait(ScopeWorkgroup);
  }
}

template <
    class ASlmTensor,
    class B1Tensor,
    class B2Tensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
CUTE_DEVICE void run_fused_b_gemm_slm_a(
    ASlmTensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    SGCTensor1& accumulator1,
    SGCTensor2& accumulator2,
    int wg_m,
    int wg_n1,
    int wg_n2,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB1 = make_identity_tensor(B1.shape());
  Tensor cB2 = make_identity_tensor(B2.shape());
  Tensor a_tile = local_tile(
      A, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB1 = local_tile(
      cB1, select<1, 2>(wg_tile), make_coord(wg_n1, _));
  Tensor gB2 = local_tile(
      cB2, select<1, 2>(wg_tile), make_coord(wg_n2, _));
  auto thread_mma = mma.get_slice(local_id);
  auto a_fragment = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto b_fragment = thread_mma.partition_sg_fragment_B(gB1(_, _, 0));
    using AElement = typename ASlmTensor::value_type;
    auto a_proxy = make_tensor(
      make_gmem_ptr(static_cast<AElement*>(nullptr)), A.layout());
    auto reference_a_copy = get_block_2d_copy_A<void>(mma, a_proxy);
    auto reference_a_thread = reference_a_copy.get_slice(local_id);
    auto a_loaded =
      reference_a_thread.partition_sg_fragment_D(gA(_, _, 0));
    auto slm_load =
      make_workgroup_slm_copy(A, reference_a_copy);
  auto thread_slm_load = slm_load.get_slice(local_id);
  auto a_source = thread_slm_load.partition_S(a_tile);
    auto a_destination = thread_slm_load.retile_D(a_loaded);
  auto copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto copy_b2 = get_block_2d_copy_B<void>(mma, B2);
  auto thread_copy_b1 = copy_b1.get_slice(local_id);
  auto thread_copy_b2 = copy_b2.get_slice(local_id);
  auto b1_source = thread_copy_b1.partition_S(gB1);
  auto b2_source = thread_copy_b2.partition_S(gB2);
  auto b1_loaded = thread_copy_b1.partition_sg_fragment_D(gB1(_, _, 0));
  auto b2_loaded = thread_copy_b2.partition_sg_fragment_D(gB2(_, _, 0));

  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(slm_load, a_source(_, _, _, k_tile), a_destination);
    copy(copy_b1, b1_source(_, _, _, k_tile), b1_loaded);
    copy(copy_b2, b2_source(_, _, _, k_tile), b2_loaded);
    reorder(a_loaded, a_fragment);
    reorder(b1_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator1);
    reorder(b2_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator2);
    barrier_wait(ScopeWorkgroup);
  }
}

  template <
    class ASlmTensor,
    class B1SlmTensor,
    class B2Tensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
  CUTE_DEVICE void run_fused_b_gemm_slm_ab1(
    ASlmTensor const& A,
    B1SlmTensor const& B1,
    B2Tensor const& B2,
    SGCTensor1& accumulator1,
    SGCTensor2& accumulator2,
    int wg_m,
    int wg_n1,
    int wg_n2,
    TiledMMA const& mma) {
    auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int local_id = item.get_local_linear_id() % cute::size(mma);
    auto wg_tile = mma.tile_mnk();
    Tensor cA = make_identity_tensor(A.shape());
    Tensor cB1 = make_identity_tensor(B1.shape());
    Tensor cB2 = make_identity_tensor(B2.shape());
    Tensor a_tile = local_tile(
      A, select<0, 2>(wg_tile), make_coord(wg_m, _));
    Tensor b1_tile = local_tile(
      B1, select<1, 2>(wg_tile), make_coord(wg_n1, _));
    Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
    Tensor gB1 = local_tile(
      cB1, select<1, 2>(wg_tile), make_coord(wg_n1, _));
    Tensor gB2 = local_tile(
      cB2, select<1, 2>(wg_tile), make_coord(wg_n2, _));
    auto thread_mma = mma.get_slice(local_id);
    auto a_fragment = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
    auto b_fragment = thread_mma.partition_sg_fragment_B(gB1(_, _, 0));

    using AElement = typename ASlmTensor::value_type;
    auto a_proxy = make_tensor(
      make_gmem_ptr(static_cast<AElement*>(nullptr)), A.layout());
    auto reference_a_copy = get_block_2d_copy_A<void>(mma, a_proxy);
    auto reference_a_thread = reference_a_copy.get_slice(local_id);
    auto a_loaded = reference_a_thread.partition_sg_fragment_D(gA(_, _, 0));
    auto a_slm_load = make_workgroup_slm_copy(A, reference_a_copy);
    auto thread_a_slm_load = a_slm_load.get_slice(local_id);
    auto a_source = thread_a_slm_load.partition_S(a_tile);
    auto a_destination = thread_a_slm_load.retile_D(a_loaded);

    using B1Element = typename B1SlmTensor::value_type;
    auto b1_proxy = make_tensor(
      make_gmem_ptr(static_cast<B1Element*>(nullptr)), B1.layout());
    auto reference_b1_copy = get_block_2d_copy_B<void>(mma, b1_proxy);
    auto reference_b1_thread = reference_b1_copy.get_slice(local_id);
    auto b1_loaded =
      reference_b1_thread.partition_sg_fragment_D(gB1(_, _, 0));
    auto b1_slm_load = make_workgroup_slm_copy(B1, reference_b1_copy);
    auto thread_b1_slm_load = b1_slm_load.get_slice(local_id);
    auto b1_source = thread_b1_slm_load.partition_S(b1_tile);
    auto b1_destination = thread_b1_slm_load.retile_D(b1_loaded);

    auto copy_b2 = get_block_2d_copy_B<void>(mma, B2);
    auto thread_copy_b2 = copy_b2.get_slice(local_id);
    auto b2_source = thread_copy_b2.partition_S(gB2);
    auto b2_loaded = thread_copy_b2.partition_sg_fragment_D(gB2(_, _, 0));

    const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
    for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(a_slm_load, a_source(_, _, _, k_tile), a_destination);
    copy(b1_slm_load, b1_source(_, _, _, k_tile), b1_destination);
    copy(copy_b2, b2_source(_, _, _, k_tile), b2_loaded);
    reorder(a_loaded, a_fragment);
    reorder(b1_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator1);
    reorder(b2_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator2);
    barrier_wait(ScopeWorkgroup);
    }
  }

template <class ATensor, class BSlmTensor, class SGCTensor, class TiledMMA>
CUTE_DEVICE void run_gemm_slm_b(
    ATensor const& A,
    BSlmTensor const& B,
    SGCTensor& accumulator,
    int wg_m,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor b_tile = local_tile(
      B, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  auto thread_mma = mma.get_slice(local_id);
  auto a_fragment = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto b_fragment = thread_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto thread_copy_a = copy_a.get_slice(local_id);
  auto a_source = thread_copy_a.partition_S(gA);
  auto a_loaded = thread_copy_a.partition_sg_fragment_D(gA(_, _, 0));
    using BElement = typename BSlmTensor::value_type;
    auto b_proxy = make_tensor(
      make_gmem_ptr(static_cast<BElement*>(nullptr)), B.layout());
    auto reference_b_copy = get_block_2d_copy_B<void>(mma, b_proxy);
    auto reference_b_thread = reference_b_copy.get_slice(local_id);
    auto b_loaded =
      reference_b_thread.partition_sg_fragment_D(gB(_, _, 0));
    auto slm_load =
      make_workgroup_slm_copy(B, reference_b_copy);
  auto thread_slm_load = slm_load.get_slice(local_id);
  auto b_source = thread_slm_load.partition_S(b_tile);
    auto b_destination = thread_slm_load.retile_D(b_loaded);

  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(copy_a, a_source(_, _, _, k_tile), a_loaded);
    copy(slm_load, b_source(_, _, _, k_tile), b_destination);
    reorder(a_loaded, a_fragment);
    reorder(b_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator);
    barrier_wait(ScopeWorkgroup);
  }
}

template <
    class ASlmTensor,
    class BSlmTensor,
    class SGCTensor,
    class TiledMMA>
CUTE_DEVICE void run_gemm_slm_ab(
    ASlmTensor const& A,
    BSlmTensor const& B,
    SGCTensor& accumulator,
    int wg_m,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  auto wg_tile = mma.tile_mnk();
  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor a_tile = local_tile(
      A, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor b_tile = local_tile(
      B, select<1, 2>(wg_tile), make_coord(wg_n, _));
  Tensor gA = local_tile(
      cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  auto thread_mma = mma.get_slice(local_id);
  auto a_fragment = thread_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto b_fragment = thread_mma.partition_sg_fragment_B(gB(_, _, 0));
    using AElement = typename ASlmTensor::value_type;
    using BElement = typename BSlmTensor::value_type;
    auto a_proxy = make_tensor(
      make_gmem_ptr(static_cast<AElement*>(nullptr)), A.layout());
    auto b_proxy = make_tensor(
      make_gmem_ptr(static_cast<BElement*>(nullptr)), B.layout());
    auto reference_a_copy = get_block_2d_copy_A<void>(mma, a_proxy);
    auto reference_b_copy = get_block_2d_copy_B<void>(mma, b_proxy);
    auto reference_a_thread = reference_a_copy.get_slice(local_id);
    auto reference_b_thread = reference_b_copy.get_slice(local_id);
    auto a_loaded =
      reference_a_thread.partition_sg_fragment_D(gA(_, _, 0));
    auto b_loaded =
      reference_b_thread.partition_sg_fragment_D(gB(_, _, 0));
    auto a_slm_load =
      make_workgroup_slm_copy(A, reference_a_copy);
    auto b_slm_load =
      make_workgroup_slm_copy(B, reference_b_copy);
  auto thread_a_slm_load = a_slm_load.get_slice(local_id);
  auto thread_b_slm_load = b_slm_load.get_slice(local_id);
  auto a_source = thread_a_slm_load.partition_S(a_tile);
  auto b_source = thread_b_slm_load.partition_S(b_tile);
  auto a_destination = thread_a_slm_load.retile_D(a_loaded);
  auto b_destination = thread_b_slm_load.retile_D(b_loaded);

  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    copy(a_slm_load, a_source(_, _, _, k_tile), a_destination);
    copy(b_slm_load, b_source(_, _, _, k_tile), b_destination);
    reorder(a_loaded, a_fragment);
    reorder(b_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator);
  }
}

template <
    class A1SlmTensor,
    class A2Tensor,
    class BTensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
CUTE_DEVICE void run_fused_a_gemm_slm_a1(
    A1SlmTensor const& A1,
    A2Tensor const& A2,
    BTensor const& B,
    SGCTensor1& accumulator1,
    SGCTensor2& accumulator2,
    int wg_m1,
    int wg_m2,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = item.get_local_linear_id() % cute::size(mma);
  auto wg_tile = mma.tile_mnk();
  Tensor cA1 = make_identity_tensor(A1.shape());
  Tensor cA2 = make_identity_tensor(A2.shape());
  Tensor cB = make_identity_tensor(B.shape());
  Tensor a1_tile = local_tile(
      A1, select<0, 2>(wg_tile), make_coord(wg_m1, _));
  Tensor gA1 = local_tile(
      cA1, select<0, 2>(wg_tile), make_coord(wg_m1, _));
  Tensor gA2 = local_tile(
      cA2, select<0, 2>(wg_tile), make_coord(wg_m2, _));
  Tensor gB = local_tile(
      cB, select<1, 2>(wg_tile), make_coord(wg_n, _));
  auto thread_mma = mma.get_slice(local_id);
  auto a_fragment = thread_mma.partition_sg_fragment_A(gA1(_, _, 0));
  auto b_fragment = thread_mma.partition_sg_fragment_B(gB(_, _, 0));
    using AElement = typename A1SlmTensor::value_type;
    auto a1_proxy = make_tensor(
      make_gmem_ptr(static_cast<AElement*>(nullptr)), A1.layout());
    auto reference_a1_copy = get_block_2d_copy_A<void>(mma, a1_proxy);
    auto reference_a1_thread = reference_a1_copy.get_slice(local_id);
    auto a1_loaded =
      reference_a1_thread.partition_sg_fragment_D(gA1(_, _, 0));
    auto slm_load =
      make_workgroup_slm_copy(A1, reference_a1_copy);
  auto thread_slm_load = slm_load.get_slice(local_id);
  auto a1_source = thread_slm_load.partition_S(a1_tile);
    auto a1_destination = thread_slm_load.retile_D(a1_loaded);
  auto copy_a2 = get_block_2d_copy_A<void>(mma, A2);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thread_copy_a2 = copy_a2.get_slice(local_id);
  auto thread_copy_b = copy_b.get_slice(local_id);
  auto a2_source = thread_copy_a2.partition_S(gA2);
  auto b_source = thread_copy_b.partition_S(gB);
  auto a2_loaded = thread_copy_a2.partition_sg_fragment_D(gA2(_, _, 0));
  auto b_loaded = thread_copy_b.partition_sg_fragment_D(gB(_, _, 0));

  const int k_tile_count = ceil_div(shape<1>(A1), get<2>(wg_tile));
  for (int k_tile = 0; k_tile < k_tile_count; ++k_tile) {
    barrier_arrive(ScopeWorkgroup);
    copy(slm_load, a1_source(_, _, _, k_tile), a1_destination);
    copy(copy_a2, a2_source(_, _, _, k_tile), a2_loaded);
    copy(copy_b, b_source(_, _, _, k_tile), b_loaded);
    reorder(a1_loaded, a_fragment);
    reorder(b_loaded, b_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator1);
    reorder(a2_loaded, a_fragment);
    cute::gemm(mma, a_fragment, b_fragment, accumulator2);
    barrier_wait(ScopeWorkgroup);
  }
}

template <
    class A1Tensor,
    class A2Tensor,
    class BTensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
CUTE_DEVICE void run_fused_a_gemm(
    A1Tensor const& A1,
    A2Tensor const& A2,
    BTensor const& B,
    SGCTensor1& tCrC1,
    SGCTensor2& tCrC2,
    int wg_m1,
    int wg_m2,
    int wg_n,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = static_cast<int>(item.get_local_linear_id());

  Tensor cA1 = make_identity_tensor(A1.shape());
  Tensor cA2 = make_identity_tensor(A2.shape());
  Tensor cB = make_identity_tensor(B.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA1 = local_tile(cA1, select<0, 2>(wg_tile), make_coord(wg_m1, _));
  Tensor gA2 = local_tile(cA2, select<0, 2>(wg_tile), make_coord(wg_m2, _));
  Tensor gB = local_tile(cB, select<1, 2>(wg_tile), make_coord(wg_n, _));

  auto copy_a1 = get_block_2d_copy_A<void>(mma, A1);
  auto copy_a2 = get_block_2d_copy_A<void>(mma, A2);
  auto copy_b = get_block_2d_copy_B<void>(mma, B);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a1 = copy_a1.get_slice(local_id);
  auto thr_copy_a2 = copy_a2.get_slice(local_id);
  auto thr_copy_b = copy_b.get_slice(local_id);
  auto tCrA = thr_mma.partition_sg_fragment_A(gA1(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB(_, _, 0));
  auto tArA1 = thr_copy_a1.partition_sg_fragment_D(gA1(_, _, 0));
  auto tArA2 = thr_copy_a2.partition_sg_fragment_D(gA2(_, _, 0));
  auto tBrB = thr_copy_b.partition_sg_fragment_D(gB(_, _, 0));
  Tensor tAgA1 = thr_copy_a1.partition_S(gA1);
  Tensor tAgA2 = thr_copy_a2.partition_S(gA2);
  Tensor tBgB = thr_copy_b.partition_S(gB);

  auto prefetch_a1 = make_block_2d_prefetch(copy_a1);
  auto prefetch_a2 = make_block_2d_prefetch(copy_a2);
  auto prefetch_b = make_block_2d_prefetch(copy_b);
  auto thr_prefetch_a1 = prefetch_a1.get_slice(local_id);
  auto thr_prefetch_a2 = prefetch_a2.get_slice(local_id);
  auto thr_prefetch_b = prefetch_b.get_slice(local_id);
  auto pAgA1 = thr_prefetch_a1.partition_S(gA1);
  auto pAgA2 = thr_prefetch_a2.partition_S(gA2);
  auto pBgB = thr_prefetch_b.partition_S(gB);

  constexpr int prefetch_distance = 3;
  const int k_tile_count = ceil_div(shape<1>(A1), get<2>(wg_tile));
  int k_tile_prefetch = 0;
  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_distance; ++k_tile_prefetch) {
    prefetch(prefetch_a1, pAgA1(_, _, _, k_tile_prefetch));
    prefetch(prefetch_a2, pAgA2(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
  }
  for (int k_tile = 0; k_tile < k_tile_count;
       ++k_tile, ++k_tile_prefetch) {
    barrier_arrive(ScopeWorkgroup);
    copy(copy_b, tBgB(_, _, _, k_tile), tBrB);
    copy(copy_a1, tAgA1(_, _, _, k_tile), tArA1);
    copy(copy_a2, tAgA2(_, _, _, k_tile), tArA2);
    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a1, pAgA1(_, _, _, k_tile_prefetch));
      prefetch(prefetch_a2, pAgA2(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b, pBgB(_, _, _, k_tile_prefetch));
    }
    reorder(tBrB, tCrB);
    reorder(tArA1, tCrA);
    cute::gemm(mma, tCrA, tCrB, tCrC1);
    reorder(tArA2, tCrA);
    cute::gemm(mma, tCrA, tCrB, tCrC2);
    barrier_wait(ScopeWorkgroup);
  }
}

template <
    class ATensor,
    class B1Tensor,
    class B2Tensor,
    class SGCTensor1,
    class SGCTensor2,
    class TiledMMA>
CUTE_DEVICE void run_fused_b_gemm(
    ATensor const& A,
    B1Tensor const& B1,
    B2Tensor const& B2,
    SGCTensor1& tCrC1,
    SGCTensor2& tCrC2,
    int wg_m,
    int wg_n1,
    int wg_n2,
    TiledMMA const& mma) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  int local_id = static_cast<int>(item.get_local_linear_id());

  Tensor cA = make_identity_tensor(A.shape());
  Tensor cB1 = make_identity_tensor(B1.shape());
  Tensor cB2 = make_identity_tensor(B2.shape());
  auto wg_tile = mma.tile_mnk();
  Tensor gA = local_tile(cA, select<0, 2>(wg_tile), make_coord(wg_m, _));
  Tensor gB1 = local_tile(cB1, select<1, 2>(wg_tile), make_coord(wg_n1, _));
  Tensor gB2 = local_tile(cB2, select<1, 2>(wg_tile), make_coord(wg_n2, _));

  auto copy_a = get_block_2d_copy_A<void>(mma, A);
  auto copy_b1 = get_block_2d_copy_B<void>(mma, B1);
  auto copy_b2 = get_block_2d_copy_B<void>(mma, B2);
  auto thr_mma = mma.get_slice(local_id);
  auto thr_copy_a = copy_a.get_slice(local_id);
  auto thr_copy_b1 = copy_b1.get_slice(local_id);
  auto thr_copy_b2 = copy_b2.get_slice(local_id);
  auto tCrA = thr_mma.partition_sg_fragment_A(gA(_, _, 0));
  auto tCrB = thr_mma.partition_sg_fragment_B(gB1(_, _, 0));
  auto tArA = thr_copy_a.partition_sg_fragment_D(gA(_, _, 0));
  auto tBrB1 = thr_copy_b1.partition_sg_fragment_D(gB1(_, _, 0));
  auto tBrB2 = thr_copy_b2.partition_sg_fragment_D(gB2(_, _, 0));
  Tensor tAgA = thr_copy_a.partition_S(gA);
  Tensor tBgB1 = thr_copy_b1.partition_S(gB1);
  Tensor tBgB2 = thr_copy_b2.partition_S(gB2);

  auto prefetch_a = make_block_2d_prefetch(copy_a);
  auto prefetch_b1 = make_block_2d_prefetch(copy_b1);
  auto prefetch_b2 = make_block_2d_prefetch(copy_b2);
  auto thr_prefetch_a = prefetch_a.get_slice(local_id);
  auto thr_prefetch_b1 = prefetch_b1.get_slice(local_id);
  auto thr_prefetch_b2 = prefetch_b2.get_slice(local_id);
  auto pAgA = thr_prefetch_a.partition_S(gA);
  auto pBgB1 = thr_prefetch_b1.partition_S(gB1);
  auto pBgB2 = thr_prefetch_b2.partition_S(gB2);

  constexpr int prefetch_distance = 3;
  const int k_tile_count = ceil_div(shape<1>(A), get<2>(wg_tile));
  int k_tile_prefetch = 0;
  CUTE_UNROLL
  for (; k_tile_prefetch < prefetch_distance; ++k_tile_prefetch) {
    prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b1, pBgB1(_, _, _, k_tile_prefetch));
    prefetch(prefetch_b2, pBgB2(_, _, _, k_tile_prefetch));
  }
  for (int k_tile = 0; k_tile < k_tile_count;
       ++k_tile, ++k_tile_prefetch) {
    barrier_arrive(ScopeWorkgroup);
    copy(copy_a, tAgA(_, _, _, k_tile), tArA);
    copy(copy_b1, tBgB1(_, _, _, k_tile), tBrB1);
    copy(copy_b2, tBgB2(_, _, _, k_tile), tBrB2);
    if (k_tile_prefetch < k_tile_count) {
      prefetch(prefetch_a, pAgA(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b1, pBgB1(_, _, _, k_tile_prefetch));
      prefetch(prefetch_b2, pBgB2(_, _, _, k_tile_prefetch));
    }
    reorder(tArA, tCrA);
    reorder(tBrB1, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC1);
    reorder(tBrB2, tCrB);
    cute::gemm(mma, tCrA, tCrB, tCrC2);
    barrier_wait(ScopeWorkgroup);
  }
}

} // namespace mma_helpers

using mma_helpers::run_fused_a_gemm;
using mma_helpers::run_fused_b_gemm;
using mma_helpers::run_gemm;

static constexpr int kSubgroupSize = 16;
static constexpr int kCarryTokens = 16;
static constexpr int kCarriesPerSuperTile = 4;
static constexpr int kSuperTileTokens =
    kCarryTokens * kCarriesPerSuperTile;
static constexpr int kCompactMatrixElements =
  kCarriesPerSuperTile * kCarryTokens * kCarryTokens;
static constexpr float kL2NormEpsilon = 0.000001f;
static constexpr float kDecayFloor = -80.0f;

inline bool bounded_decay_range_is_safe(float lower_bound) {
  return lower_bound < 0.0f &&
      kCarryTokens * lower_bound >= kDecayFloor;
}

template <typename T>
struct KdaXe3Workspace {
  T* key_with_decay;
  T* key_with_inverse_decay;
  T* query_with_decay;
  T* padded_values;
  T* inverse_matrix;
  T* output_correction;
  T* state_weights;
  T* value_updates;
  float* carry_decay;
};

CUTE_DEVICE void mark_decay_saturation(int* saturated) {
  if (saturated == nullptr) {
    return;
  }
  sycl::atomic_ref<
      int,
      sycl::memory_order::relaxed,
      sycl::memory_scope::device,
      sycl::access::address_space::global_space>
      flag(*saturated);
  flag.store(1);
}

CUTE_DEVICE bool needs_padded_values(
    const int* token_indices, int valid) {
  return token_indices != nullptr || valid < kSuperTileTokens;
}

CUTE_DEVICE int ordered_group_id(
    int group, int group_range, bool reverse) {
  return reverse ? group_range - 1 - group : group;
}

static constexpr bool kReverseComputeWu = true;

struct KdaXe3PrepareMmaPolicy {
  using WGTile = Shape<_16, _16, _32>;
  using SGLayout = Layout<Shape<_1, _1, _1>>;
};

struct KdaXe3ComputeWuMmaPolicy {
  using WGTile = Shape<_16, _128, _16>;
  using SGLayout = Layout<Shape<_1, _8, _1>, Stride<_8, _1, _0>>;
};

struct KdaXe3CarryMmaPolicy {
  using WGTile = Shape<_16, _64, _32>;
  using SGLayout = Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>;
};

struct KdaXe3StateMmaPolicy {
  using WGTile = Shape<_64, _64, _16>;
  using SGLayout = Layout<Shape<_4, _2, _1>, Stride<_2, _1, _0>>;
};

struct KdaXe3CorrectionMmaPolicy {
  using WGTile = Shape<_16, _64, _16>;
  using SGLayout = Layout<Shape<_2, _4, _1>, Stride<_4, _1, _0>>;
};

static constexpr int kCarryWorkgroupSize =
    cute::size(KdaXe3CarryMmaPolicy::SGLayout{}) * kSubgroupSize;

inline int carry_target_work_items(int multiprocessor_count) {
  return multiprocessor_count * 1024;
}

inline bool should_use_fused_xe3_pipeline(
    bool requires_host_decay_decision) {
  if (requires_host_decay_decision ||
      env_flag_on("DEEPKLOX_KDA_XE3_DISABLE_FUSED_PIPELINE")) {
    return false;
  }
  return env_flag_on("DEEPKLOX_KDA_XE3_FORCE_FUSED_PIPELINE");
}

inline int carry_value_groups(
    int batch_size, int num_heads, int head_dim, int target_work_items) {
  const int value_tiles = head_dim / kSuperTileTokens;
  const int64_t base_items = static_cast<int64_t>(batch_size) * num_heads *
      kCarryWorkgroupSize;
  int groups = 1;
  for (int candidate = value_tiles; candidate > 1; --candidate) {
    if (value_tiles % candidate == 0 &&
        base_items * candidate <= target_work_items) {
      groups = candidate;
      break;
    }
  }
  return groups;
}

template <typename T, int N>
struct alignas(sizeof(T) * N) AlignedVector {
  T data[N];
};

template <typename T, int N>
CUTE_DEVICE AlignedVector<T, N> load_vector(const T* source) {
  return *reinterpret_cast<const AlignedVector<T, N>*>(source);
}

template <typename T, int N>
CUTE_DEVICE void store_vector(
    T* destination, const AlignedVector<T, N>& value) {
  *reinterpret_cast<AlignedVector<T, N>*>(destination) = value;
}

template <typename T, int N>
CUTE_DEVICE void convert_to_float(
    const AlignedVector<T, N>& source, float (&out)[N]) {
  CUTE_UNROLL
  for (int index = 0; index < N; ++index) {
    out[index] = static_cast<float>(source.data[index]);
  }
}

template <typename T, int N>
CUTE_DEVICE void store_converted(T* destination, const float (&source)[N]) {
  AlignedVector<T, N> out;
  CUTE_UNROLL
  for (int index = 0; index < N; ++index) {
    out.data[index] = static_cast<T>(source[index]);
  }
  store_vector<T, N>(destination, out);
}

template <typename T>
CUTE_DEVICE void invert_carry_block(
    T* diagonal, sycl::sub_group subgroup, int lane) {
  float local_values[kCarryTokens];
  float other_values[kCarryTokens];
  CUTE_UNROLL
  for (int element = 0; element < lane + 1; ++element) {
    local_values[element] = 0.0f;
  }

  T loaded[kCarryTokens];
  CUTE_UNROLL
  for (int element = 0; element < lane; ++element) {
    loaded[element] = diagonal[lane * kCarryTokens + element];
  }
  CUTE_UNROLL
  for (int row = 1; row < kCarryTokens; ++row) {
    CUTE_UNROLL
    for (int column = 0; column < row; ++column) {
      const float received = sycl::group_broadcast(
          subgroup, static_cast<float>(loaded[column]), row);
      if (lane == column) {
        local_values[row] = received;
      }
    }
  }
  CUTE_UNROLL
  for (int row = 1; row < kCarryTokens; ++row) {
    float sum = 0.0f;
    CUTE_UNROLL
    for (int element = 1; element < row + 1; ++element) {
      other_values[element] = sycl::group_broadcast(
          subgroup, local_values[row], element);
    }
    CUTE_UNROLL
    for (int element = 1; element < row + 1; ++element) {
      sum += local_values[element] * other_values[element];
    }
    local_values[row] = -local_values[row] - sum;
  }
  CUTE_UNROLL
  for (int element = lane + 1; element < kCarryTokens; ++element) {
    diagonal[element * kCarryTokens + lane] =
        static_cast<T>(local_values[element]);
  }
}

template <
  typename T,
  int V,
  class MMAComputeA,
  bool StoreMatricesInSlm,
  bool StoreFactorsInSlm>
CUTE_DEVICE void kda_xe3_prepare(
    float* slm_mem_acc,
    T* inverse_matrix,
    T* output_correction,
    T* key_with_decay,
    T* key_with_inverse_decay,
    T* query_with_decay,
    T* local_key_with_decay,
    T* local_query_with_decay,
    T* padded_values,
    float* carry_decay,
    const T* q,
    const T* k,
    const T* v,
    const T* raw_gate,
    const float* raw_beta,
    const float* a_log,
    const float* dt_bias,
    const float lower_bound,
    int* saturated,
    const int* sequence_offsets,
    const int* token_indices,
    const int padded_tokens,
    const int batch_size,
    const int num_heads,
    const int head_dim,
    const int owned_batch_id,
    const int owned_local_chunk) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = static_cast<int>(item.get_local_linear_id());
  auto subgroup = item.get_sub_group();
  const int subgroup_id = static_cast<int>(subgroup.get_group_linear_id());
  const int lane = static_cast<int>(subgroup.get_local_linear_id());
  const int head_id = static_cast<int>(item.get_group(1)) % num_heads;
  int chunk_id = static_cast<int>(item.get_group(1)) / num_heads;
  const int global_chunk_range = static_cast<int>(item.get_group_range(1)) / num_heads;
  const bool owns_sequence = owned_batch_id >= 0;

  float* slm = slm_mem_acc;
  float* slm_block_gate = slm;
  float* slm_beta = slm_block_gate + static_cast<int64_t>(8 * head_dim);
  int* token_slm = reinterpret_cast<int*>(slm_beta + kSuperTileTokens);

  MMAComputeA prepare_mma{};
  auto prepare_tile = prepare_mma.tile_mnk();
  auto prepare_thread_mma = prepare_mma.get_slice(lane);

  const float head_a = -sycl::native::exp(a_log[head_id]);
  const float q_scale = sycl::native::rsqrt(static_cast<float>(head_dim));
  const int64_t token_stride = static_cast<int64_t>(num_heads) * head_dim;
  const int64_t lane_offset =
      static_cast<int64_t>(head_id) * head_dim + static_cast<int64_t>(lane * V);
  const int num_virtual_chunks = padded_tokens / kSuperTileTokens;

  float bias[V];
  {
    const AlignedVector<float, V> bias_pack = load_vector<float, V>(
        dt_bias + static_cast<int64_t>(head_id) * head_dim + static_cast<int64_t>(lane * V));
    CUTE_UNROLL
    for (int element = 0; element < V; ++element) {
      bias[element] = bias_pack.data[element];
    }
  }

  int chunks_before_sequence = 0;
  for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
    const int sequence_start = sequence_offsets[batch_id];
    const int sequence_length =
        sequence_offsets[batch_id + 1] - sequence_start;
    const int current_chunks =
      (sequence_length + kSuperTileTokens - 1) / kSuperTileTokens;
    const int cumulative_chunks = chunks_before_sequence + current_chunks;
    if (owns_sequence && batch_id != owned_batch_id) {
      chunks_before_sequence = cumulative_chunks;
      continue;
    }
    if (owns_sequence) {
      if (owned_local_chunk >= current_chunks) {
        return;
      }
      chunk_id = chunks_before_sequence +
          (owned_local_chunk >= 0 ? owned_local_chunk : 0);
    }
    if (chunk_id >= cumulative_chunks) {
      chunks_before_sequence = cumulative_chunks;
      continue;
    }

    while (chunk_id < cumulative_chunks) {
      const int chunk_token_start =
        (chunk_id - chunks_before_sequence) * kSuperTileTokens;
      const int valid =
        sycl::min(kSuperTileTokens, sequence_length - chunk_token_start);
      const bool materialize_values = needs_padded_values(token_indices, valid);
      const int64_t out_base =
          static_cast<int64_t>(head_id) * padded_tokens * head_dim +
        static_cast<int64_t>(chunk_id) * kSuperTileTokens * head_dim;

      if (local_id < kSuperTileTokens) {
        const int token = local_id;
        if (token < valid) {
          const int local_token =
              sequence_start + chunk_token_start + token;
            const int global_token = token_indices == nullptr
              ? local_token : token_indices[local_token];
          token_slm[token] = global_token;
          slm_beta[token] = activation::beta_from_logit(
              raw_beta[static_cast<int64_t>(global_token) * num_heads +
                       head_id]);
        }
      }
      sycl::group_barrier(item.get_group());

      constexpr int tokens_per_subgroup = kSuperTileTokens / 8;
      const int token_begin = subgroup_id * tokens_per_subgroup;
      const int token_end = token_begin + tokens_per_subgroup;
      float block_gate_sum[V];
      CUTE_UNROLL
      for (int element = 0; element < V; ++element) {
        block_gate_sum[element] = 0.0f;
      }
      for (int token = token_begin; token < token_end; ++token) {
        if (token < valid) {
          const int global_token = token_slm[token];
          const int64_t in_offset =
              static_cast<int64_t>(global_token) * token_stride + lane_offset;
          float gate_values[V];
          convert_to_float<T, V>(
              load_vector<T, V>(raw_gate + in_offset), gate_values);
          CUTE_UNROLL
          for (int element = 0; element < V; ++element) {
            block_gate_sum[element] += activation::log_gate(
                gate_values[element] + bias[element], head_a, lower_bound);
          }
        }
      }
      CUTE_UNROLL
      for (int element = 0; element < V; ++element) {
        slm_block_gate[
            subgroup_id * head_dim + lane * V + element] =
            block_gate_sum[element];
      }
      sycl::group_barrier(item.get_group());

      constexpr int subgroups_per_sub_chunk =
          kCarryTokens / tokens_per_subgroup;
      const int first_prefix_subgroup =
          (subgroup_id / subgroups_per_sub_chunk) * subgroups_per_sub_chunk;
      float log_cum[V];
      CUTE_UNROLL
      for (int element = 0; element < V; ++element) {
        float start = 0.0f;
        for (int previous = first_prefix_subgroup;
             previous < subgroup_id;
             ++previous) {
          start += slm_block_gate[
              previous * head_dim + lane * V + element];
        }
        if (start < kDecayFloor) {
          mark_decay_saturation(saturated);
        }
        log_cum[element] = sycl::fmax(start, kDecayFloor);
      }

      float last_decay[V];
      CUTE_UNROLL
      for (int element = 0; element < V; ++element) {
        last_decay[element] = 1.0f;
      }

      for (int token = token_begin; token < token_end; ++token) {
        const int64_t out_offset =
            out_base + static_cast<int64_t>(token) * head_dim + static_cast<int64_t>(lane * V);
        if (token < valid) {
          const int global_token = token_slm[token];
          const int64_t in_offset =
              static_cast<int64_t>(global_token) * token_stride + lane_offset;
          const AlignedVector<T, V> value_vector = materialize_values
              ? load_vector<T, V>(v + in_offset) : AlignedVector<T, V>{};
          float q_values[V];
          float k_values[V];
          float gate_values[V];
          convert_to_float<T, V>(load_vector<T, V>(q + in_offset), q_values);
          convert_to_float<T, V>(load_vector<T, V>(k + in_offset), k_values);
          convert_to_float<T, V>(
              load_vector<T, V>(raw_gate + in_offset), gate_values);
          const float beta_value = slm_beta[token];

          float q_sum = 0.0f;
          float k_sum = 0.0f;
          CUTE_UNROLL
          for (int element = 0; element < V; ++element) {
            q_sum += q_values[element] * q_values[element];
            k_sum += k_values[element] * k_values[element];
          }
          q_sum = sycl::reduce_over_group(subgroup, q_sum, sycl::plus<>());
          k_sum = sycl::reduce_over_group(subgroup, k_sum, sycl::plus<>());
          const float q_inverse =
              sycl::native::rsqrt(q_sum + kL2NormEpsilon) * q_scale;
          const float k_inverse =
              sycl::native::rsqrt(k_sum + kL2NormEpsilon);

          float decayed_key[V];
          float weighted_inverse_key[V];
          float decayed_query[V];
          CUTE_UNROLL
          for (int element = 0; element < V; ++element) {
            const float log_raw = log_cum[element] +
                activation::log_gate(
                    gate_values[element] + bias[element],
                    head_a,
                    lower_bound);
            if (log_raw < kDecayFloor) {
              mark_decay_saturation(saturated);
            }
            log_cum[element] = sycl::fmax(log_raw, kDecayFloor);
            const float decay = sycl::native::exp(log_cum[element]);
            const float inverse_decay = sycl::native::recip(decay);
            last_decay[element] = decay;
            const float k_hat = k_values[element] * k_inverse;
            decayed_key[element] = k_hat * decay;
            weighted_inverse_key[element] =
                k_hat * inverse_decay * beta_value;
            decayed_query[element] = q_values[element] * q_inverse * decay;
          }
          if constexpr (StoreFactorsInSlm) {
            const int64_t local_offset =
                static_cast<int64_t>(token) * head_dim + static_cast<int64_t>(lane * V);
            store_converted<T, V>(
                local_key_with_decay + local_offset, decayed_key);
            store_converted<T, V>(
                local_query_with_decay + local_offset, decayed_query);
          } else {
            store_converted<T, V>(key_with_decay + out_offset, decayed_key);
          }
          store_converted<T, V>(
              key_with_inverse_decay + out_offset, weighted_inverse_key);
          store_converted<T, V>(
              query_with_decay + out_offset, decayed_query);
          if (materialize_values) {
            store_vector<T, V>(padded_values + out_offset, value_vector);
          }
        } else {
          AlignedVector<T, V> zeros;
          CUTE_UNROLL
          for (int element = 0; element < V; ++element) {
            zeros.data[element] = static_cast<T>(0.0f);
          }
          if constexpr (StoreFactorsInSlm) {
            const int64_t local_offset =
                static_cast<int64_t>(token) * head_dim + static_cast<int64_t>(lane * V);
            store_vector<T, V>(local_key_with_decay + local_offset, zeros);
            store_vector<T, V>(local_query_with_decay + local_offset, zeros);
          } else {
            store_vector<T, V>(key_with_decay + out_offset, zeros);
          }
          store_vector<T, V>(key_with_inverse_decay + out_offset, zeros);
          store_vector<T, V>(query_with_decay + out_offset, zeros);
          store_vector<T, V>(padded_values + out_offset, zeros);
        }
      }

      {
        const int sub_chunk = subgroup_id / subgroups_per_sub_chunk;
        const int sub_chunk_start = sub_chunk * kCarryTokens;
        const int sub_chunk_last =
            sycl::min(sub_chunk_start + kCarryTokens, valid) - 1;
        if (sub_chunk_start < valid && sub_chunk_last >= token_begin &&
            sub_chunk_last < token_end) {
          AlignedVector<float, V> decay_vector;
          CUTE_UNROLL
          for (int element = 0; element < V; ++element) {
            decay_vector.data[element] = last_decay[element];
          }
          store_vector<float, V>(
              carry_decay +
                  static_cast<int64_t>(head_id) * num_virtual_chunks *
                  kCarriesPerSuperTile * head_dim +
                  (static_cast<int64_t>(chunk_id) *
                   kCarriesPerSuperTile +
                   sub_chunk) *
                      head_dim +
                  static_cast<int64_t>(lane * V),
              decay_vector);
        }
      }
      sycl::group_barrier(item.get_group());

      const int64_t operand_offset =
          static_cast<int64_t>(head_id) * padded_tokens * head_dim +
          static_cast<int64_t>(chunk_id) * kSuperTileTokens * head_dim;
        const int block_id = subgroup_id % kCarriesPerSuperTile;
        const bool builds_inverse = subgroup_id < kCarriesPerSuperTile;
        const int block_token_start = block_id * kCarryTokens;
        const int64_t block_operand_offset = operand_offset +
          static_cast<int64_t>(block_token_start) * head_dim;
        const T* matrix_lhs = nullptr;
        if constexpr (StoreFactorsInSlm) {
          matrix_lhs = (builds_inverse
              ? local_key_with_decay
              : local_query_with_decay) +
              static_cast<int64_t>(block_token_start) * head_dim;
        } else {
          matrix_lhs = (builds_inverse
              ? key_with_decay
              : query_with_decay) + block_operand_offset;
        }
        auto lhs_layout = make_layout(
            make_shape(kCarryTokens, head_dim),
            make_stride(head_dim, _1{}));
        auto lhs_tensor = [&]() {
          if constexpr (StoreFactorsInSlm) {
            return make_tensor(make_smem_ptr(matrix_lhs), lhs_layout);
          } else {
            return make_tensor(make_gmem_ptr(matrix_lhs), lhs_layout);
          }
        }();
          auto key_with_inverse_decay_tensor = make_tensor(
          make_gmem_ptr(
            key_with_inverse_decay + block_operand_offset),
          make_layout(
              make_shape(kCarryTokens, head_dim),
              make_stride(head_dim, _1{})));
      T* inverse_ptr = nullptr;
      T* output_correction_ptr = nullptr;
      if constexpr (StoreMatricesInSlm) {
        inverse_ptr = inverse_matrix;
        output_correction_ptr = output_correction;
      } else {
        const int64_t matrix_offset =
            (static_cast<int64_t>(head_id) * num_virtual_chunks +
             chunk_id) * kCompactMatrixElements;
        inverse_ptr = inverse_matrix + matrix_offset;
        output_correction_ptr = output_correction + matrix_offset;
      }
      T* matrix_block = (builds_inverse
          ? inverse_ptr
          : output_correction_ptr) +
          static_cast<int64_t>(block_id) * kCarryTokens * kCarryTokens;
      auto matrix_layout = make_layout(
          make_shape(kCarryTokens, kCarryTokens),
          make_stride(kCarryTokens, _1{}));
      auto matrix_tensor = [&]() {
        if constexpr (StoreMatricesInSlm) {
          return make_tensor(make_smem_ptr(matrix_block), matrix_layout);
        } else {
          return make_tensor(make_gmem_ptr(matrix_block), matrix_layout);
        }
      }();
      Tensor matrix_identity = make_identity_tensor(matrix_tensor.shape());
      Tensor matrix_tile = local_tile(
          matrix_identity,
          prepare_tile,
          make_coord(0, 0, 0),
          Step<_1, _1, X>{});
      auto matrix_accumulator =
          prepare_thread_mma.partition_sg_fragment_C(matrix_tile);
      clear(matrix_accumulator);
        if constexpr (StoreFactorsInSlm) {
        mma_helpers::run_gemm_slm_a(
          lhs_tensor,
          key_with_inverse_decay_tensor,
          matrix_accumulator,
          0,
          0,
          prepare_mma);
        } else {
        run_gemm(
          lhs_tensor,
          key_with_inverse_decay_tensor,
          matrix_accumulator,
          0,
          0,
          prepare_mma);
        }

      CUTE_UNROLL
      for (int element = 0;
           element < cute::size(matrix_accumulator.tensor());
           ++element) {
        auto coordinate = matrix_accumulator.tv_layout()(lane, element);
        const int row = static_cast<int>(get<0>(coordinate));
        const int column = static_cast<int>(get<1>(coordinate));
        if (builds_inverse && row == column) {
          matrix_accumulator(element) = 1.0f;
        } else if (row < column) {
          matrix_accumulator(element) = 0.0f;
        }
      }
        if constexpr (StoreMatricesInSlm) {
        mma_helpers::store_accumulator_to_slm_packed(
          matrix_accumulator, matrix_tensor, prepare_mma);
        } else {
        auto matrix_copy =
            get_block_2d_copy_D<void>(prepare_mma, matrix_tensor);
        auto thread_matrix_copy = matrix_copy.get_slice(lane);
        auto matrix_fragment =
            thread_matrix_copy.partition_sg_fragment_S(matrix_tile);
        auto matrix_destination =
            thread_matrix_copy.partition_D(matrix_tile);
        reorder(matrix_accumulator, matrix_fragment);
        copy(matrix_copy, matrix_fragment, matrix_destination);
        }
      sycl::group_barrier(item.get_group());

      if (builds_inverse) {
        invert_carry_block<T>(matrix_block, subgroup, lane);
      }
      sycl::group_barrier(item.get_group());

        chunk_id += owns_sequence ? 1 : global_chunk_range;
      if (owned_local_chunk >= 0) {
        return;
      }
    }
      if (owns_sequence) {
        return;
      }
    chunks_before_sequence = cumulative_chunks;
  }
}

template <typename T, class TiledMMA, bool LocalInverse = false>
CUTE_DEVICE void kda_xe3_compute_wu(
    const T* inverse_matrix,
    T* state_weights,
    T* value_updates,
    const T* key_with_decay,
    const T* padded_values,
    const T* v,
    const int* sequence_offsets,
    const int* token_indices,
    const int padded_tokens,
    const int batch_size,
    const int num_heads,
    const int head_dim,
    const int owned_batch_id = -1,
    const int owned_local_chunk = -1) {
  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = static_cast<int>(item.get_local_linear_id());
  const int group_range = static_cast<int>(item.get_group_range(1));
    const int group_id = LocalInverse
      ? item.get_group(1)
      : ordered_group_id(
        static_cast<int>(item.get_group(1)), group_range, kReverseComputeWu);
  const int head_id = group_id % num_heads;
  int chunk_id = group_id / num_heads;
  const int global_chunk_range = group_range / num_heads;
  TiledMMA mma{};
  auto wg_tile = mma.tile_mnk();
  auto thr_mma = mma.get_slice(local_id);
  const int num_virtual_chunks = padded_tokens / kSuperTileTokens;

  int chunks_before_sequence = 0;
  for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
    const int sequence_start = sequence_offsets[batch_id];
    const int sequence_length =
        sequence_offsets[batch_id + 1] - sequence_start;
    const int current_chunks =
      (sequence_length + kSuperTileTokens - 1) / kSuperTileTokens;
    const int cumulative_chunks = chunks_before_sequence + current_chunks;
    if constexpr (LocalInverse) {
      if (batch_id != owned_batch_id) {
        chunks_before_sequence = cumulative_chunks;
        continue;
      }
      chunk_id = chunks_before_sequence + owned_local_chunk;
    }
    if (chunk_id >= cumulative_chunks) {
      chunks_before_sequence = cumulative_chunks;
      continue;
    }

    while (chunk_id < cumulative_chunks) {
      const int64_t operand_offset =
          static_cast<int64_t>(head_id) * padded_tokens * head_dim +
        static_cast<int64_t>(chunk_id) * kSuperTileTokens * head_dim;
      const T* inverse_ptr = inverse_matrix;
      if constexpr (!LocalInverse) {
        inverse_ptr +=
            (static_cast<int64_t>(head_id) * num_virtual_chunks +
             chunk_id) * kCompactMatrixElements;
      }

      const int chunk_token_start =
        (chunk_id - chunks_before_sequence) * kSuperTileTokens;
      const int valid =
        sycl::min(kSuperTileTokens, sequence_length - chunk_token_start);
      const int token_stride = num_heads * head_dim;
      const bool use_padded_values = needs_padded_values(token_indices, valid);
      const T* value_ptr = use_padded_values
          ? padded_values + operand_offset
          : v + static_cast<int64_t>(sequence_start + chunk_token_start) *
                  token_stride +
              static_cast<int64_t>(head_id) * head_dim;
      const int value_row_stride =
          use_padded_values ? head_dim : token_stride;
        for (int block = 0; block < kCarriesPerSuperTile; ++block) {
        const int block_token_start = block * kCarryTokens;
        const int64_t block_operand_offset = operand_offset +
          static_cast<int64_t>(block_token_start) * head_dim;
        auto inverse_tensor = [&]() {
          auto layout = make_layout(
              make_shape(kCarryTokens, kCarryTokens),
              make_stride(kCarryTokens, _1{}));
          const T* block_ptr =
              inverse_ptr + block * kCarryTokens * kCarryTokens;
          if constexpr (LocalInverse) {
            return make_tensor(make_smem_ptr(block_ptr), layout);
          } else {
            return make_tensor(make_gmem_ptr(block_ptr), layout);
          }
        }();
        const T* decayed_key_ptr = LocalInverse
          ? key_with_decay + static_cast<int64_t>(block_token_start) * head_dim
          : key_with_decay + block_operand_offset;
        auto decayed_key_layout = make_layout(
            make_shape(head_dim, kCarryTokens),
            make_stride(_1{}, head_dim));
        auto key_with_decay_tensor_t = [&]() {
          if constexpr (LocalInverse) {
            return make_tensor(
                make_smem_ptr(decayed_key_ptr), decayed_key_layout);
          } else {
            return make_tensor(
                make_gmem_ptr(decayed_key_ptr), decayed_key_layout);
          }
        }();
        auto value_tensor_t = make_tensor(
          make_gmem_ptr(
            value_ptr + static_cast<int64_t>(block_token_start) *
              value_row_stride),
          make_layout(
            make_shape(head_dim, kCarryTokens),
            make_stride(_1{}, value_row_stride)));
        auto state_weights_tensor = make_tensor(
          make_gmem_ptr(state_weights + block_operand_offset),
          make_layout(
            make_shape(kCarryTokens, head_dim),
            make_stride(head_dim, _1{})));
        auto value_updates_tensor = make_tensor(
          make_gmem_ptr(value_updates + block_operand_offset),
          make_layout(
            make_shape(kCarryTokens, head_dim),
            make_stride(head_dim, _1{})));
        Tensor state_weights_identity =
          make_identity_tensor(state_weights_tensor.shape());
        Tensor value_updates_identity =
          make_identity_tensor(value_updates_tensor.shape());
        Tensor state_weights_tile = local_tile(
            state_weights_identity,
            wg_tile,
          make_coord(0, 0, 0),
            Step<_1, _1, X>{});
        Tensor value_updates_tile = local_tile(
            value_updates_identity,
            wg_tile,
          make_coord(0, 0, 0),
            Step<_1, _1, X>{});
        auto state_weights_accumulator =
            thr_mma.partition_sg_fragment_C(state_weights_tile);
        auto value_updates_accumulator =
            thr_mma.partition_sg_fragment_C(value_updates_tile);
        clear(state_weights_accumulator);
        clear(value_updates_accumulator);
        if constexpr (LocalInverse) {
          mma_helpers::run_fused_b_gemm_slm_ab1(
              inverse_tensor, key_with_decay_tensor_t, value_tensor_t,
              state_weights_accumulator, value_updates_accumulator,
              0, 0, 0, mma);
        } else {
          mma_helpers::run_fused_b_gemm_single_k(
              inverse_tensor, key_with_decay_tensor_t, value_tensor_t,
              state_weights_accumulator, value_updates_accumulator, mma);
        }

        auto copy_state_weights =
          get_block_2d_copy_D<void>(mma, state_weights_tensor);
        auto copy_value_updates =
          get_block_2d_copy_D<void>(mma, value_updates_tensor);
        auto thread_copy_state_weights =
          copy_state_weights.get_slice(local_id);
        auto thread_copy_value_updates =
          copy_value_updates.get_slice(local_id);
        auto state_weights_fragment =
            thread_copy_state_weights.partition_sg_fragment_S(
                state_weights_tile);
        auto state_weights_destination =
            thread_copy_state_weights.partition_D(state_weights_tile);
        reorder(state_weights_accumulator, state_weights_fragment);
        copy(
            copy_state_weights,
            state_weights_fragment,
            state_weights_destination);
        auto value_updates_fragment =
            thread_copy_value_updates.partition_sg_fragment_S(
                value_updates_tile);
        auto value_updates_destination =
            thread_copy_value_updates.partition_D(value_updates_tile);
        reorder(value_updates_accumulator, value_updates_fragment);
        copy(
            copy_value_updates,
            value_updates_fragment,
            value_updates_destination);
      }
      if constexpr (LocalInverse) {
        return;
      }
      chunk_id += global_chunk_range;
    }
    chunks_before_sequence = cumulative_chunks;
  }
}

template <
  typename T,
  typename StateT,
  class MMAWu,
  class MMACorrection,
  class MMARow,
  class MMAState,
  bool FuseIntermediatesInSlm>
CUTE_DEVICE void kda_xe3_carry(
    T* core_attn_out,
    const T* output_correction,
    T* state_weights,
    T* value_updates,
  const T* inverse_matrix,
  const T* key_with_decay,
  const T* padded_values,
  const T* v,
  T* fused_wu_slm,
    const T* query_with_decay,
    const T* key_with_inverse_decay,
    const float* carry_decay,
    StateT* recurrent_state,
    const int64_t recurrent_state_stride_0,
    const int* sequence_offsets,
    const int* state_indices,
    const bool* has_initial_state,
    const int* token_indices,
    const int batch_size,
    const int state_rows,
    const int padded_tokens,
    const int num_heads,
    const int head_dim,
    const int value_groups,
    const int first_local_chunk,
    const int local_chunk_count,
    const int* saturated) {
  if (saturated != nullptr && *saturated != 0) {
    return;
  }

  auto item = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
  const int local_id = static_cast<int>(item.get_local_linear_id());
  const int current_batch_id = static_cast<int>(item.get_group(0));
  const int head_id = static_cast<int>(item.get_group(1)) / value_groups;
  const int value_group = static_cast<int>(item.get_group(1)) % value_groups;
  auto subgroup = item.get_sub_group();
  const int lane = static_cast<int>(subgroup.get_local_linear_id());

  if constexpr (FuseIntermediatesInSlm) {
    if (value_groups != 1 || fused_wu_slm == nullptr) {
      return;
    }
  }

  MMACorrection correction_mma{};
  MMARow row_mma{};
  auto row_tile = row_mma.tile_mnk();
  auto row_thread_mma = row_mma.get_slice(local_id);
  static constexpr auto row_atom_m =
      get<1>(typename MMARow::ThrLayoutVMNK{}.shape());
  static constexpr auto row_atom_n =
      get<2>(typename MMARow::ThrLayoutVMNK{}.shape());
  static constexpr auto row_subgroup_m = get<0>(row_tile) / row_atom_m;
  static constexpr auto row_subgroup_n = get<1>(row_tile) / row_atom_n;
  const int row_subgroup_m_start =
      (cutlass::get_sub_group_id() / row_atom_n) * row_subgroup_m;
  const int row_subgroup_n_start =
      (cutlass::get_sub_group_id() % row_atom_n) * row_subgroup_n;

  MMAState state_mma{};
  auto state_tile = state_mma.tile_mnk();
  auto state_thread_mma = state_mma.get_slice(local_id);
  static constexpr auto state_atom_n =
      get<2>(typename MMAState::ThrLayoutVMNK{}.shape());
  static constexpr auto state_subgroup_m =
      get<0>(state_tile) /
      get<1>(typename MMAState::ThrLayoutVMNK{}.shape());
  static constexpr auto state_subgroup_n =
      get<1>(state_tile) / state_atom_n;
  const int state_subgroup_n_start =
      (cutlass::get_sub_group_id() % state_atom_n) * state_subgroup_n;

  const int num_virtual_chunks = padded_tokens / kSuperTileTokens;
  const int num_dimension_tiles = head_dim / kSuperTileTokens;

  int chunks_before_sequence = 0;
  for (int batch_id = 0; batch_id < batch_size; ++batch_id) {
    const int sequence_start = sequence_offsets[batch_id];
    const int sequence_length =
        sequence_offsets[batch_id + 1] - sequence_start;
    const int current_chunks =
      (sequence_length + kSuperTileTokens - 1) / kSuperTileTokens;
    if (current_batch_id != batch_id) {
      chunks_before_sequence += current_chunks;
      continue;
    }

    const int slot = state_indices[batch_id];
    if (slot < 0 || slot >= state_rows) {
      return;
    }
    const bool initial_state =
        has_initial_state == nullptr || has_initial_state[batch_id];
    StateT* state_ptr = recurrent_state +
        static_cast<int64_t>(slot) * recurrent_state_stride_0 +
        static_cast<int64_t>(head_id) * head_dim * head_dim;
    auto state_tensor = make_tensor(
        make_gmem_ptr(state_ptr),
        make_layout(
            make_shape(head_dim, head_dim), make_stride(head_dim, _1{})));
    Tensor state_identity = make_identity_tensor(state_tensor.shape());
    auto copy_state_c = get_block_2d_copy_C<void>(state_mma, state_tensor);
    auto copy_state_d = get_block_2d_copy_D<void>(state_mma, state_tensor);
    auto thread_copy_state_c = copy_state_c.get_slice(local_id);
    auto thread_copy_state_d = copy_state_d.get_slice(local_id);

    const int local_chunk_begin =
      first_local_chunk >= 0 ? first_local_chunk : 0;
    const int local_chunk_end = local_chunk_count >= 0
      ? sycl::min(current_chunks, local_chunk_begin + local_chunk_count)
      : current_chunks;
    for (int local_chunk = local_chunk_begin;
       local_chunk < local_chunk_end;
       ++local_chunk) {
      const int chunk_id = chunks_before_sequence + local_chunk;
      const int tile_token_start = local_chunk * kSuperTileTokens;
      const int tile_valid = sycl::min(
        kSuperTileTokens, sequence_length - tile_token_start);
      const int64_t operand_offset =
          static_cast<int64_t>(head_id) * padded_tokens * head_dim +
        static_cast<int64_t>(chunk_id) * kSuperTileTokens * head_dim;
          T* fused_state_weights = nullptr;
          T* fused_value_updates = nullptr;

        if constexpr (FuseIntermediatesInSlm) {
            sycl::group_barrier(item.get_group());
          MMAWu wu_mma{};
          auto wu_tile = wu_mma.tile_mnk();
          auto wu_thread_mma = wu_mma.get_slice(local_id);
          fused_state_weights = fused_wu_slm;
          fused_value_updates =
            fused_wu_slm + kSuperTileTokens * head_dim;
        const int token_stride = num_heads * head_dim;
        const bool use_padded_values =
          needs_padded_values(token_indices, tile_valid);
        const T* value_ptr = use_padded_values
          ? padded_values + operand_offset
          : v + static_cast<int64_t>(
                sequence_start + tile_token_start) *
              token_stride +
            static_cast<int64_t>(head_id) * head_dim;
        const int value_row_stride =
          use_padded_values ? head_dim : token_stride;
        for (int block = 0; block < kCarriesPerSuperTile; ++block) {
          const int block_token_start = block * kCarryTokens;
          const int64_t block_operand_offset = operand_offset +
            static_cast<int64_t>(block_token_start) * head_dim;
          auto inverse_tensor = make_tensor(
            make_smem_ptr(
              inverse_matrix + block * kCarryTokens * kCarryTokens),
            make_layout(
              make_shape(kCarryTokens, kCarryTokens),
              make_stride(kCarryTokens, _1{})));
          auto key_with_decay_tensor_t = make_tensor(
            make_gmem_ptr(
              key_with_decay + block_operand_offset),
            make_layout(
              make_shape(head_dim, kCarryTokens),
              make_stride(_1{}, head_dim)));
          auto value_tensor_t = make_tensor(
            make_gmem_ptr(
              value_ptr + static_cast<int64_t>(block_token_start) *
                value_row_stride),
            make_layout(
              make_shape(head_dim, kCarryTokens),
              make_stride(_1{}, value_row_stride)));
          auto slm_state_weights = make_tensor(
            make_smem_ptr(
              fused_state_weights + block_operand_offset -
              operand_offset),
            make_layout(
              make_shape(kCarryTokens, head_dim),
              make_stride(head_dim, _1{})));
          auto slm_value_updates = make_tensor(
            make_smem_ptr(
              fused_value_updates + block_operand_offset -
              operand_offset),
            make_layout(
              make_shape(kCarryTokens, head_dim),
              make_stride(head_dim, _1{})));
          Tensor state_weights_identity =
            make_identity_tensor(slm_state_weights.shape());
          Tensor value_updates_identity =
            make_identity_tensor(slm_value_updates.shape());
          Tensor state_weights_tile = local_tile(
            state_weights_identity, wu_tile, make_coord(0, 0, 0),
            Step<_1, _1, X>{});
          Tensor value_updates_tile = local_tile(
            value_updates_identity, wu_tile, make_coord(0, 0, 0),
            Step<_1, _1, X>{});
          auto state_weights_accumulator =
            wu_thread_mma.partition_sg_fragment_C(
              state_weights_tile);
          auto value_updates_accumulator =
            wu_thread_mma.partition_sg_fragment_C(
              value_updates_tile);
          clear(state_weights_accumulator);
          clear(value_updates_accumulator);
          mma_helpers::run_fused_b_gemm_slm_a(
            inverse_tensor,
            key_with_decay_tensor_t,
            value_tensor_t,
            state_weights_accumulator,
            value_updates_accumulator,
            0,
              0,
              0,
            wu_mma);

          mma_helpers::store_accumulator_to_slm(
            state_weights_accumulator,
              slm_state_weights,
            wu_mma);
          mma_helpers::store_accumulator_to_slm(
            value_updates_accumulator,
              slm_value_updates,
            wu_mma);
        }
        sycl::group_barrier(item.get_group());
        }

      for (int sub_chunk = 0;
         sub_chunk < kCarriesPerSuperTile;
           ++sub_chunk) {
      const int sub_chunk_start = sub_chunk * kCarryTokens;
        if (sub_chunk_start >= tile_valid) {
          break;
        }
        const int rows = sycl::min(
          kCarryTokens, tile_valid - sub_chunk_start);
        const bool has_previous_state =
            local_chunk != 0 || sub_chunk != 0 || initial_state;
        const int64_t sub_chunk_offset = operand_offset +
            static_cast<int64_t>(sub_chunk_start) * head_dim;

        sycl::group_barrier(item.get_group());

        const float* decay = carry_decay +
            (static_cast<int64_t>(head_id) * num_virtual_chunks + chunk_id) *
            kCarriesPerSuperTile * head_dim +
            static_cast<int64_t>(sub_chunk) * head_dim;
        auto state_weights_tensor = [&]() {
          auto layout = make_layout(
              make_shape(kCarryTokens, head_dim),
              make_stride(head_dim, _1{}));
          if constexpr (FuseIntermediatesInSlm) {
            return make_tensor(
                make_smem_ptr(
                    fused_state_weights + sub_chunk_start * head_dim),
                layout);
          } else {
            return make_tensor(
                make_gmem_ptr(state_weights + sub_chunk_offset), layout);
          }
        }();
        auto value_updates_tensor = [&]() {
          auto layout = make_layout(
              make_shape(kCarryTokens, head_dim),
              make_stride(head_dim, _1{}));
          if constexpr (FuseIntermediatesInSlm) {
            return make_tensor(
                make_smem_ptr(
                    fused_value_updates + sub_chunk_start * head_dim),
                layout);
          } else {
            return make_tensor(
                make_gmem_ptr(value_updates + sub_chunk_offset), layout);
          }
        }();
        auto value_updates_t = [&]() {
          auto layout = make_layout(
              make_shape(head_dim, kCarryTokens),
              make_stride(_1{}, head_dim));
          if constexpr (FuseIntermediatesInSlm) {
            return make_tensor(
                make_smem_ptr(
                    fused_value_updates + sub_chunk_start * head_dim),
                layout);
          } else {
            return make_tensor(
                make_gmem_ptr(value_updates + sub_chunk_offset), layout);
          }
        }();
        auto query_with_decay_tensor = make_tensor(
            make_gmem_ptr(query_with_decay + sub_chunk_offset),
            make_layout(
                make_shape(rows, head_dim), make_stride(head_dim, _1{})));
        auto key_with_inverse_decay_tensor_t = make_tensor(
            make_gmem_ptr(key_with_inverse_decay + sub_chunk_offset),
            make_layout(
            make_shape(head_dim, kCarryTokens),
                make_stride(_1{}, head_dim)));
        auto output_correction_tensor = [&]() {
          if constexpr (FuseIntermediatesInSlm) {
            return make_tensor(
                make_smem_ptr(
                    output_correction +
              static_cast<int64_t>(sub_chunk) *
                kCarryTokens * kCarryTokens),
            make_layout(
              make_shape(kCarryTokens, kCarryTokens),
              make_stride(kCarryTokens, _1{})));
          } else {
          const int64_t matrix_offset =
            (static_cast<int64_t>(head_id) * num_virtual_chunks +
             chunk_id) * kCompactMatrixElements +
            static_cast<int64_t>(sub_chunk) *
              kCarryTokens * kCarryTokens;
            return make_tensor(
            make_gmem_ptr(output_correction + matrix_offset),
                make_layout(
              make_shape(rows, kCarryTokens),
              make_stride(kCarryTokens, _1{})));
          }
        }();

        const int output_token_start =
            sequence_start + tile_token_start + sub_chunk_start;
        const int first_output_token = token_indices == nullptr
            ? output_token_start
            : token_indices[output_token_start];
        bool output_contiguous = true;
        if (token_indices != nullptr) {
          bool lane_contiguous = true;
          for (int token = lane; token < rows; token += kSubgroupSize) {
            lane_contiguous &=
                token_indices[output_token_start + token] ==
                first_output_token + token;
          }
          output_contiguous =
              sycl::all_of_group(subgroup, lane_contiguous);
        }
        auto output_tensor = make_tensor(
            make_gmem_ptr(
                core_attn_out +
                static_cast<int64_t>(first_output_token) * num_heads *
                    head_dim +
                static_cast<int64_t>(head_id) * head_dim),
            make_layout(
                make_shape(rows, head_dim),
                make_stride(num_heads * head_dim, _1{})));

        Tensor value_updates_identity =
            make_identity_tensor(value_updates_tensor.shape());
        Tensor output_identity = make_identity_tensor(output_tensor.shape());
        auto value_updates_copy_tensor = [&]() {
          auto layout = make_layout(
            make_shape(kCarryTokens, head_dim),
            make_stride(head_dim, _1{}));
          if constexpr (FuseIntermediatesInSlm) {
          return make_tensor(
                make_gmem_ptr(query_with_decay + sub_chunk_offset), layout);
          } else {
          return make_tensor(
            make_gmem_ptr(value_updates + sub_chunk_offset), layout);
          }
        }();
        auto copy_value_updates_c =
          get_block_2d_copy_C<void>(row_mma, value_updates_copy_tensor);
        auto copy_value_updates_d =
          get_block_2d_copy_D<void>(row_mma, value_updates_copy_tensor);
        auto thread_copy_value_updates_c =
            copy_value_updates_c.get_slice(local_id);
        auto thread_copy_value_updates_d =
            copy_value_updates_d.get_slice(local_id);
        auto copy_output = get_block_2d_copy_D<void>(row_mma, output_tensor);
        auto thread_copy_output = copy_output.get_slice(local_id);

        auto store_output =
            [&](auto& output_accumulator,
                auto const& output_tile,
                int value_tile) {
              if (output_contiguous) {
                auto output_fragment =
                    thread_copy_output.partition_sg_fragment_S(output_tile);
                auto output_destination =
                    thread_copy_output.partition_D(output_tile);
                reorder(output_accumulator, output_fragment);
                copy(copy_output, output_fragment, output_destination);
                return;
              }
              CUTE_UNROLL
              for (int n_block = 0;
                   n_block < row_subgroup_n / kSubgroupSize;
                   ++n_block) {
                const int column = value_tile * kSuperTileTokens +
                    row_subgroup_n_start + n_block * kSubgroupSize + lane;
                CUTE_UNROLL
                for (int row_offset = 0;
                     row_offset < row_subgroup_m;
                     ++row_offset) {
                  const int row = row_subgroup_m_start + row_offset;
                  if (row >= rows) {
                    continue;
                  }
                  const int64_t output_row =
                      token_indices[output_token_start + row];
                  core_attn_out[
                      output_row * num_heads * head_dim +
                      static_cast<int64_t>(head_id) * head_dim + column] =
                      static_cast<T>(output_accumulator(
                          n_block * row_subgroup_m + row_offset));
                }
              }
            };
        auto accumulate_and_store_output =
            [&](auto& output_accumulator,
                auto const& output_tile,
                int value_tile) {
              if constexpr (FuseIntermediatesInSlm) {
                mma_helpers::run_gemm_slm_ab(
                    output_correction_tensor,
                    value_updates_t,
                    output_accumulator,
                    0,
                    value_tile,
                    correction_mma);
              } else {
                mma_helpers::run_gemm_single_k(
                    output_correction_tensor,
                    value_updates_t,
                    output_accumulator,
                  0,
                  value_tile,
                    correction_mma);
              }
              store_output(output_accumulator, output_tile, value_tile);
            };

        if (has_previous_state) {
          for (int value_tile = value_group;
               value_tile < num_dimension_tiles;
               value_tile += value_groups) {
            Tensor value_updates_tile = local_tile(
                value_updates_identity,
                row_tile,
                make_coord(0, value_tile, 0),
                Step<_1, _1, X>{});
            Tensor output_tile = local_tile(
                output_identity,
                row_tile,
                make_coord(0, value_tile, 0),
                Step<_1, _1, X>{});
            auto projected_state =
                row_thread_mma.partition_sg_fragment_C(value_updates_tile);
            auto output_accumulator =
                row_thread_mma.partition_sg_fragment_C(output_tile);
            clear(projected_state);
            clear(output_accumulator);
            if constexpr (FuseIntermediatesInSlm) {
              mma_helpers::run_fused_a_gemm_slm_a1(
                state_weights_tensor,
                query_with_decay_tensor,
                state_tensor,
                projected_state,
                output_accumulator,
                0,
                0,
                value_tile,
                row_mma);
            } else {
              run_fused_a_gemm(
                state_weights_tensor,
                query_with_decay_tensor,
                state_tensor,
                projected_state,
                output_accumulator,
                0,
                0,
                value_tile,
                row_mma);
            }

            auto value_updates_fragment =
                thread_copy_value_updates_c.partition_sg_fragment_D(
                    value_updates_tile);
            if constexpr (FuseIntermediatesInSlm) {
              auto value_updates_slm_tile = local_tile(
                value_updates_tensor,
                row_tile,
                make_coord(0, value_tile, 0),
                Step<_1, _1, X>{});
                auto slm_load = mma_helpers::make_workgroup_slm_copy(
                  value_updates_slm_tile, copy_value_updates_c);
              auto thread_slm_load = slm_load.get_slice(local_id);
              auto value_updates_source =
                thread_slm_load.partition_S(value_updates_slm_tile);
              auto value_updates_destination =
                thread_slm_load.retile_D(value_updates_fragment);
              copy(
                slm_load,
                value_updates_source,
                value_updates_destination);
            } else {
              auto value_updates_source =
                thread_copy_value_updates_c.partition_S(
                  value_updates_tile);
              copy(
                copy_value_updates_c,
                value_updates_source,
                value_updates_fragment);
            }
            auto projected_fragment =
                thread_copy_value_updates_c.partition_sg_fragment_D(
                    value_updates_tile);
            reorder(projected_state, projected_fragment);
            CUTE_UNROLL
            for (int index = 0; index < projected_fragment.size(); ++index) {
              value_updates_fragment(index) -= projected_fragment(index);
            }
            if constexpr (FuseIntermediatesInSlm) {
              auto value_updates_slm_tile = local_tile(
                value_updates_tensor,
                row_tile,
                make_coord(0, value_tile, 0),
                Step<_1, _1, X>{});
              mma_helpers::store_accumulator_to_slm(
                value_updates_fragment,
                value_updates_slm_tile,
                row_mma);
            } else {
              auto value_updates_output_fragment =
                thread_copy_value_updates_d.partition_sg_fragment_S(
                  value_updates_tile);
              auto value_updates_destination =
                thread_copy_value_updates_d.partition_D(
                  value_updates_tile);
              reorder(
                value_updates_fragment,
                value_updates_output_fragment);
              copy(
                copy_value_updates_d,
                value_updates_output_fragment,
                value_updates_destination);
            }

            sycl::group_barrier(item.get_group());
            accumulate_and_store_output(
                output_accumulator, output_tile, value_tile);
          }
        } else {
          for (int value_tile = value_group;
               value_tile < num_dimension_tiles;
               value_tile += value_groups) {
            Tensor output_tile = local_tile(
                output_identity,
                row_tile,
                make_coord(0, value_tile, 0),
                Step<_1, _1, X>{});
            auto output_accumulator =
                row_thread_mma.partition_sg_fragment_C(output_tile);
            clear(output_accumulator);
            accumulate_and_store_output(
                output_accumulator, output_tile, value_tile);
          }
        }

#if DEEPKLOX_KDA_XE3_CHUNK_NEXT_SUBCHUNK_PREFETCH == 1
  if constexpr (!FuseIntermediatesInSlm) {
        int next_local_chunk = local_chunk;
        int next_sub_chunk = sub_chunk + 1;
        if (next_sub_chunk == kCarriesPerSuperTile) {
          next_sub_chunk = 0;
          ++next_local_chunk;
        }
        if (next_local_chunk < current_chunks) {
          const int next_tile_token_start =
              next_local_chunk * kSuperTileTokens;
          const int next_tile_valid = sycl::min(
              kSuperTileTokens, sequence_length - next_tile_token_start);
          const int next_sub_chunk_start = next_sub_chunk * kCarryTokens;
          if (next_sub_chunk_start < next_tile_valid) {
            const int next_chunk_id =
                chunks_before_sequence + next_local_chunk;
            const int64_t next_operand_offset =
                static_cast<int64_t>(head_id) * padded_tokens * head_dim +
              static_cast<int64_t>(next_chunk_id) * kSuperTileTokens *
                head_dim;
            const int64_t next_sub_chunk_offset = next_operand_offset +
                static_cast<int64_t>(next_sub_chunk_start) * head_dim;
            auto next_state_weights = make_tensor(
                make_gmem_ptr(state_weights + next_sub_chunk_offset),
                make_layout(
                make_shape(kCarryTokens, head_dim),
                    make_stride(head_dim, _1{})));
            auto next_value_updates = make_tensor(
                make_gmem_ptr(value_updates + next_sub_chunk_offset),
                make_layout(
                make_shape(kCarryTokens, head_dim),
                    make_stride(head_dim, _1{})));
            auto next_query_with_decay = make_tensor(
                make_gmem_ptr(query_with_decay + next_sub_chunk_offset),
                make_layout(
                make_shape(kCarryTokens, head_dim),
                    make_stride(head_dim, _1{})));
            auto next_key_with_inverse_decay_t = make_tensor(
                make_gmem_ptr(
                    key_with_inverse_decay + next_sub_chunk_offset),
                make_layout(
                    make_shape(head_dim, kCarryTokens),
                    make_stride(_1{}, head_dim)));
            auto next_output_correction = make_tensor(
                make_gmem_ptr(
                    output_correction +
                    (static_cast<int64_t>(head_id) * num_virtual_chunks +
                     next_chunk_id) * kCompactMatrixElements +
                    static_cast<int64_t>(next_sub_chunk) *
                        kCarryTokens * kCarryTokens),
                make_layout(
                    make_shape(kCarryTokens, kCarryTokens),
                    make_stride(kCarryTokens, _1{})));
            mma_helpers::prefetch_a<4>(next_state_weights, 0, row_mma);
            mma_helpers::prefetch_a<4>(next_value_updates, 0, row_mma);
            mma_helpers::prefetch_a<4>(next_query_with_decay, 0, row_mma);
            mma_helpers::prefetch_a<1>(
              next_output_correction, 0, correction_mma);
            for (int key_tile = 0;
                 key_tile < num_dimension_tiles;
                 ++key_tile) {
              mma_helpers::prefetch_b<1>(
                  next_key_with_inverse_decay_t, key_tile, state_mma);
            }
          }
        }
        }
#endif
        sycl::group_barrier(item.get_group());
        auto initialize_state =
            [&](auto& state_accumulator, auto const& state_output_tile) {
              if (has_previous_state) {
                auto state_source =
                    thread_copy_state_c.partition_S(state_output_tile);
                auto state_fragment =
                    thread_copy_state_c.partition_sg_fragment_D(
                        state_output_tile);
                copy(copy_state_c, state_source, state_fragment);
                reorder(state_fragment, state_accumulator);
              } else {
                clear(state_accumulator);
              }
            };
        auto scale_and_store_state =
            [&](auto& state_accumulator,
                auto const& state_output_tile,
                int key_tile) {
              CUTE_UNROLL
              for (int n_block = 0;
                   n_block < state_subgroup_n / kSubgroupSize;
                   ++n_block) {
                const int column = key_tile * kSuperTileTokens +
                    state_subgroup_n_start + n_block * kSubgroupSize + lane;
                const float scale = decay[column];
                CUTE_UNROLL
                for (int row_offset = 0;
                     row_offset < state_subgroup_m;
                     ++row_offset) {
                  state_accumulator(
                      n_block * state_subgroup_m + row_offset) *= scale;
                }
              }
              auto state_fragment =
                  thread_copy_state_d.partition_sg_fragment_S(
                      state_output_tile);
              auto state_destination =
                  thread_copy_state_d.partition_D(state_output_tile);
              reorder(state_accumulator, state_fragment);
              copy(copy_state_d, state_fragment, state_destination);
            };

        for (int value_tile = value_group;
             value_tile < num_dimension_tiles;
             value_tile += value_groups) {
          int key_tile = 0;
          for (; key_tile + 1 < num_dimension_tiles; key_tile += 2) {
            Tensor state_output_tile_0 = local_tile(
                state_identity,
                state_tile,
                make_coord(value_tile, key_tile, 0),
                Step<_1, _1, X>{});
            Tensor state_output_tile_1 = local_tile(
                state_identity,
                state_tile,
                make_coord(value_tile, key_tile + 1, 0),
                Step<_1, _1, X>{});
            auto state_accumulator_0 =
                state_thread_mma.partition_sg_fragment_C(state_output_tile_0);
            auto state_accumulator_1 =
                state_thread_mma.partition_sg_fragment_C(state_output_tile_1);
            initialize_state(state_accumulator_0, state_output_tile_0);
            initialize_state(state_accumulator_1, state_output_tile_1);
            if constexpr (FuseIntermediatesInSlm) {
              mma_helpers::run_fused_b_gemm_slm_a(
                  value_updates_t,
                  key_with_inverse_decay_tensor_t,
                  key_with_inverse_decay_tensor_t,
                  state_accumulator_0,
                  state_accumulator_1,
                  value_tile,
                  key_tile,
                  key_tile + 1,
                  state_mma);
            } else {
              run_fused_b_gemm(
                  value_updates_t,
                  key_with_inverse_decay_tensor_t,
                  key_with_inverse_decay_tensor_t,
                  state_accumulator_0,
                  state_accumulator_1,
                  value_tile,
                  key_tile,
                  key_tile + 1,
                  state_mma);
            }
            scale_and_store_state(
                state_accumulator_0, state_output_tile_0, key_tile);
            scale_and_store_state(
                state_accumulator_1, state_output_tile_1, key_tile + 1);
          }
          for (; key_tile < num_dimension_tiles; ++key_tile) {
            Tensor state_output_tile = local_tile(
                state_identity,
                state_tile,
                make_coord(value_tile, key_tile, 0),
                Step<_1, _1, X>{});
            auto state_accumulator =
                state_thread_mma.partition_sg_fragment_C(state_output_tile);
            initialize_state(state_accumulator, state_output_tile);
            if constexpr (FuseIntermediatesInSlm) {
              mma_helpers::run_gemm_slm_a(
                  value_updates_t,
                  key_with_inverse_decay_tensor_t,
                  state_accumulator,
                  value_tile,
                  key_tile,
                  state_mma);
            } else {
              run_gemm(
                  value_updates_t,
                  key_with_inverse_decay_tensor_t,
                  state_accumulator,
                  value_tile,
                  key_tile,
                  state_mma);
            }
            scale_and_store_state(
                state_accumulator, state_output_tile, key_tile);
          }
        }
      }
    }
    return;
  }
}

template <typename T, typename StateT, int VectorWidth>
class KdaXe3PrepareKernel;

template <typename T, typename StateT>
class KdaXe3ComputeWuKernel;

template <typename T, typename StateT>
class KdaXe3CarryKernel;

template <typename T, typename StateT, int VectorWidth>
class KdaXe3FusedPipelineKernel;

template <typename T, typename StateT, int VectorWidth>
class KdaXe3PrepareWuKernel;

template <typename T, typename StateT>
bool launch_kda_xe3_pipeline(
    sycl::queue& queue,
    T* output,
    const T* q,
    const T* k,
    const T* v,
    const T* raw_gate,
    const float* raw_beta,
    const float* a_log,
    const float* dt_bias,
    float lower_bound,
    int* saturated,
    const KdaXe3Workspace<T>& workspace,
    StateT* recurrent_state,
    int64_t recurrent_state_stride_0,
    const int* sequence_offsets,
    const int* state_indices,
    int batch_size,
    int state_rows,
    int padded_tokens,
    int num_heads,
    int head_dim,
    int multiprocessor_count,
    bool use_fused_pipeline,
    const std::function<bool()>* abort_after_prepare) {
  T* key_with_decay = workspace.key_with_decay;
  T* key_with_inverse_decay = workspace.key_with_inverse_decay;
  T* query_with_decay = workspace.query_with_decay;
  T* padded_values = workspace.padded_values;
  T* inverse_matrix = workspace.inverse_matrix;
  T* output_correction = workspace.output_correction;
  T* state_weights = workspace.state_weights;
  T* value_updates = workspace.value_updates;
  float* carry_decay = workspace.carry_decay;
  auto dpas = XE_DPAS_TT<8, float, T>{};
  const bool debug_stage_sync =
      env_flag_on("DEEPKLOX_KDA_XE3_CHUNK_DEBUG_STAGE_SYNC");

  namespace syclex = sycl::ext::oneapi::experimental;
  namespace intelex = sycl::ext::intel::experimental;

  using PrepareMMA = typename cute::TiledMMAHelper<
      cute::MMA_Atom<decltype(dpas)>,
      cute::Layout<typename KdaXe3PrepareMmaPolicy::WGTile>,
      typename KdaXe3PrepareMmaPolicy::SGLayout>::TiledMMA;
  using ComputeWuMMA = typename cute::TiledMMAHelper<
      cute::MMA_Atom<decltype(dpas)>,
      cute::Layout<typename KdaXe3ComputeWuMmaPolicy::WGTile>,
      typename KdaXe3ComputeWuMmaPolicy::SGLayout>::TiledMMA;
    using CorrectionMMA = typename cute::TiledMMAHelper<
      cute::MMA_Atom<decltype(dpas)>,
      cute::Layout<typename KdaXe3CorrectionMmaPolicy::WGTile>,
      typename KdaXe3CorrectionMmaPolicy::SGLayout>::TiledMMA;
  using CarryMMA = typename cute::TiledMMAHelper<
      cute::MMA_Atom<decltype(dpas)>,
      cute::Layout<typename KdaXe3CarryMmaPolicy::WGTile>,
      typename KdaXe3CarryMmaPolicy::SGLayout>::TiledMMA;
  using CarryStateMMA = typename cute::TiledMMAHelper<
      cute::MMA_Atom<decltype(dpas)>,
      cute::Layout<typename KdaXe3StateMmaPolicy::WGTile>,
      typename KdaXe3StateMmaPolicy::SGLayout>::TiledMMA;

  static_assert(8 * cute::detail::subgroup_size == 128);
  static_assert(
      8 * cute::size(PrepareMMA{}) == cute::size(CarryMMA{}) &&
      cute::size(ComputeWuMMA{}) == cute::size(CarryMMA{}) &&
      cute::size(CorrectionMMA{}) == cute::size(CarryMMA{}) &&
      cute::size(CarryStateMMA{}) == cute::size(CarryMMA{}),
      "fused Xe3 pipeline MMAs must span the same work-group");

  if (use_fused_pipeline) {
    const int workgroup_size = cute::size(CarryMMA{});
    sycl::range<3> local(1, 1, workgroup_size);
    sycl::range<3> global(batch_size, num_heads, 1);
    const int prepare_slm_size = 8 * head_dim + 2 * kSuperTileTokens;
    const int fused_matrix_elements =
      2 * kCompactMatrixElements;
    const int fused_wu_elements =
      2 * kSuperTileTokens * head_dim;
    const int fused_payload_slm_size =
      ((fused_matrix_elements + fused_wu_elements) * sizeof(T) +
       sizeof(float) - 1) /
      sizeof(float);
    const int slm_size = prepare_slm_size + fused_payload_slm_size;

    // The fused kernel reaches recurrent state in its final phase, so order
    // any asynchronous state initialization before the submission.
    queue.ext_oneapi_submit_barrier();
    struct Kernel {
      T* key_with_decay;
      T* key_with_inverse_decay;
      T* query_with_decay;
      T* padded_values;
      float* carry_decay;
      T* output;
      const T* q;
      const T* k;
      const T* v;
      const T* raw_gate;
      const float* raw_beta;
      const float* a_log;
      const float* dt_bias;
      float lower_bound;
      StateT* recurrent_state;
      int64_t recurrent_state_stride_0;
      const int* sequence_offsets;
      const int* state_indices;
      int batch_size;
      int state_rows;
      int padded_tokens;
      int num_heads;
      int head_dim;
      int prepare_slm_size;
      int slm_size;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE),
            syclex::work_group_scratch_size(slm_size * sizeof(float))};
      }

      void operator()(sycl::nd_item<3> item) const {
        float* local_memory = deepklox::scratch_ptr<float>();
        const int batch_id = static_cast<int>(item.get_group(0));
        const int sequence_length =
            sequence_offsets[batch_id + 1] - sequence_offsets[batch_id];
        const int chunk_count =
            (sequence_length + kSuperTileTokens - 1) / kSuperTileTokens;
        float* slm = local_memory;
        T* fused_matrix_slm =
          reinterpret_cast<T*>(slm + prepare_slm_size);
        T* fused_inverse_matrix = fused_matrix_slm;
        T* fused_output_correction =
          fused_inverse_matrix + kCompactMatrixElements;
        T* fused_wu_slm =
          fused_output_correction + kCompactMatrixElements;
        for (int local_chunk = 0;
             local_chunk < chunk_count;
             ++local_chunk) {
            kda_xe3_prepare<T, 8, PrepareMMA, true, false>(
              local_memory,
              fused_inverse_matrix,
              fused_output_correction,
              key_with_decay,
              key_with_inverse_decay,
              query_with_decay,
              nullptr,
              nullptr,
              padded_values,
              carry_decay,
              q,
              k,
              v,
              raw_gate,
              raw_beta,
              a_log,
              dt_bias,
              lower_bound,
              nullptr,
              sequence_offsets,
              nullptr,
              padded_tokens,
              batch_size,
              num_heads,
              head_dim,
              batch_id,
              local_chunk);
          sycl::group_barrier(item.get_group());
          kda_xe3_carry<
              T,
              StateT,
              ComputeWuMMA,
              CorrectionMMA,
              CarryMMA,
              CarryStateMMA,
              true>(
              output,
              fused_output_correction,
              nullptr,
              nullptr,
              fused_inverse_matrix,
              key_with_decay,
              padded_values,
              v,
              fused_wu_slm,
              query_with_decay,
              key_with_inverse_decay,
              carry_decay,
              recurrent_state,
              recurrent_state_stride_0,
              sequence_offsets,
              state_indices,
              nullptr,
              nullptr,
              batch_size,
              state_rows,
              padded_tokens,
              num_heads,
              head_dim,
              1,
              local_chunk,
              1,
              nullptr);
          sycl::group_barrier(item.get_group());
        }
      }
    };
    deepklox::nd_launch<KdaXe3FusedPipelineKernel<T, StateT, 8>>(
        queue, sycl::nd_range<3>{global * local, local},
        Kernel{key_with_decay, key_with_inverse_decay, query_with_decay,
               padded_values, carry_decay, output, q, k, v, raw_gate,
               raw_beta, a_log, dt_bias, lower_bound, recurrent_state,
               recurrent_state_stride_0, sequence_offsets, state_indices,
               batch_size, state_rows, padded_tokens, num_heads, head_dim,
               prepare_slm_size, slm_size});
    if (debug_stage_sync) {
      queue.wait_and_throw();
    }
    return true;
  }

  const int max_chunks = padded_tokens / kSuperTileTokens;
  const int chunk_workgroup_cap = env_int_or(
      "DEEPKLOX_KDA_XE3_CHUNK_WORKGROUP_CAP", 2048);
  const int chunk_workgroups = std::min(max_chunks, chunk_workgroup_cap);
  const int chunk_head_workgroups = chunk_workgroups * num_heads;
    const char* prepare_wu_setting =
      std::getenv("DEEPKLOX_KDA_XE3_FUSE_PREPARE_WU");
    const bool fuse_prepare_wu = abort_after_prepare == nullptr &&
      (prepare_wu_setting == nullptr ||
       env_flag_on("DEEPKLOX_KDA_XE3_FUSE_PREPARE_WU"));

  if (fuse_prepare_wu) {
    const int workgroup_size = cute::size(CarryMMA{});
    sycl::range<3> local(1, 1, workgroup_size);
    sycl::range<3> global(1, chunk_head_workgroups, 1);
    const int prepare_slm_size = 8 * head_dim + 2 * kSuperTileTokens;
    const int matrix_slm_size =
      (static_cast<size_t>(2 * kCompactMatrixElements) * sizeof(T) + sizeof(float) - 1) /
      sizeof(float);
    const int factor_slm_size =
      (static_cast<size_t>(2 * kSuperTileTokens * head_dim) * sizeof(T) + sizeof(float) - 1) /
      sizeof(float);
    struct Kernel {
      T* output_correction;
      T* state_weights;
      T* value_updates;
      T* key_with_decay;
      T* key_with_inverse_decay;
      T* query_with_decay;
      T* padded_values;
      float* carry_decay;
      const T* q;
      const T* k;
      const T* v;
      const T* raw_gate;
      const float* raw_beta;
      const float* a_log;
      const float* dt_bias;
      float lower_bound;
      const int* sequence_offsets;
      int padded_tokens;
      int batch_size;
      int num_heads;
      int head_dim;
      int prepare_slm_size;
      int matrix_slm_size;
      int chunk_workgroups;
      int slm_size;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE),
            syclex::work_group_scratch_size(slm_size * sizeof(float))};
      }

      void operator()(sycl::nd_item<3> item) const {
        float* local_memory = deepklox::scratch_ptr<float>();
        int flat_chunk =
          static_cast<int>(item.get_group(1)) / num_heads;
        const int head_id = static_cast<int>(item.get_group(1)) % num_heads;
        const int local_id = static_cast<int>(item.get_local_linear_id());
        constexpr int kWorkgroupSize = 8 * kSubgroupSize;
        constexpr int kCopyWidth = 8;
        static_assert(kCompactMatrixElements == kWorkgroupSize * kCopyWidth);
        float* slm = local_memory;
        T* local_inverse = reinterpret_cast<T*>(slm + prepare_slm_size);
        T* local_correction = local_inverse + kCompactMatrixElements;
        T* local_key_with_decay = reinterpret_cast<T*>(
          slm + prepare_slm_size + matrix_slm_size);
        T* local_query_with_decay =
          local_key_with_decay + kSuperTileTokens * head_dim;
        const int num_virtual_chunks = padded_tokens / kSuperTileTokens;
        while (flat_chunk < num_virtual_chunks) {
          int batch_id = -1;
          int chunks_before_sequence = 0;
          int local_chunk = 0;
          for (int sequence = 0; sequence < batch_size; ++sequence) {
            const int sequence_length =
              sequence_offsets[sequence + 1] - sequence_offsets[sequence];
            const int sequence_chunks =
              (sequence_length + kSuperTileTokens - 1) / kSuperTileTokens;
            if (flat_chunk < chunks_before_sequence + sequence_chunks) {
              batch_id = sequence;
              local_chunk = flat_chunk - chunks_before_sequence;
              break;
            }
            chunks_before_sequence += sequence_chunks;
          }
          if (batch_id < 0) {
            return;
          }
          kda_xe3_prepare<T, 8, PrepareMMA, true, true>(
            local_memory, local_inverse, local_correction,
            key_with_decay, key_with_inverse_decay, query_with_decay,
            local_key_with_decay, local_query_with_decay,
            padded_values, carry_decay, q, k, v, raw_gate, raw_beta,
            a_log, dt_bias, lower_bound, nullptr, sequence_offsets,
            nullptr, padded_tokens, batch_size, num_heads, head_dim,
            batch_id, local_chunk);
          sycl::group_barrier(item.get_group());
          T* correction_out = output_correction +
            (static_cast<int64_t>(head_id) * num_virtual_chunks +
             flat_chunk) * kCompactMatrixElements;
          const int copy_offset = local_id * kCopyWidth;
          store_vector<T, kCopyWidth>(
              correction_out + copy_offset,
              load_vector<T, kCopyWidth>(local_correction + copy_offset));
          sycl::group_barrier(item.get_group());
          kda_xe3_compute_wu<T, ComputeWuMMA, true>(
            local_inverse, state_weights, value_updates,
            local_key_with_decay, padded_values, v, sequence_offsets,
            nullptr, padded_tokens, batch_size, num_heads, head_dim,
            batch_id, local_chunk);
          sycl::group_barrier(item.get_group());
          flat_chunk += chunk_workgroups;
        }
      }
    };
    deepklox::nd_launch<KdaXe3PrepareWuKernel<T, StateT, 8>>(
        queue, sycl::nd_range<3>{global * local, local},
        Kernel{output_correction, state_weights, value_updates,
               key_with_decay, key_with_inverse_decay, query_with_decay,
               padded_values, carry_decay, q, k, v, raw_gate, raw_beta,
               a_log, dt_bias, lower_bound, sequence_offsets, padded_tokens,
               batch_size, num_heads, head_dim, prepare_slm_size,
               matrix_slm_size, chunk_workgroups,
               prepare_slm_size + matrix_slm_size + factor_slm_size});
      } else {
    const int workgroup_size = cute::size(CarryMMA{});
    sycl::range<3> local(1, 1, workgroup_size);
    sycl::range<3> global(1, chunk_head_workgroups, 1);
    const int slm_size = 8 * head_dim + 2 * kSuperTileTokens;
    struct Kernel {
      T* inverse_matrix;
      T* output_correction;
      T* key_with_decay;
      T* key_with_inverse_decay;
      T* query_with_decay;
      T* padded_values;
      float* carry_decay;
      const T* q;
      const T* k;
      const T* v;
      const T* raw_gate;
      const float* raw_beta;
      const float* a_log;
      const float* dt_bias;
      float lower_bound;
      int* saturated;
      const int* sequence_offsets;
      int padded_tokens;
      int batch_size;
      int num_heads;
      int head_dim;
      int slm_size;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE),
            syclex::work_group_scratch_size(slm_size * sizeof(float))};
      }

      void operator()(sycl::nd_item<3>) const {
            float* local_memory = deepklox::scratch_ptr<float>();
            kda_xe3_prepare<T, 8, PrepareMMA, false, false>(
                local_memory,
                inverse_matrix,
                output_correction,
                key_with_decay,
                key_with_inverse_decay,
                query_with_decay,
              nullptr,
              nullptr,
                padded_values,
                carry_decay,
                q,
                k,
                v,
                raw_gate,
                raw_beta,
                a_log,
                dt_bias,
                lower_bound,
                saturated,
                sequence_offsets,
                nullptr,
                padded_tokens,
                batch_size,
                num_heads,
                head_dim,
                -1,
                -1);
      }
    };
    deepklox::nd_launch<KdaXe3PrepareKernel<T, StateT, 8>>(
        queue, sycl::nd_range<3>{global * local, local},
        Kernel{inverse_matrix, output_correction, key_with_decay,
               key_with_inverse_decay, query_with_decay, padded_values,
               carry_decay, q, k, v, raw_gate, raw_beta, a_log, dt_bias,
               lower_bound, saturated, sequence_offsets, padded_tokens,
               batch_size, num_heads, head_dim, slm_size});
  }

  // PyTorch's XPU queue may execute independent submissions out of order.
  // Publish prior state writes and prepare's workspace before ComputeWU.
  queue.ext_oneapi_submit_barrier();
  if (abort_after_prepare != nullptr && (*abort_after_prepare)()) {
    return false;
  }
  if (debug_stage_sync) {
    queue.wait_and_throw();
  }

  if (!fuse_prepare_wu) {
    const int workgroup_size = cute::size(ComputeWuMMA{});
    sycl::range<3> local(1, 1, workgroup_size);
    sycl::range<3> global(1, chunk_head_workgroups, 1);
    struct Kernel {
      T* inverse_matrix;
      T* state_weights;
      T* value_updates;
      T* key_with_decay;
      T* padded_values;
      const T* v;
      const int* sequence_offsets;
      int padded_tokens;
      int batch_size;
      int num_heads;
      int head_dim;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE)};
      }

      void operator()(sycl::nd_item<3>) const {
            kda_xe3_compute_wu<T, ComputeWuMMA>(
                inverse_matrix,
                state_weights,
                value_updates,
                key_with_decay,
                padded_values,
                v,
                sequence_offsets,
                nullptr,
                padded_tokens,
                batch_size,
                num_heads,
                head_dim);
      }
    };
    deepklox::nd_launch<KdaXe3ComputeWuKernel<T, StateT>>(
        queue, sycl::nd_range<3>{global * local, local},
        Kernel{inverse_matrix, state_weights, value_updates, key_with_decay,
               padded_values, v, sequence_offsets, padded_tokens, batch_size,
               num_heads, head_dim});
  }
  // Carry consumes the updates and the caller's asynchronously initialized
  // state.
  queue.ext_oneapi_submit_barrier();
  if (debug_stage_sync) {
    queue.wait_and_throw();
  }

  {
    const int workgroup_size = cute::size(CarryMMA{});
    const int target_work_items = carry_target_work_items(multiprocessor_count);
    const int value_groups = carry_value_groups(
        batch_size, num_heads, head_dim, target_work_items);
    sycl::range<3> local(1, 1, workgroup_size);
    sycl::range<3> global(batch_size, static_cast<size_t>(num_heads * value_groups), 1);
    struct Kernel {
      T* output;
      T* output_correction;
      T* state_weights;
      T* value_updates;
      T* query_with_decay;
      T* key_with_inverse_decay;
      float* carry_decay;
      StateT* recurrent_state;
      int64_t recurrent_state_stride_0;
      const int* sequence_offsets;
      const int* state_indices;
      int batch_size;
      int state_rows;
      int padded_tokens;
      int num_heads;
      int head_dim;
      int value_groups;
      int* saturated;

      auto get(syclex::properties_tag) const {
        return syclex::properties{
            syclex::sub_group_size<cute::detail::subgroup_size>,
            DEEPKLOX_GRF_PROP(DEEPKLOX_KDA_XE3_CHUNK_GRF_SIZE)};
      }

      void operator()(sycl::nd_item<3>) const {
            kda_xe3_carry<
              T,
              StateT,
              ComputeWuMMA,
              CorrectionMMA,
              CarryMMA,
              CarryStateMMA,
              false>(
                output,
                output_correction,
                state_weights,
                value_updates,
              nullptr,
              nullptr,
              nullptr,
              nullptr,
              nullptr,
                query_with_decay,
                key_with_inverse_decay,
                carry_decay,
                recurrent_state,
                recurrent_state_stride_0,
                sequence_offsets,
                state_indices,
                nullptr,
                nullptr,
                batch_size,
                state_rows,
                padded_tokens,
                num_heads,
                head_dim,
                value_groups,
                -1,
                -1,
                saturated);
      }
    };
    deepklox::nd_launch<KdaXe3CarryKernel<T, StateT>>(
        queue, sycl::nd_range<3>{global * local, local},
        Kernel{output, output_correction, state_weights, value_updates,
               query_with_decay, key_with_inverse_decay, carry_decay,
               recurrent_state, recurrent_state_stride_0, sequence_offsets,
               state_indices, batch_size, state_rows, padded_tokens, num_heads,
               head_dim, value_groups, saturated});
  }
  return true;
}

inline int64_t padded_token_count(int64_t batch_size, int64_t token_count) {
  const int64_t chunks =
      (token_count + kSuperTileTokens - 1) / kSuperTileTokens + batch_size;
  return chunks * kSuperTileTokens;
}

template <typename StateT>
bool launch_kda_xe3_hierarchical_prefill(
    sycl::queue& queue,
    at::Tensor& output,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& raw_gate,
    const at::Tensor& raw_beta,
    at::Tensor& recurrent_state,
    const at::Tensor& a_log,
    const at::Tensor& dt_bias,
    float lower_bound,
    const at::Tensor& sequence_offsets,
    const at::Tensor& state_indices,
    int64_t batch_size,
    int64_t token_count,
    int64_t num_heads,
    bool guard_decay_range,
    bool strict_decay_range) {
  constexpr int64_t head_dim = 128;
  const int64_t padded_tokens = padded_token_count(batch_size, token_count);
  const int64_t virtual_chunks = padded_tokens / kSuperTileTokens;
  const int multiprocessor_count =
      cutlass::KernelHardwareInfo::query_device_multiprocessor_count(0);
    const bool use_fused_pipeline =
      should_use_fused_xe3_pipeline(guard_decay_range);
  const bool needs_staged_workspace = !use_fused_pipeline;
  auto wide = at::empty(
      {needs_staged_workspace ? 6 : 4,
       num_heads,
       padded_tokens,
       head_dim},
      q.options());
  at::Tensor matrix_workspaces;
  if (needs_staged_workspace) {
    matrix_workspaces = at::empty(
        {2,
         num_heads,
         virtual_chunks,
         kCarriesPerSuperTile,
         kCarryTokens,
         kCarryTokens},
        q.options());
  }
  constexpr int64_t decay_tile_tokens = kCarryTokens;
  auto final_decay = at::empty(
      {num_heads, padded_tokens / decay_tile_tokens, head_dim},
      q.options().dtype(at::kFloat));

  at::Tensor saturated;
  int* saturated_ptr = nullptr;
  std::function<bool()> abort_after_prepare;
  const std::function<bool()>* abort_hook = nullptr;
  if (guard_decay_range) {
    // TODO: only when lower_bound is outside the safe decay range. Reading
    // `saturated` back forces a device-to-host sync between the prepare and
    // the main kernels; consider a device-side fallback instead.
    saturated = at::zeros({1}, q.options().dtype(at::kInt));
    saturated_ptr = ptr<int>(saturated);
    abort_after_prepare = [&saturated]() {
      return saturated.item<int32_t>() != 0;
    };
    abort_hook = &abort_after_prepare;
  }

  auto* base = ptr<cutlass::bfloat16_t>(wide);
  const int64_t plane = num_heads * padded_tokens * head_dim;
  auto* inverse_matrix = needs_staged_workspace
      ? ptr<cutlass::bfloat16_t>(matrix_workspaces)
      : nullptr;
  const int64_t matrix_plane =
      num_heads * virtual_chunks * kCompactMatrixElements;
  auto* output_correction = needs_staged_workspace
      ? inverse_matrix + matrix_plane
      : nullptr;
  auto* state_weights =
      needs_staged_workspace ? base + 4 * plane : nullptr;
  auto* value_updates =
      needs_staged_workspace ? base + 5 * plane : nullptr;
  KdaXe3Workspace<cutlass::bfloat16_t> workspace{
      base,
      base + plane,
      base + 2 * plane,
      base + 3 * plane,
      inverse_matrix,
      output_correction,
      state_weights,
      value_updates,
      ptr<float>(final_decay)};
  const bool completed = launch_kda_xe3_pipeline<cutlass::bfloat16_t, StateT>(
      queue,
      ptr<cutlass::bfloat16_t>(output),
      ptr<cutlass::bfloat16_t>(q),
      ptr<cutlass::bfloat16_t>(k),
      ptr<cutlass::bfloat16_t>(v),
      ptr<cutlass::bfloat16_t>(raw_gate),
      ptr<float>(raw_beta),
      ptr<float>(a_log),
      ptr<float>(dt_bias),
      lower_bound,
      saturated_ptr,
      workspace,
      ptr<StateT>(recurrent_state),
      recurrent_state.stride(0),
      ptr<int>(sequence_offsets),
      ptr<int>(state_indices),
      static_cast<int>(batch_size),
      static_cast<int>(recurrent_state.size(0)),
      static_cast<int>(padded_tokens),
      static_cast<int>(num_heads),
      static_cast<int>(head_dim),
      multiprocessor_count,
      use_fused_pipeline,
      abort_hook);

  TORCH_CHECK(
      completed || !strict_decay_range,
      "KDA hierarchical C16 prefill cumulative log-decay saturated the ",
      kDecayFloor,
      " floor; unset DEEPKLOX_KDA_XE3_CHUNK_STRICT to use the standalone "
      "C16 fallback");
  return completed;
}

} // namespace

std::tuple<at::Tensor, at::Tensor> kda_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& decay_logits,
    std::optional<at::Tensor> initial_state_) {
  TORCH_CHECK(q.is_xpu(), "q must be on XPU");
  TORCH_CHECK(k.is_xpu(), "k must be on XPU");
  TORCH_CHECK(v.is_xpu(), "v must be on XPU");
  TORCH_CHECK(decay_logits.is_xpu(), "decay_logits must be on XPU");

  TORCH_CHECK(q.dim() == 4, "q must have shape [batch, seqlen, heads, head_dim]");
  TORCH_CHECK(k.dim() == 4, "k must have shape [batch, seqlen, heads, head_dim]");
  TORCH_CHECK(v.dim() == 4, "v must have shape [batch, seqlen, heads, value_dim]");
  TORCH_CHECK(decay_logits.dim() == 3, "decay_logits must have shape [batch, seqlen, heads]");

  TORCH_CHECK(q.size(0) == k.size(0) && q.size(0) == v.size(0), "q/k/v batch sizes must match");
  TORCH_CHECK(q.size(1) == k.size(1) && q.size(1) == v.size(1), "q/k/v sequence lengths must match");
  TORCH_CHECK(q.size(2) == k.size(2) && q.size(2) == v.size(2), "q/k/v head counts must match");
  TORCH_CHECK(q.size(3) == k.size(3), "q/k head dimensions must match");
  TORCH_CHECK(decay_logits.size(0) == q.size(0) && decay_logits.size(1) == q.size(1) && decay_logits.size(2) == q.size(2),
              "decay_logits must match [batch, seqlen, heads] of q");

  TORCH_CHECK(decay_logits.scalar_type() == torch::kFloat32,
              "decay_logits must be float32");

  TORCH_CHECK(q.scalar_type() == k.scalar_type() && q.scalar_type() == v.scalar_type(),
              "q/k/v must have the same dtype");
  TORCH_CHECK(
      q.scalar_type() == torch::kBFloat16 || q.scalar_type() == torch::kFloat16,
      "q/k/v dtype must be bfloat16 or float16");

  const auto batch = q.size(0);
  const auto seqlen = q.size(1);
  const auto heads = q.size(2);
  const auto head_dim = q.size(3);
  const auto value_dim = v.size(3);
  TORCH_CHECK(heads * head_dim * 2 <= std::numeric_limits<int32_t>::max(),
              "kda_fwd: heads * head_dim row pitch in bytes exceeds int32 range");

  auto q_c = q.contiguous();
  auto k_c = k.contiguous();
  auto v_c = v.contiguous();
  auto decay_c = decay_logits.contiguous();

  auto acc_opts = q_c.options().dtype(torch::kFloat32);
  at::Tensor state;
  if (initial_state_.has_value()) {
    state = initial_state_.value().contiguous();
    TORCH_CHECK(state.is_xpu(), "initial_state must be on XPU");
    TORCH_CHECK(state.dim() == 4, "initial_state must have shape [batch, heads, head_dim, value_dim]");
    TORCH_CHECK(state.size(0) == batch && state.size(1) == heads && state.size(2) == head_dim && state.size(3) == value_dim,
                "initial_state shape must be [batch, heads, head_dim, value_dim]");
    // Legacy kda_fwd API should not mutate caller's initial_state tensor.
    // Always materialize a private fp32 state buffer.
    state = state.to(torch::kFloat32).clone();
  } else {
    state = torch::zeros({batch, heads, head_dim, value_dim}, acc_opts);
  }

  auto out = torch::empty({batch, seqlen, heads, value_dim}, v_c.options());

  const bool common_128x128 = (head_dim == 128 && value_dim == 128);
  const bool prefer_small_wg = (value_dim <= 128);

  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (is_xe3p_arch()) {
    if (q_c.scalar_type() == torch::kBFloat16) {
  if (prefer_small_wg) {
    launch_kda_fwd_kernel<sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16, 256, KdaSyclTlaPolicySmall<256>>(
    queue,
    ptr<sycl::ext::oneapi::bfloat16>(q_c),
    ptr<sycl::ext::oneapi::bfloat16>(k_c),
    ptr<sycl::ext::oneapi::bfloat16>(v_c),
    ptr<float>(decay_c),
    ptr<float>(state),
    ptr<sycl::ext::oneapi::bfloat16>(out),
    static_cast<int>(batch),
    static_cast<int>(seqlen),
    static_cast<int>(heads),
    static_cast<int>(head_dim),
    static_cast<int>(value_dim));
  } else {
    launch_kda_fwd_kernel<sycl::ext::oneapi::bfloat16, sycl::ext::oneapi::bfloat16, 256, KdaSyclTlaPolicy<256>>(
    queue,
    ptr<sycl::ext::oneapi::bfloat16>(q_c),
    ptr<sycl::ext::oneapi::bfloat16>(k_c),
    ptr<sycl::ext::oneapi::bfloat16>(v_c),
    ptr<float>(decay_c),
    ptr<float>(state),
    ptr<sycl::ext::oneapi::bfloat16>(out),
    static_cast<int>(batch),
    static_cast<int>(seqlen),
    static_cast<int>(heads),
    static_cast<int>(head_dim),
    static_cast<int>(value_dim));
  }
    } else {
  if (prefer_small_wg) {
    launch_kda_fwd_kernel<sycl::half, sycl::half, 256, KdaSyclTlaPolicySmall<256>>(
    queue,
    ptr<sycl::half>(q_c),
    ptr<sycl::half>(k_c),
    ptr<sycl::half>(v_c),
    ptr<float>(decay_c),
    ptr<float>(state),
    ptr<sycl::half>(out),
    static_cast<int>(batch),
    static_cast<int>(seqlen),
    static_cast<int>(heads),
    static_cast<int>(head_dim),
    static_cast<int>(value_dim));
  } else {
    launch_kda_fwd_kernel<sycl::half, sycl::half, 256, KdaSyclTlaPolicy<256>>(
    queue,
    ptr<sycl::half>(q_c),
    ptr<sycl::half>(k_c),
    ptr<sycl::half>(v_c),
    ptr<float>(decay_c),
    ptr<float>(state),
    ptr<sycl::half>(out),
    static_cast<int>(batch),
    static_cast<int>(seqlen),
    static_cast<int>(heads),
    static_cast<int>(head_dim),
    static_cast<int>(value_dim));
  }
    }
  } else {
    TORCH_CHECK(false, "kda_fwd: unsupported GPU architecture for runtime dispatch");
  }

  return {out, state};
}

namespace {

at::Tensor normalize_last_dim(const at::Tensor& x) {
  auto norm = at::sqrt(at::sum(x * x, {-1}, true));
  norm = at::clamp_min(norm, 1e-6);
  return x / norm;
}

// Sufficient condition for no two indices of t sharing an element: with dims
// of size > 1 sorted by stride, each stride is at least the span of the
// smaller-stride dims. Unlike has_internal_overlap, never answers TooHard.
bool kda_strides_non_overlapping(const at::Tensor& t) {
  std::vector<std::pair<int64_t, int64_t>> dims;  // (stride, size)
  for (int64_t d = 0; d < t.dim(); ++d) {
    if (t.size(d) > 1) {
      dims.emplace_back(t.stride(d), t.size(d));
    }
  }
  std::sort(dims.begin(), dims.end());
  int64_t span = 1;
  for (const auto& [stride, size] : dims) {
    if (stride < span) {
      return false;
    }
    span = stride * (size - 1) + span;
  }
  return true;
}

} // namespace

at::Tensor kda_prefill_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    const at::Tensor& cu_seqlens,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<double> lower_bound_,
    std::optional<double> scale_,
    bool need_sigmoid,
    bool use_qk_l2norm,
    const std::optional<at::Tensor>& out_,
    const std::optional<at::Tensor>& checkpoint_state,
    const std::optional<at::Tensor>& checkpoint_cu_starts,
    const std::optional<at::Tensor>& checkpoint_indices,
    int64_t checkpoint_every_n_tokens) {
  const bool want_checkpoints = checkpoint_state.has_value();
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && g.is_xpu(), "q/k/v/g must be on XPU");
  TORCH_CHECK(beta.is_xpu() && cu_seqlens.is_xpu() && state.is_xpu() && state_indices.is_xpu(),
              "beta/cu_seqlens/state/state_indices must be on XPU");
  TORCH_CHECK(A_log.is_xpu() && dt_bias.is_xpu(), "A_log/dt_bias must be on XPU");

  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && g.dim() == 3,
              "q/k/v/g must have shape [T, H, D(*)]");
  TORCH_CHECK(beta.dim() == 2, "beta must have shape [T, H]");
  TORCH_CHECK(cu_seqlens.dim() == 1, "cu_seqlens must have shape [B+1]");
  TORCH_CHECK(state.dim() == 4, "state must have shape [pool_size, H, Dv, D]");
  TORCH_CHECK(state_indices.dim() == 1, "state_indices must have shape [B]");
  TORCH_CHECK(A_log.dim() == 1, "A_log must have shape [H]");
  TORCH_CHECK(dt_bias.dim() == 2, "dt_bias must have shape [H, D]");

  const auto T = q.size(0);
  const auto H = q.size(1);
  const auto D = q.size(2);
  const auto Dv = v.size(2);
  TORCH_CHECK(H * D * 2 <= std::numeric_limits<int32_t>::max(),
              "kda_prefill: heads * head_dim row pitch in bytes exceeds int32 range");

  TORCH_CHECK(k.size(0) == T && k.size(1) == H && k.size(2) == D, "k must match q shape");
  TORCH_CHECK(g.size(0) == T && g.size(1) == H && g.size(2) == D, "g must match q shape");
  TORCH_CHECK(v.size(0) == T && v.size(1) == H, "v must have shape [T, H, Dv]");
  TORCH_CHECK(beta.size(0) == T && beta.size(1) == H, "beta must have shape [T, H]");
  TORCH_CHECK(A_log.size(0) == H, "A_log must have shape [H]");
  TORCH_CHECK(dt_bias.size(0) == H && dt_bias.size(1) == D, "dt_bias must have shape [H, D]");
  TORCH_CHECK(state.size(1) == H && state.size(2) == D && state.size(3) == Dv,
              "state must have shape [pool_size, H, Dv, D]");
  TORCH_CHECK(cu_seqlens.numel() >= 2, "cu_seqlens must contain at least [0, T]");
  TORCH_CHECK(state_indices.numel() == cu_seqlens.numel() - 1,
              "state_indices length must equal batch size");
  TORCH_CHECK(cu_seqlens.scalar_type() == at::kInt, "cu_seqlens must be int32");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt,
              "state_indices must be int32");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
              "q/k/v/g must be bfloat16 or float16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() &&
                  g.scalar_type() == q.scalar_type(),
              "q/k/v/g must have the same dtype");
  TORCH_CHECK(beta.scalar_type() == at::kFloat && A_log.scalar_type() == at::kFloat &&
                  dt_bias.scalar_type() == at::kFloat,
              "beta, A_log, and dt_bias must be float32");
  TORCH_CHECK(
      state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16,
      "state must be float32 or bfloat16");
  // Slots must be contiguous; stride(0) may exceed H * Dv * D (e.g. a page of
  // a larger KV cache).
  TORCH_CHECK(state.is_contiguous() ||
                  (state.stride(3) == 1 && state.stride(2) == D &&
                   state.stride(1) == Dv * D && state.stride(0) >= H * Dv * D),
              "state must have contiguous [H, Dv, D] slots");

  // kda_prefill has checked that the device is Xe3P.
  TORCH_CHECK(D == 128 && Dv == 128 && q.scalar_type() == at::kBFloat16,
              "kda_prefill: optimized FlashKDA currently requires BF16 D=Dv=128");

  const auto B = cu_seqlens.numel() - 1;
  TORCH_CHECK(B > 0, "kda_prefill requires at least one sequence");
  const int tile_capacity = ceil_div(static_cast<int>(T), 16) + static_cast<int>(B);
  auto q_c = q.contiguous();
  auto k_c = k.contiguous();
  auto v_c = v.contiguous();
  auto g_c = g.contiguous();
  auto beta_c = beta.contiguous();
  auto cu_c = cu_seqlens.contiguous();
  auto idx_c = state_indices.contiguous();
  auto A_c = A_log.contiguous();
  auto dt_c = dt_bias.contiguous();
  const bool use_native_int32_indices =
#if DEEPKLOX_KDA_NATIVE_INT32_INDICES == 1
      cu_c.scalar_type() == at::kInt && idx_c.scalar_type() == at::kInt;
#else
      false;
#endif
  auto cu_i64 = cu_c.scalar_type() == at::kLong || use_native_int32_indices
      ? cu_c : at::empty(cu_c.sizes(), cu_c.options().dtype(at::kLong));
  auto idx_i64 = idx_c.scalar_type() == at::kLong || use_native_int32_indices
      ? idx_c : at::empty(idx_c.sizes(), idx_c.options().dtype(at::kLong));
  // FlashKDA writes every row (zeros for pad slots and trailing tokens), so
  // only the other paths below need the output zero-filled.
  if (out_.has_value()) {
    TORCH_CHECK(out_->is_xpu() && out_->is_contiguous() &&
                    out_->scalar_type() == v_c.scalar_type() &&
                    out_->dim() == 3 && out_->size(0) == T &&
                    out_->size(1) == H && out_->size(2) == Dv,
                "out must be a contiguous [T, H, Dv] tensor of v's dtype");
  }
  auto out = out_.has_value() ? *out_ : at::empty({T, H, Dv}, v_c.options());
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  const float default_scale = 1.0f / std::sqrt(static_cast<float>(D));
  const bool chunk_scale_supported = !scale_.has_value() ||
      std::abs(static_cast<float>(*scale_) - default_scale) <= 1.0e-7f;
  const bool chunk_lower_bound_supported = !lower_bound_.has_value() ||
      static_cast<float>(*lower_bound_) < 0.0f;
  const KdaPrefillBackend backend = kda_prefill_backend();
  const bool strict_flashkda = is_flashkda_backend(backend) || want_checkpoints;
  const bool flashkda_contract =
      need_sigmoid && use_qk_l2norm && chunk_scale_supported;
  // An explicit FlashKDA backend never falls back to another path; the unset
  // default falls back to the dispatch below when FlashKDA declines. Only
  // FlashKDA writes checkpoints.
  TORCH_CHECK(
      !strict_flashkda || flashkda_contract,
      "flashkda declined: needs sigmoid beta, Q/K L2 normalization and the "
      "default D**-0.5 scale");
  if (flashkda_contract &&
      (backend != KdaPrefillBackend::kDefault || want_checkpoints)) {
    const FlashKdaMode mode = backend == KdaPrefillBackend::kFlashKdaFused
        ? FlashKdaMode::kFused
        : backend == KdaPrefillBackend::kFlashKdaDecomp
            ? FlashKdaMode::kDecomp : FlashKdaMode::kAuto;
    FlashKdaCheckpoints checkpoints;
    if (want_checkpoints) {
      // flash_kda_xe3 validates the grid tensors (int32 only: narrowing
      // int64 would wrap out-of-range rows onto valid ones).
      checkpoints = FlashKdaCheckpoints{
          *checkpoint_state, *checkpoint_cu_starts, *checkpoint_indices,
          checkpoint_every_n_tokens};
    }
    if (flash_kda_xe3(
            queue, out, q_c, k_c, v_c, g_c, beta_c, state, A_c, dt_c,
            static_cast<float>(lower_bound_.value_or(0.0)), cu_c,
            idx_c, B, T, H, D, mode, strict_flashkda,
            want_checkpoints ? &checkpoints : nullptr)) {
      return out;
    }
  }
  out.zero_();
  if (flashkda_contract && chunk_lower_bound_supported) {
  const float chunk_lower_bound = static_cast<float>(
        lower_bound_.value_or(0.0));
  const bool chunk_strict =
    env_flag_on("DEEPKLOX_KDA_XE3_CHUNK_STRICT");
  const bool skip_decay_guard =
    env_flag_on("DEEPKLOX_KDA_XE3_CHUNK_SKIP_DECAY_GUARD");
  const bool chunk_guard = !bounded_decay_range_is_safe(chunk_lower_bound) &&
      (chunk_strict || !skip_decay_guard);
    const bool completed = state.scalar_type() == at::kFloat
      ? launch_kda_xe3_hierarchical_prefill<float>(
          queue, out, q_c, k_c, v_c, g_c, beta_c, state, A_c, dt_c,
          chunk_lower_bound, cu_c, idx_c, B, T, H, chunk_guard,
          chunk_strict)
      : launch_kda_xe3_hierarchical_prefill<cutlass::bfloat16_t>(
          queue, out, q_c, k_c, v_c, g_c, beta_c, state, A_c, dt_c,
          chunk_lower_bound, cu_c, idx_c, B, T, H, chunk_guard,
          chunk_strict);
    if (completed) {
      return out;
    }
  }
  // The resident and chunk kernels below keep a float32 state. For a bf16
  // pool, run them on a float32 copy of only the B slots this call uses
  // (row b holds the slot of sequence b; pad slots map to -1) instead of the
  // whole pool, and write those slots back afterwards.
  // FIXME: fallback path only (bf16 pool that FlashKDA and the hierarchical
  // kernel decline). `nonzero` forces a device-to-host sync and the
  // zero-fill / index_select / index_copy_ add extra kernels; replace them
  // with a gather/scatter kernel that skips invalid slots. The zero fill is
  // not needed since the kernels below skip slot -1 rows.
  // The same staging handles a strided pool, which these kernels cannot index.
  const bool copy_legacy_state_back =
      state.scalar_type() == at::kBFloat16 || !state.is_contiguous();
  at::Tensor legacy_state = state;
  at::Tensor legacy_slots;
  at::Tensor legacy_rows;
  if (copy_legacy_state_back) {
    const auto slots = idx_c.to(at::kLong);
    const auto valid = slots.ge(0).logical_and(slots.lt(state.size(0)));
    legacy_rows = valid.nonzero().squeeze(1);
    legacy_slots = slots.index_select(0, legacy_rows);
    legacy_state = at::zeros(
        {B, state.size(1), state.size(2), state.size(3)},
        state.options().dtype(at::kFloat));
    legacy_state.index_copy_(
        0, legacy_rows, state.index_select(0, legacy_slots).to(at::kFloat));
    const auto rows = at::arange(B, slots.options());
    idx_c = at::where(valid, rows, at::full_like(rows, -1))
                .to(idx_c.scalar_type());
    idx_i64 = idx_c.scalar_type() == at::kLong || use_native_int32_indices
        ? idx_c : at::empty(idx_c.sizes(), idx_c.options().dtype(at::kLong));
  }
  const auto finish_legacy_state = [&]() {
    if (copy_legacy_state_back) {
      state.index_copy_(
          0, legacy_slots,
          legacy_state.index_select(0, legacy_rows).to(state.scalar_type()));
    }
  };
  const bool disable_xe3_resident_prefill =
      std::getenv("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL") == nullptr ||
      env_flag_on("DEEPKLOX_KDA_DISABLE_XE3_RESIDENT_PREFILL");
  if (!disable_xe3_resident_prefill) {
    const auto launch_resident = [&](const auto* cu_ptr,
                                     const auto* indices_ptr) {
      using IndexT = std::remove_cv_t<
          std::remove_pointer_t<decltype(cu_ptr)>>;
      launch_kda_prefill_xe3_resident_128_kernel<
          IndexT, DEEPKLOX_KDA_FAST_GRF_LARGE>(
          queue, ptr<bfloat16_t>(q_c), ptr<bfloat16_t>(k_c),
          ptr<bfloat16_t>(v_c), ptr<bfloat16_t>(g_c), ptr<float>(beta_c),
          ptr<float>(A_c), ptr<float>(dt_c), cu_ptr, indices_ptr,
          ptr<float>(legacy_state), ptr<bfloat16_t>(out), static_cast<int>(B),
          static_cast<int>(H), static_cast<int>(legacy_state.size(0)),
          static_cast<float>(
              scale_.value_or(1.0 / std::sqrt(static_cast<double>(D)))),
          lower_bound_.has_value(),
          static_cast<float>(lower_bound_.value_or(0.0)), need_sigmoid,
          use_qk_l2norm);
    };
    if (use_native_int32_indices) {
      launch_resident(ptr<int32_t>(cu_c), ptr<int32_t>(idx_c));
    } else {
      if (cu_c.scalar_type() == at::kInt) {
        launch_kda_index_int32_to_int64_kernel(
            queue, ptr<int32_t>(cu_c), ptr<int64_t>(cu_i64), cu_c.numel());
      }
      if (idx_c.scalar_type() == at::kInt) {
        launch_kda_index_int32_to_int64_kernel(
            queue, ptr<int32_t>(idx_c), ptr<int64_t>(idx_i64), idx_c.numel());
      }
      launch_resident(ptr<int64_t>(cu_i64), ptr<int64_t>(idx_i64));
    }
    finish_legacy_state();
    return out;
  }
  auto tile_offsets = at::empty(
      {B + 1}, cu_c.options().dtype(at::kInt));
  auto bf16_options = v_c.options().dtype(at::kBFloat16);
  auto float_options = beta_c.options().dtype(at::kFloat);
  auto factors_shape = std::vector<int64_t>{H, tile_capacity, 16, 128};
  auto matrices_shape = std::vector<int64_t>{H, tile_capacity, 16, 16};
  auto q_decayed = at::empty(factors_shape, bf16_options);
  auto k_decayed = at::empty(factors_shape, bf16_options);
  auto k_inverse = at::empty(factors_shape, bf16_options);
  auto k_restored = at::empty(factors_shape, bf16_options);
  auto g_total = at::empty({H, tile_capacity, 128}, float_options);
  auto beta_chunk = at::empty({H, tile_capacity, 16}, float_options);
  auto valid_tiles = at::zeros({H, tile_capacity}, beta_c.options().dtype(at::kByte));
  auto inverse = at::empty(matrices_shape, bf16_options);
  auto mqk = at::empty(matrices_shape, bf16_options);
#if DEEPKLOX_KDA_PREFILL_IMPL == 1
  auto u_scratch = at::empty({B, H, 16, 128}, float_options);
  auto out_scratch = at::empty({B, H, 16, 128}, float_options);
  auto delta_scratch = at::empty({B, H, 128, 128}, float_options);
  auto bf16_scratch = at::empty({B, H, 16, 128}, bf16_options);
#endif
  if (!use_native_int32_indices && cu_c.scalar_type() == at::kInt) {
    launch_kda_index_int32_to_int64_kernel(
        queue, ptr<int32_t>(cu_c), ptr<int64_t>(cu_i64), cu_c.numel());
  }
  if (!use_native_int32_indices && idx_c.scalar_type() == at::kInt) {
    launch_kda_index_int32_to_int64_kernel(
        queue, ptr<int32_t>(idx_c), ptr<int64_t>(idx_i64), idx_c.numel());
  }
  const auto launch_factor = [&](const auto* cu_ptr) {
    using IndexT = std::remove_cv_t<
        std::remove_pointer_t<decltype(cu_ptr)>>;
    launch_kda_prefill_chunk_factor_128_kernel<IndexT, DEEPKLOX_KDA_FAST_GRF_SMALL>(
        queue, ptr<sycl::ext::oneapi::bfloat16>(q_c),
        ptr<sycl::ext::oneapi::bfloat16>(k_c),
        ptr<sycl::ext::oneapi::bfloat16>(g_c),
        ptr<float>(beta_c), ptr<float>(A_c), ptr<float>(dt_c),
        cu_ptr, ptr<int32_t>(tile_offsets),
        ptr<bfloat16_t>(q_decayed), ptr<bfloat16_t>(k_decayed),
        ptr<bfloat16_t>(k_inverse), ptr<bfloat16_t>(k_restored),
        ptr<float>(g_total), ptr<float>(beta_chunk),
        ptr<uint8_t>(valid_tiles), static_cast<int>(T),
        static_cast<int>(B), static_cast<int>(H),
        static_cast<float>(
            scale_.value_or(1.0 / std::sqrt(static_cast<double>(D)))),
        lower_bound_.has_value(), lower_bound_.value_or(0.0), need_sigmoid,
        use_qk_l2norm);
  };
  if (use_native_int32_indices) {
    launch_kda_prefill_tile_offsets_kernel(
        queue, ptr<int32_t>(cu_c), ptr<int32_t>(tile_offsets),
        static_cast<int>(B));
    launch_factor(ptr<int32_t>(cu_c));
  } else {
    launch_kda_prefill_tile_offsets_kernel(
        queue, ptr<int64_t>(cu_i64), ptr<int32_t>(tile_offsets),
        static_cast<int>(B));
    launch_factor(ptr<int64_t>(cu_i64));
  }
  bool use_two_row_gram_inverse = false;
#if DEEPKLOX_KDA_GRAM_TWO_ROW_INVERSE == 1
  if (env_flag_on("DEEPKLOX_KDA_FORCE_TWO_ROW_GRAM_INVERSE")) {
    use_two_row_gram_inverse = true;
  }
  if (env_flag_on("DEEPKLOX_KDA_DISABLE_TWO_ROW_GRAM_INVERSE")) {
    use_two_row_gram_inverse = false;
  }
#endif
  launch_kda_prefill_chunk_gram_128_kernel<DEEPKLOX_KDA_FAST_GRF_SMALL>(
      queue, ptr<bfloat16_t>(k_decayed), ptr<bfloat16_t>(q_decayed), ptr<bfloat16_t>(k_inverse),
      ptr<float>(beta_chunk), ptr<bfloat16_t>(inverse), ptr<bfloat16_t>(mqk),
      ptr<uint8_t>(valid_tiles), tile_capacity, static_cast<int>(H),
      use_two_row_gram_inverse);
  const bool use_update_fragment_pipeline =
      H >= 64 &&
      !env_flag_on("DEEPKLOX_KDA_DISABLE_UPDATE_FRAGMENT_PIPELINE");
#if DEEPKLOX_KDA_PREFILL_IMPL == 1
  if (use_native_int32_indices) {
    launch_kda_prefill_chunk_k2_gdn_128_kernel<int32_t, DEEPKLOX_KDA_FAST_GRF_SMALL>(
        queue, ptr<bfloat16_t>(v_c), ptr<int32_t>(cu_c), ptr<int32_t>(idx_c),
        ptr<bfloat16_t>(q_decayed), ptr<bfloat16_t>(k_decayed),
        ptr<bfloat16_t>(k_restored), ptr<float>(g_total), ptr<float>(beta_chunk),
        ptr<bfloat16_t>(inverse), ptr<bfloat16_t>(mqk), ptr<float>(legacy_state),
        ptr<bfloat16_t>(out), ptr<float>(u_scratch), ptr<float>(out_scratch),
        ptr<float>(delta_scratch), ptr<bfloat16_t>(bf16_scratch),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(legacy_state.size(0)),
        tile_capacity);
  } else {
    launch_kda_prefill_chunk_k2_gdn_128_kernel<int64_t, DEEPKLOX_KDA_FAST_GRF_SMALL>(
        queue, ptr<bfloat16_t>(v_c), ptr<int64_t>(cu_i64), ptr<int64_t>(idx_i64),
        ptr<bfloat16_t>(q_decayed), ptr<bfloat16_t>(k_decayed),
        ptr<bfloat16_t>(k_restored), ptr<float>(g_total), ptr<float>(beta_chunk),
        ptr<bfloat16_t>(inverse), ptr<bfloat16_t>(mqk), ptr<float>(legacy_state),
        ptr<bfloat16_t>(out), ptr<float>(u_scratch), ptr<float>(out_scratch),
        ptr<float>(delta_scratch), ptr<bfloat16_t>(bf16_scratch),
        static_cast<int>(B), static_cast<int>(H), static_cast<int>(legacy_state.size(0)),
        tile_capacity);
  }
#else
  const auto launch_k2 = [&](const auto* cu_ptr, const auto* indices) {
    using IndexT = std::remove_cv_t<
        std::remove_pointer_t<decltype(cu_ptr)>>;
    launch_kda_prefill_chunk_k2_128_kernel<IndexT, DEEPKLOX_KDA_FAST_GRF_SMALL>(
        queue, ptr<bfloat16_t>(v_c), cu_ptr,
        ptr<int32_t>(tile_offsets), indices,
        ptr<bfloat16_t>(q_decayed), ptr<bfloat16_t>(k_decayed),
        ptr<bfloat16_t>(k_restored), ptr<float>(g_total),
        ptr<float>(beta_chunk), ptr<bfloat16_t>(inverse),
        ptr<bfloat16_t>(mqk), ptr<float>(legacy_state), ptr<bfloat16_t>(out),
        static_cast<int>(T), static_cast<int>(B),
        static_cast<int>(H), static_cast<int>(legacy_state.size(0)), tile_capacity,
        use_update_fragment_pipeline);
  };
  if (use_native_int32_indices) {
    launch_k2(ptr<int32_t>(cu_c), ptr<int32_t>(idx_c));
  } else {
    launch_k2(ptr<int64_t>(cu_i64), ptr<int64_t>(idx_i64));
  }
#endif
  finish_legacy_state();
  return out;
}

at::Tensor kda_decode_fwd(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& g,
    const at::Tensor& beta,
    at::Tensor& state,
    const at::Tensor& state_indices,
    const at::Tensor& A_log,
    const at::Tensor& dt_bias,
    std::optional<double> lower_bound_,
    std::optional<double> scale_,
    bool need_sigmoid,
    bool use_qk_l2norm,
    std::optional<at::Tensor> out_) {
  TORCH_CHECK(q.is_xpu() && k.is_xpu() && v.is_xpu() && g.is_xpu(), "q/k/v/g must be on XPU");
  TORCH_CHECK(beta.is_xpu() && state.is_xpu() && state_indices.is_xpu(),
              "beta/state/state_indices must be on XPU");
  TORCH_CHECK(A_log.is_xpu() && dt_bias.is_xpu(), "A_log/dt_bias must be on XPU");

  TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && v.dim() == 3 && g.dim() == 3,
              "q/k/v/g must have shape [B, H, D(*)]");
  TORCH_CHECK(beta.dim() == 2, "beta must have shape [B, H]");
  TORCH_CHECK(state.dim() == 4, "state must have shape [pool_size, H, Dv, D]");
  TORCH_CHECK(state_indices.dim() == 1, "state_indices must have shape [B]");
  TORCH_CHECK(A_log.dim() == 1, "A_log must have shape [H]");
  TORCH_CHECK(dt_bias.dim() == 2, "dt_bias must have shape [H, D]");
  TORCH_CHECK(state_indices.scalar_type() == at::kInt || state_indices.scalar_type() == at::kLong,
              "state_indices must be int32 or int64");
  TORCH_CHECK(q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kHalf,
              "q/k/v/g must be bfloat16 or float16");
  TORCH_CHECK(k.scalar_type() == q.scalar_type() && v.scalar_type() == q.scalar_type() &&
                  g.scalar_type() == q.scalar_type(),
              "q/k/v/g must have the same dtype");
  TORCH_CHECK((beta.scalar_type() == at::kFloat || beta.scalar_type() == at::kBFloat16) &&
                  A_log.scalar_type() == at::kFloat && dt_bias.scalar_type() == at::kFloat,
              "beta must be float32 or bfloat16; A_log and dt_bias must be float32");
  TORCH_CHECK(state.scalar_type() == at::kFloat || state.scalar_type() == at::kBFloat16,
              "state must be float32 or bfloat16");

  const auto B = q.size(0);
  const auto H = q.size(1);
  const auto D = q.size(2);
  const auto Dv = v.size(2);

  TORCH_CHECK(k.size(0) == B && k.size(1) == H && k.size(2) == D, "k must match q shape");
  TORCH_CHECK(g.size(0) == B && g.size(1) == H && g.size(2) == D, "g must match q shape");
  TORCH_CHECK(v.size(0) == B && v.size(1) == H, "v must have shape [B, H, Dv]");
  TORCH_CHECK(beta.size(0) == B && beta.size(1) == H, "beta must have shape [B, H]");
  TORCH_CHECK(state_indices.numel() == B, "state_indices must have shape [B]");
  TORCH_CHECK(A_log.size(0) == H, "A_log must have shape [H]");
  TORCH_CHECK(dt_bias.size(0) == H && dt_bias.size(1) == D, "dt_bias must have shape [H, D]");
  TORCH_CHECK(state.size(1) == H && state.size(2) == D && state.size(3) == Dv,
              "state must have shape [pool_size, H, Dv, D]");

  TORCH_CHECK(is_xe3p_arch(q.device().index()),
              "kda_decode: requires an Xe3P (CRI) device");
  TORCH_CHECK(D == 128 && Dv == 128 && q.scalar_type() == at::kBFloat16,
              "kda_decode: optimized FlashKDA currently requires BF16 D=Dv=128");
  // Both decode kernels index a token's heads in int32 (h * D).
  TORCH_CHECK(H * D <= std::numeric_limits<int32_t>::max(),
              "kda_decode: H * D must fit in int32");
  // The pool may be page-strided (e.g. a view into a larger cache block);
  // each slot's [H, Dv, D] state must be contiguous.
  // A singleton head dimension may carry any stride.
  TORCH_CHECK(state.stride(3) == 1 && state.stride(2) == D &&
                  (H == 1 || state.stride(1) == Dv * D) &&
                  (state.size(0) <= 1 || state.stride(0) >= H * Dv * D),
              "state slots must be contiguous [H, Dv, D]; stride(0) may be larger");

  at::Tensor out;
  if (out_.has_value()) {
    out = out_.value();
    TORCH_CHECK(out.is_xpu() && out.device() == q.device(),
                "out must be on the same XPU device as q");
    TORCH_CHECK(out.dim() == 3 && out.size(0) == B && out.size(1) == H && out.size(2) == Dv,
                "out must have shape [B, H, Dv]");
    // Reject self-overlapping out (e.g. expand(), or aliasing nonzero strides
    // that has_internal_overlap reports as TooHard) before the state is
    // updated. Sorted by stride, each dim must step past the extent of the
    // smaller ones; this keeps every row-strided layout.
    TORCH_CHECK(kda_strides_non_overlapping(out),
                "out must not have internally overlapping memory");
    TORCH_CHECK(out.scalar_type() == q.scalar_type(), "out must match q dtype");
  } else {
    out = at::empty({B, H, Dv}, v.options().memory_format(at::MemoryFormat::Contiguous));
  }

  const auto aligned_to = [](const at::Tensor& t, uintptr_t bytes) {
    return reinterpret_cast<uintptr_t>(t.data_ptr()) % bytes == 0;
  };
  // Per token, heads and features must be dense; tokens may be strided. The
  // lane<->key kernel forms b * stride(0) + h * D in int32, so the last
  // element of a view must stay below INT32_MAX (H * D is bounded at entry).
  constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();
  const auto token_rows = [&](const at::Tensor& t) {
    const int64_t row = t.size(1) * t.size(2);
    return t.size(0) <= 1 ||
        (t.stride(0) >= row && (B - 1) * t.stride(0) + row <= kInt32Max);
  };
  // The head stride is unused when H == 1.
  const auto dense_heads = [&](const at::Tensor& t) {
    return t.stride(2) == 1 && (H == 1 || t.stride(1) == t.size(2)) &&
        token_rows(t);
  };
  // Block-loaded rows (q/k/g) need 16-byte aligned starts at every token.
  const auto block_rows = [&](const at::Tensor& t) {
    return dense_heads(t) && aligned_to(t, 16) &&
        (t.stride(0) * t.element_size()) % 16 == 0;
  };
  // Lane<->key decode: each sub-group owns RowsPerSg value rows of a head's
  // [V, K] state and reads/writes each 128-key row with one sub-group block
  // message. Block loads need 16-byte aligned rows; other calls copy their
  // inputs and use the fused decode kernel below.
  const bool beta_rows = (H == 1 || beta.stride(1) == 1) &&
      (B <= 1 || (beta.stride(0) >= H &&
                  (B - 1) * beta.stride(0) + H <= kInt32Max));
  const bool use_lane_k_decode =
      block_rows(q) && block_rows(k) && block_rows(g) && dense_heads(v) &&
      dense_heads(out) && beta_rows && A_log.is_contiguous() &&
      dt_bias.is_contiguous() && aligned_to(dt_bias, 16) &&
      aligned_to(state, 16) && (state.stride(0) * state.element_size()) % 16 == 0;

  const bool use_native_int32_indices =
#if DEEPKLOX_KDA_NATIVE_INT32_INDICES == 1
      state_indices.scalar_type() == at::kInt;
#else
      false;
#endif
  auto idx_c = state_indices.contiguous();
  auto idx_i64 = idx_c.scalar_type() == at::kLong || use_native_int32_indices
      ? idx_c : at::empty(idx_c.sizes(), idx_c.options().dtype(at::kLong));
  auto& queue = c10::xpu::getCurrentXPUStream().queue();

  if (!use_native_int32_indices && idx_c.scalar_type() == at::kInt) {
    launch_kda_index_int32_to_int64_kernel(
        queue, ptr<int32_t>(idx_c), ptr<int64_t>(idx_i64), idx_c.numel());
  }
  const int sequence_heads = static_cast<int>(B * H);
  const float scale = static_cast<float>(
      scale_.value_or(1.0 / std::sqrt(static_cast<double>(D))));
  const auto launch_lane_k = [&](const auto* indices, auto* state_ptr,
                                 const auto* beta_ptr) {
    using StateT = std::remove_pointer_t<decltype(state_ptr)>;
    const bool store_uc =
        static_cast<int64_t>(sequence_heads) * D * Dv *
            static_cast<int64_t>(sizeof(StateT)) >
        (32LL << 20);
    const auto launch_lb = [&](auto grf_c, auto rows_c, auto sgs_c, auto act_c,
                               auto lb_c, auto uc_c) {
      launch_kda_decode_lane_k_128_kernel<
          bfloat16_t, bfloat16_t, decltype(grf_c)::value,
          decltype(rows_c)::value, decltype(sgs_c)::value,
          decltype(act_c)::value, decltype(lb_c)::value,
          decltype(uc_c)::value>(
          queue, ptr<bfloat16_t>(q), ptr<bfloat16_t>(k), ptr<bfloat16_t>(v),
          ptr<bfloat16_t>(g), beta_ptr, indices,
          ptr<float>(A_log), ptr<float>(dt_bias), state_ptr, state.stride(0),
          ptr<bfloat16_t>(out), q.stride(0), k.stride(0), v.stride(0),
          g.stride(0), beta.stride(0), out.stride(0),
          static_cast<int>(B), static_cast<int>(H),
          static_cast<int>(state.size(0)), scale,
          lower_bound_.value_or(0.0), need_sigmoid, use_qk_l2norm);
    };
    const auto launch = [&](auto grf_c, auto rows_c, auto sgs_c, auto act_c) {
      const auto dispatch_uc = [&](auto lb_c) {
        if (store_uc) {
          launch_lb(grf_c, rows_c, sgs_c, act_c, lb_c, std::true_type{});
        } else {
          launch_lb(grf_c, rows_c, sgs_c, act_c, lb_c, std::false_type{});
        }
      };
      if (lower_bound_.has_value()) {
        dispatch_uc(std::true_type{});
      } else {
        dispatch_uc(std::false_type{});
      }
    };
    using Grf128 = std::integral_constant<int, 128>;
    using Grf256 = std::integral_constant<int, 256>;
    using Grf512 = std::integral_constant<int, 512>;
    using Rows2 = std::integral_constant<int, 2>;
    using Rows8 = std::integral_constant<int, 8>;
    using Rows16 = std::integral_constant<int, 16>;
    using Sgs8 = std::integral_constant<int, 8>;
    if (sequence_heads <= 32) {
      launch(Grf128{}, Rows2{}, Sgs8{}, std::false_type{});
    } else if (sequence_heads <= 64) {
      launch(Grf256{}, Rows8{}, Sgs8{}, std::true_type{});
    } else if (sequence_heads <= 128) {
      launch(Grf512{}, Rows16{}, Sgs8{}, std::true_type{});
    } else {
      launch(Grf256{}, Rows8{}, Sgs8{}, std::true_type{});
    }
  };
  at::Tensor fused_out;
  const auto launch_fused = [&](const auto* indices, auto* state_ptr) {
    auto q_c = q.contiguous();
    auto k_c = k.contiguous();
    auto v_c = v.contiguous();
    auto g_c = g.contiguous();
    auto beta_c = beta.to(at::kFloat).contiguous();
    auto A_c = A_log.contiguous();
    auto dt_c = dt_bias.contiguous();
    fused_out = out.is_contiguous() ? out : at::empty({B, H, Dv}, v_c.options());
    const auto launch = [&](auto wg_c) {
      launch_kda_decode_fused_128_kernel<
          bfloat16_t, bfloat16_t, DEEPKLOX_KDA_FAST_GRF_LARGE,
          decltype(wg_c)::value>(
          queue, ptr<bfloat16_t>(q_c), ptr<bfloat16_t>(k_c), ptr<bfloat16_t>(v_c),
          ptr<bfloat16_t>(g_c), ptr<float>(beta_c), indices,
          ptr<float>(A_c), ptr<float>(dt_c), state_ptr, state.stride(0),
          ptr<bfloat16_t>(fused_out),
          static_cast<int>(B), static_cast<int>(H), static_cast<int>(state.size(0)),
          scale, lower_bound_.has_value(), lower_bound_.value_or(0.0),
          need_sigmoid, use_qk_l2norm);
    };
    if (sequence_heads >= 128) {
      launch(std::integral_constant<int, DEEPKLOX_KDA_DECODE_LARGE_WORKGROUP_SIZE>{});
    } else {
      launch(std::integral_constant<int, 16>{});
    }
  };
  const auto launch_decode = [&](const auto* indices, auto* state_ptr) {
    if (!use_lane_k_decode) {
      launch_fused(indices, state_ptr);
    } else if (beta.scalar_type() == at::kBFloat16) {
      launch_lane_k(indices, state_ptr, ptr<bfloat16_t>(beta));
    } else {
      launch_lane_k(indices, state_ptr, ptr<float>(beta));
    }
  };
  const auto launch_with_indices = [&](auto* state_ptr) {
    if (use_native_int32_indices) {
      launch_decode(ptr<int32_t>(idx_c), state_ptr);
    } else {
      launch_decode(ptr<int64_t>(idx_i64), state_ptr);
    }
  };
  if (state.scalar_type() == at::kBFloat16) {
    launch_with_indices(ptr<bfloat16_t>(state));
  } else {
    launch_with_indices(ptr<float>(state));
  }
  if (fused_out.defined() && !fused_out.is_same(out)) {
    out.copy_(fused_out);
  }
  return out;
}

} // namespace FLASH_NAMESPACE
