/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
/* Standalone SYCL implementation of Qwen3.8 QSA prepare. */
#include "namespace_config.h"
#include "qsa_arch.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <c10/xpu/XPUStream.h>
#include <sycl/sycl.hpp>
#include <ATen/DeviceGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <torch/extension.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace qsa {
using bf16 = sycl::ext::oneapi::bfloat16;
using fp8 = at::Float8_e4m3fn;

template <typename Scalar, int Size>
struct alignas(Size * sizeof(Scalar)) PackedVector {
  Scalar val[Size];
};

constexpr int SUBGROUP_SIZE = 32;
constexpr int SOURCE_VEC_SIZE = 2;
constexpr int WORK_GROUP_SIZE = 32;
constexpr int SUBGROUPS_PER_WORK_GROUP = WORK_GROUP_SIZE / SUBGROUP_SIZE;

template <typename PositionType>
inline int64_t get_position(const PositionType* positions,
                            int64_t axis_stride, int64_t token_stride,
                            int token, int rotary_pair, bool use_mrope,
                            int height_section_size,
                            int width_section_size) {
  int64_t position = positions[token * token_stride];
  if (use_mrope && rotary_pair % 3 == 1 &&
      rotary_pair < 3 * height_section_size)
    position = positions[axis_stride + token * token_stride];
  if (use_mrope && rotary_pair % 3 == 2 &&
      rotary_pair < 3 * width_section_size)
    position = positions[2 * axis_stride + token * token_stride];
  return position;
}

template <typename PositionType, typename IndexOutputType,
          typename MainCacheType>
struct FusedParams {
  const bf16* q;
  int64_t q_stride;
  const bf16* k;
  int64_t k_stride;
  const bf16* q_weight;
  const bf16* k_weight;
  const bf16* cos_sin;
  int64_t cos_sin_stride;
  const PositionType* positions;
  int64_t position_axis_stride;
  int64_t position_token_stride;
  IndexOutputType* q_out;
  int64_t q_out_token_stride;
  int64_t q_out_head_stride;
  bf16* state_cache;
  int64_t state_block_stride;
  int64_t state_token_stride;
  const int64_t* state_slots;
  const int32_t* state_table;
  int64_t state_table_stride;
  const int32_t* query_starts;
  const int64_t* logical_positions;
  IndexOutputType* compressed_cache;
  int64_t compressed_block_stride;
  int64_t compressed_token_stride;
  const int64_t* compressed_slots;
  const int32_t* compression_metadata;
  const bf16* main_qkv;
  const bf16* main_q_weight;
  const bf16* main_k_weight;
  bf16* main_q_out;
  bf16* main_gate_out;
  MainCacheType* main_cache;
  int64_t main_block_stride;
  int64_t main_token_stride;
  int64_t main_head_stride;
  const int64_t* main_slots;
  int tokens;
  int index_query_heads;
  int main_query_heads;
  int main_kv_heads;
  int num_compression_tasks;
  int num_state_blocks;
  int num_compressed_blocks;
  int num_main_blocks;
  int num_requests;
  int compress_ratio;
  int state_size;
  int compressed_page_size;
  int main_page_size;
  float index_epsilon;
  float main_epsilon;
  float main_k_scale;
  float main_v_scale;
  bool positions_2d;
  bool use_mrope_for_keys;
  bool cache_rope_positions;
  int mrope_height_section_size;
  int mrope_width_section_size;
};

template <int INDEX_HEAD_DIM, int MAIN_HEAD_DIM, int ROTARY_DIM,
      typename PositionType, typename IndexOutputType,
      typename MainCacheType>
class FusedQsaPrepare {
 public:
  explicit FusedQsaPrepare(
  FusedParams<PositionType, IndexOutputType, MainCacheType> params)
  : params_(params) {}

  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    // Override the library-wide large-GRF mode, which halves resident threads.
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::oneapi::experimental::sub_group_size<SUBGROUP_SIZE>,
        DEEPKLOX_GRF_PROP(128),
        sycl::ext::oneapi::experimental::work_group_scratch_size(
            static_cast<size_t>(2 * MAIN_HEAD_DIM * SUBGROUPS_PER_WORK_GROUP) *
            sizeof(bf16))};
  }

  void operator()(
      sycl::nd_item<1> item) const {
    auto subgroup = item.get_sub_group();
    const int lane_index = static_cast<int>(subgroup.get_local_linear_id());
    const int subgroups_per_work_group =
        static_cast<int>(subgroup.get_group_linear_range());
    const int task_index =
        static_cast<int>(item.get_group(0) * subgroups_per_work_group +
                         subgroup.get_group_linear_id());
    const int num_index_query_tasks =
        params_.tokens * params_.index_query_heads;
    const int num_main_tasks =
        params_.tokens *
        (params_.main_query_heads + params_.main_kv_heads);
    if (task_index < params_.num_compression_tasks) {
       run_compress(subgroup, lane_index, task_index);
    } 
    else if (task_index <
               params_.num_compression_tasks + num_index_query_tasks) {
      run_index_q(subgroup, lane_index,
                   task_index - params_.num_compression_tasks);
    }
    else if (task_index < params_.num_compression_tasks +
                                    num_index_query_tasks + num_main_tasks) {
      run_main(subgroup, lane_index,
               task_index - params_.num_compression_tasks -
                   num_index_query_tasks);
    }
  }

 private:
  static IndexOutputType to_index_dtype(bf16 value) {
    return static_cast<IndexOutputType>(value);
  }

  static MainCacheType to_main_cache_dtype(float value, float scale) {
    const bf16 rounded(value);
    if constexpr (std::is_same_v<MainCacheType, fp8>) {
      return static_cast<MainCacheType>(float(rounded) / scale);
    }
    return static_cast<MainCacheType>(rounded);
  }

  void run_index_q(sycl::sub_group subgroup, int lane_index,
                   int task_index) const {
    const int token = task_index / params_.index_query_heads;
    const int head_index = task_index % params_.index_query_heads;
    const bf16* source = params_.q + token * params_.q_stride +
                         head_index * INDEX_HEAD_DIM;
    bf16* source_slm =
      deepklox::scratch_ptr<bf16>() +
      static_cast<size_t>(subgroup.get_group_linear_id()) *
          static_cast<size_t>(2 * MAIN_HEAD_DIM);
    IndexOutputType* destination =
        params_.q_out + token * params_.q_out_token_stride +
        head_index * params_.q_out_head_stride;
    float square_sum = 0.0f;
#pragma unroll
    for (int dim = lane_index; dim < INDEX_HEAD_DIM; dim += SUBGROUP_SIZE) {
      source_slm[dim] = source[dim];
      const float value = source_slm[dim];
      square_sum += value * value;
    }
    square_sum = sycl::reduce_over_group(
        subgroup, square_sum, sycl::plus<float>());
    const float inverse_rms =
        sycl::rsqrt(square_sum / INDEX_HEAD_DIM + params_.index_epsilon);
    if constexpr (ROTARY_DIM == 64) {
      const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
                              (float(params_.q_weight[lane_index]) + 1.0f));
      const bf16 second = bf16(
        float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
          (float(params_.q_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
      const bf16* cache = params_.cos_sin +
          get_position(params_.positions, params_.position_axis_stride,
                       params_.position_token_stride, token, lane_index,
                       params_.positions_2d,
                       params_.mrope_height_section_size,
                       params_.mrope_width_section_size) *
          params_.cos_sin_stride;
      const float cosine = cache[lane_index];
      const float sine = cache[ROTARY_DIM / 2 + lane_index];
      destination[lane_index] = to_index_dtype(
        bf16(float(first) * cosine - float(second) * sine));
      destination[ROTARY_DIM / 2 + lane_index] = to_index_dtype(
        bf16(float(second) * cosine + float(first) * sine));
    } else if (lane_index < ROTARY_DIM / 2) {
      const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
                              (float(params_.q_weight[lane_index]) + 1.0f));
      const bf16 second = bf16(
        float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
          (float(params_.q_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
      const bf16* cache = params_.cos_sin +
          get_position(params_.positions, params_.position_axis_stride,
                       params_.position_token_stride, token, lane_index,
                       params_.positions_2d,
                       params_.mrope_height_section_size,
                       params_.mrope_width_section_size) *
          params_.cos_sin_stride;
      const float cosine = cache[lane_index];
      const float sine = cache[ROTARY_DIM / 2 + lane_index];
      destination[lane_index] = to_index_dtype(
        bf16(float(first) * cosine - float(second) * sine));
      destination[ROTARY_DIM / 2 + lane_index] = to_index_dtype(
        bf16(float(second) * cosine + float(first) * sine));
    }
#pragma unroll
    for (int dim = ROTARY_DIM + lane_index; dim < INDEX_HEAD_DIM;
         dim += SUBGROUP_SIZE) {
        destination[dim] = to_index_dtype(
          bf16(float(source_slm[dim]) * inverse_rms *
             (float(params_.q_weight[dim]) + 1.0f)));
    }
  }

  void run_main(sycl::sub_group subgroup, int lane_index,
                int task_index) const {
    using Bf16Vec = PackedVector<bf16, SOURCE_VEC_SIZE>;
    using CacheVec = PackedVector<MainCacheType, SOURCE_VEC_SIZE>;
    constexpr int VECTORS_PER_HEAD = MAIN_HEAD_DIM / SOURCE_VEC_SIZE;
    static_assert(MAIN_HEAD_DIM % (SUBGROUP_SIZE * SOURCE_VEC_SIZE) == 0);
    constexpr int VECTORS_PER_LANE =
      VECTORS_PER_HEAD / SUBGROUP_SIZE;
    const int total_heads =
      params_.main_query_heads + params_.main_kv_heads;
    const int token = task_index / total_heads;
    const int combined_head_index = task_index % total_heads;
    const bool processing_key =
      combined_head_index >= params_.main_query_heads;
    const int head_index = processing_key
      ? combined_head_index - params_.main_query_heads
      : combined_head_index;
    const bf16* row =
      params_.main_qkv + token * 2LL * total_heads * MAIN_HEAD_DIM;

    const bf16* source = row +
      (processing_key ? 2 * params_.main_query_heads + head_index
              : 2 * head_index) * MAIN_HEAD_DIM;
    const bf16* companion_source =
        source + (processing_key ? params_.main_kv_heads : 1) * MAIN_HEAD_DIM;

    const auto* source_vec = reinterpret_cast<const Bf16Vec*>(source);
    const auto* companion_source_vec =
        reinterpret_cast<const Bf16Vec*>(companion_source);


    if (!processing_key) {
      bf16* q_destination = params_.main_q_out +
                        (token * params_.main_query_heads + head_index) *
                            MAIN_HEAD_DIM;
      auto* q_destination_vec = reinterpret_cast<Bf16Vec*>(q_destination);
      bf16* gate_destination =
          params_.main_gate_out +
          (token * params_.main_query_heads + head_index) * MAIN_HEAD_DIM;
      auto* gate_destination_vec =
          reinterpret_cast<Bf16Vec*>(gate_destination);
      bf16* source_slm =
        deepklox::scratch_ptr<bf16>() +
        static_cast<size_t>(subgroup.get_group_linear_id()) *
          static_cast<size_t>(2 * MAIN_HEAD_DIM);
      auto* source_slm_vec =
        reinterpret_cast<Bf16Vec*>(source_slm);
      float square_sum = 0.0f;

      const bf16* rope_cache = nullptr;
      float rope_cosine = 0.0f;
      float rope_sine = 0.0f;
      if constexpr (ROTARY_DIM == 64) {
        rope_cache = params_.cos_sin +
          get_position(params_.positions, params_.position_axis_stride,
                 params_.position_token_stride, token, lane_index,
                 params_.positions_2d,
                 params_.mrope_height_section_size,
                 params_.mrope_width_section_size) * params_.cos_sin_stride;
        rope_cosine = rope_cache[lane_index];
        rope_sine = rope_cache[ROTARY_DIM / 2 + lane_index];
      }

#pragma unroll
      for (int vector_part = 0; vector_part < VECTORS_PER_LANE;
           ++vector_part) {
        const int vector_index =
            vector_part * SUBGROUP_SIZE + lane_index;
        source_slm_vec[vector_index] = source_vec[vector_index];

        float value = source_slm_vec[vector_index].val[0];
        square_sum += value * value;
        value = source_slm_vec[vector_index].val[1];
        square_sum += value * value;

        const Bf16Vec companion_source_register =
            companion_source_vec[vector_index];
        gate_destination_vec[vector_index] = companion_source_register;
      }

      square_sum = sycl::reduce_over_group(
          subgroup, square_sum, sycl::plus<float>());
      const float inverse_rms =
          sycl::rsqrt(square_sum / MAIN_HEAD_DIM + params_.main_epsilon);

      if constexpr (ROTARY_DIM == 64) {
        const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
            (float(params_.main_q_weight[lane_index]) + 1.0f));
        const bf16 second = bf16(
            float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
            (float(params_.main_q_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
        q_destination[lane_index] =
          bf16(float(first) * rope_cosine - float(second) * rope_sine);
        q_destination[ROTARY_DIM / 2 + lane_index] =
          bf16(float(second) * rope_cosine + float(first) * rope_sine);
      } else if (lane_index < ROTARY_DIM / 2) {
        const bf16* cache = params_.cos_sin +
          get_position(params_.positions, params_.position_axis_stride,
                 params_.position_token_stride, token, lane_index,
                 params_.positions_2d,
                 params_.mrope_height_section_size,
                 params_.mrope_width_section_size) * params_.cos_sin_stride;
        const float cosine = cache[lane_index];
        const float sine = cache[ROTARY_DIM / 2 + lane_index];
        const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
            (float(params_.main_q_weight[lane_index]) + 1.0f));
        const bf16 second = bf16(
            float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
            (float(params_.main_q_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
        q_destination[lane_index] =
          bf16(float(first) * cosine - float(second) * sine);
        q_destination[ROTARY_DIM / 2 + lane_index] =
          bf16(float(second) * cosine + float(first) * sine);
      }

    if constexpr (ROTARY_DIM == 64) {
#pragma unroll
    for (int vector_part = 1; vector_part < VECTORS_PER_LANE;
       ++vector_part) {
      const int vector_index =
        vector_part * SUBGROUP_SIZE + lane_index;
      Bf16Vec normalized;
      normalized.val[0] = bf16(
        float(source_slm_vec[vector_index].val[0]) * inverse_rms *
        (float(params_.main_q_weight[vector_index * SOURCE_VEC_SIZE]) + 1.0f));
      normalized.val[1] = bf16(
        float(source_slm_vec[vector_index].val[1]) * inverse_rms *
        (float(params_.main_q_weight[vector_index * SOURCE_VEC_SIZE + 1]) + 1.0f));
      q_destination_vec[vector_index] = normalized;
    }
    } else {
#pragma unroll
    for (int dim = ROTARY_DIM + lane_index; dim < MAIN_HEAD_DIM;
       dim += SUBGROUP_SIZE)
      q_destination[dim] = bf16(float(source_slm[dim]) * inverse_rms *
        (float(params_.main_q_weight[dim]) + 1.0f));
    }
    }
     else {
      const int64_t slot = params_.main_slots[token];
      if (slot < 0 ||
          slot >= int64_t(params_.num_main_blocks) * params_.main_page_size)
        return;
      MainCacheType* cache_destination = params_.main_cache +
          (slot / params_.main_page_size) * params_.main_block_stride +
          (slot % params_.main_page_size) * params_.main_token_stride +
          head_index * params_.main_head_stride;
      auto* cache_destination_vec =
          reinterpret_cast<CacheVec*>(cache_destination);
        bf16* source_slm =
        deepklox::scratch_ptr<bf16>() +
        static_cast<size_t>(subgroup.get_group_linear_id()) *
          static_cast<size_t>(2 * MAIN_HEAD_DIM);
        auto* source_slm_vec = reinterpret_cast<Bf16Vec*>(source_slm);
        float square_sum = 0.0f;
#pragma unroll
      for (int vector_part = 0; vector_part < VECTORS_PER_LANE;
           ++vector_part) {
        const int vector_index =
            vector_part * SUBGROUP_SIZE + lane_index;
        source_slm_vec[vector_index] = source_vec[vector_index];
        source_slm_vec[VECTORS_PER_HEAD + vector_index] =
          companion_source_vec[vector_index];
        const float first = source_slm_vec[vector_index].val[0];
        const float second = source_slm_vec[vector_index].val[1];
        square_sum += first * first + second * second;
        }
        square_sum = sycl::reduce_over_group(
          subgroup, square_sum, sycl::plus<float>());
        const float inverse_rms =
          sycl::rsqrt(square_sum / MAIN_HEAD_DIM + params_.main_epsilon);
        if constexpr (ROTARY_DIM == 64) {
          const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
            (float(params_.main_k_weight[lane_index]) + 1.0f));
          const bf16 second = bf16(
            float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
            (float(params_.main_k_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
          const bf16* cache = params_.cos_sin +
            get_position(params_.positions, params_.position_axis_stride,
                   params_.position_token_stride, token, lane_index,
                   params_.positions_2d,
                   params_.mrope_height_section_size,
                   params_.mrope_width_section_size) * params_.cos_sin_stride;
          const float cosine = cache[lane_index];
          const float sine = cache[ROTARY_DIM / 2 + lane_index];
          source_slm[lane_index] =
            bf16(float(first) * cosine - float(second) * sine);
          source_slm[ROTARY_DIM / 2 + lane_index] =
            bf16(float(second) * cosine + float(first) * sine);
        } else if (lane_index < ROTARY_DIM / 2) {
          const bf16 first = bf16(float(source_slm[lane_index]) * inverse_rms *
            (float(params_.main_k_weight[lane_index]) + 1.0f));
          const bf16 second = bf16(
            float(source_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
            (float(params_.main_k_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
          const bf16* cache = params_.cos_sin +
            get_position(params_.positions, params_.position_axis_stride,
                   params_.position_token_stride, token, lane_index,
                   params_.positions_2d,
                   params_.mrope_height_section_size,
                   params_.mrope_width_section_size) * params_.cos_sin_stride;
          const float cosine = cache[lane_index];
          const float sine = cache[ROTARY_DIM / 2 + lane_index];
          source_slm[lane_index] =
            bf16(float(first) * cosine - float(second) * sine);
          source_slm[ROTARY_DIM / 2 + lane_index] =
            bf16(float(second) * cosine + float(first) * sine);
        }
    #pragma unroll
        for (int dim = ROTARY_DIM + lane_index; dim < MAIN_HEAD_DIM;
           dim += SUBGROUP_SIZE) {
        source_slm[dim] = bf16(float(source_slm[dim]) * inverse_rms *
          (float(params_.main_k_weight[dim]) + 1.0f));
        }
        sycl::group_barrier(subgroup);
    #pragma unroll
        for (int vector_part = 0; vector_part < VECTORS_PER_LANE;
           ++vector_part) {
        const int vector_index =
          vector_part * SUBGROUP_SIZE + lane_index;
        if constexpr (std::is_same_v<MainCacheType, bf16>) {
          cache_destination_vec[vector_index] =
            source_slm_vec[vector_index];
          cache_destination_vec[VECTORS_PER_HEAD + vector_index] =
            source_slm_vec[VECTORS_PER_HEAD + vector_index];
        } else {
          CacheVec key_output;
          CacheVec value_output;
#pragma unroll
          for (int element = 0; element < SOURCE_VEC_SIZE; ++element) {
          key_output.val[element] = to_main_cache_dtype(
            float(source_slm_vec[vector_index].val[element]),
            params_.main_k_scale);
          value_output.val[element] = to_main_cache_dtype(
            float(source_slm_vec[VECTORS_PER_HEAD + vector_index]
                  .val[element]),
            params_.main_v_scale);
          }
          cache_destination_vec[vector_index] = key_output;
          cache_destination_vec[VECTORS_PER_HEAD + vector_index] =
              value_output;
        }
      }
    }

  }

  void run_compress(sycl::sub_group subgroup, int lane_index,
                    int task_index) const {
    const int request_index =
      params_.compression_metadata[task_index * 2];
    const int compression_group_index_in_request =
      params_.compression_metadata[task_index * 2 + 1];
    if (request_index < 0 || request_index >= params_.num_requests ||
        compression_group_index_in_request < 0)
      return;
    const int query_start = params_.query_starts[request_index];
    const int query_end = params_.query_starts[request_index + 1];
    if (query_end <= query_start) return;
    const int query_len = query_end - query_start;
    const int64_t chunk_end = params_.logical_positions[query_end - 1];
    const int64_t chunk_start = chunk_end - query_len + 1;
    const int64_t num_compressed_groups =
        (chunk_end + 1) / params_.compress_ratio -
        chunk_start / params_.compress_ratio;
    if (compression_group_index_in_request < num_compressed_groups) {
      const int64_t first_boundary =
          ((chunk_start + params_.compress_ratio) / params_.compress_ratio) *
              params_.compress_ratio - 1;
      const int64_t end_position =
          first_boundary +
          compression_group_index_in_request * params_.compress_ratio;
      const int boundary_token =
          query_start + end_position - chunk_start;
      const int64_t compressed_slot =
          boundary_token >= query_start && boundary_token < query_end &&
                  boundary_token < params_.tokens
              ? params_.compressed_slots[boundary_token]
              : -1;
      if (compressed_slot >= 0 &&
          compressed_slot <
              params_.num_compressed_blocks * params_.compressed_page_size) {
        const int state_block =
            params_.state_table[request_index * params_.state_table_stride];
        const bool state_valid =
            state_block >= 0 && state_block < params_.num_state_blocks;
        bf16* pooled_slm =
          deepklox::scratch_ptr<bf16>() +
          static_cast<size_t>(subgroup.get_group_linear_id()) *
          static_cast<size_t>(2 * MAIN_HEAD_DIM);
        bf16 normalized[INDEX_HEAD_DIM / SUBGROUP_SIZE];
        float square_sum = 0.0f;
#pragma unroll
        for (int vector_part = 0;
             vector_part < INDEX_HEAD_DIM / SUBGROUP_SIZE; ++vector_part) {
          const int dim = vector_part * SUBGROUP_SIZE + lane_index;
          float sum = 0.0f;
#pragma unroll
          for (int offset = 0; offset < 4; ++offset) {
            const int64_t source_position =
                end_position - params_.compress_ratio + 1 + offset;
            if (source_position >= chunk_start) {
              const int token =
                  query_start + source_position - chunk_start;
              if (token >= query_start && token < query_end &&
                  token < params_.tokens) {
                sum += float(params_.k[token * params_.k_stride + dim]);
              }
            } else if (state_valid) {
              sum += float(params_.state_cache[
                  state_block * params_.state_block_stride +
                  (source_position % params_.state_size) *
                      params_.state_token_stride + dim]);
            }
          }
          pooled_slm[dim] = bf16(sum / params_.compress_ratio);
          const float pooled = float(pooled_slm[dim]);
          square_sum += pooled * pooled;
        }
        square_sum = sycl::reduce_over_group(
            subgroup, square_sum, sycl::plus<float>());
        const float inverse_rms =
            sycl::rsqrt(square_sum / INDEX_HEAD_DIM +
                        params_.index_epsilon);
#pragma unroll
        for (int vector_part = 0;
             vector_part < INDEX_HEAD_DIM / SUBGROUP_SIZE; ++vector_part) {
          const int dim = vector_part * SUBGROUP_SIZE + lane_index;
          normalized[vector_part] =
              bf16(float(pooled_slm[dim]) * inverse_rms *
                   (float(params_.k_weight[dim]) + 1.0f));
        }
        const int64_t first_position =
            end_position - params_.compress_ratio + 1;
        int64_t temporal_position = first_position;
        int64_t height_position = first_position;
        int64_t width_position = first_position;
        if (first_position >= chunk_start) {
          const int token =
              query_start + first_position - chunk_start;
          temporal_position =
              params_.positions[token * params_.position_token_stride];
          height_position = params_.positions_2d
              ? params_.positions[params_.position_axis_stride +
                                  token * params_.position_token_stride]
              : temporal_position;
          width_position = params_.positions_2d
              ? params_.positions[2 * params_.position_axis_stride +
                                  token * params_.position_token_stride]
              : temporal_position;
        } else if (params_.cache_rope_positions && state_valid) {
          const int64_t* cached_positions =
              reinterpret_cast<const int64_t*>(
                  params_.state_cache +
                  state_block * params_.state_block_stride +
                  (first_position % params_.state_size) *
                      params_.state_token_stride + INDEX_HEAD_DIM);
          temporal_position = cached_positions[0];
          height_position = cached_positions[1];
          width_position = cached_positions[2];
        }
        int64_t rope_position = temporal_position;
        if (params_.use_mrope_for_keys && lane_index % 3 == 1 &&
          lane_index <= 3 * params_.mrope_height_section_size)
          rope_position = height_position;
        if (params_.use_mrope_for_keys && lane_index % 3 == 2 &&
          lane_index <= 3 * params_.mrope_width_section_size)
          rope_position = width_position;
        const bf16* cache =
            params_.cos_sin + rope_position * params_.cos_sin_stride;
        const float cosine = cache[lane_index];
        const float sine = cache[ROTARY_DIM / 2 + lane_index];
        IndexOutputType* destination = params_.compressed_cache +
            (compressed_slot / params_.compressed_page_size) *
                params_.compressed_block_stride +
            (compressed_slot % params_.compressed_page_size) *
                params_.compressed_token_stride;
        if constexpr (ROTARY_DIM == 64) {
          destination[lane_index] = to_index_dtype(
            bf16(float(normalized[0]) * cosine -
               float(normalized[1]) * sine));
          destination[ROTARY_DIM / 2 + lane_index] = to_index_dtype(
            bf16(float(normalized[1]) * cosine +
               float(normalized[0]) * sine));
          destination[ROTARY_DIM + lane_index] =
              to_index_dtype(normalized[2]);
          destination[ROTARY_DIM + SUBGROUP_SIZE + lane_index] =
              to_index_dtype(normalized[3]);
        } else {
          if (lane_index < ROTARY_DIM / 2) {
            const bf16 first = bf16(float(pooled_slm[lane_index]) * inverse_rms *
                (float(params_.k_weight[lane_index]) + 1.0f));
            const bf16 second = bf16(
                float(pooled_slm[ROTARY_DIM / 2 + lane_index]) * inverse_rms *
                (float(params_.k_weight[ROTARY_DIM / 2 + lane_index]) + 1.0f));
            destination[lane_index] = to_index_dtype(
              bf16(float(first) * cosine - float(second) * sine));
            destination[ROTARY_DIM / 2 + lane_index] = to_index_dtype(
              bf16(float(second) * cosine + float(first) * sine));
          }
#pragma unroll
          for (int dim = ROTARY_DIM + lane_index; dim < INDEX_HEAD_DIM;
               dim += SUBGROUP_SIZE)
            destination[dim] = to_index_dtype(
                bf16(float(pooled_slm[dim]) * inverse_rms *
                     (float(params_.k_weight[dim]) + 1.0f)));
        }
      }
    }
    if (compression_group_index_in_request == 0) {
      const int rows_to_cache = sycl::min(query_len, params_.state_size);
      for (int row_index = 0; row_index < rows_to_cache; ++row_index) {
        const int token = query_end - rows_to_cache + row_index;
        const int64_t slot = params_.state_slots[token];
        if (slot < 0 ||
            slot >= params_.num_state_blocks * params_.state_size)
          continue;
        bf16* destination = params_.state_cache +
            (slot / params_.state_size) * params_.state_block_stride +
            (slot % params_.state_size) * params_.state_token_stride;
#pragma unroll
        for (int dim = lane_index; dim < INDEX_HEAD_DIM;
             dim += SUBGROUP_SIZE)
          destination[dim] = params_.k[token * params_.k_stride + dim];
        if (lane_index == 0 && params_.cache_rope_positions) {
          int64_t* cached_positions =
              reinterpret_cast<int64_t*>(destination + INDEX_HEAD_DIM);
          cached_positions[0] =
              params_.positions[token * params_.position_token_stride];
          cached_positions[1] = params_.positions_2d
              ? params_.positions[params_.position_axis_stride +
                                  token * params_.position_token_stride]
              : cached_positions[0];
          cached_positions[2] = params_.positions_2d
              ? params_.positions[2 * params_.position_axis_stride +
                                  token * params_.position_token_stride]
              : cached_positions[0];
        }
      }
    }
  }

  FusedParams<PositionType, IndexOutputType, MainCacheType> params_;
};

template <int INDEX_HEAD_DIM, int MAIN_HEAD_DIM, int ROTARY_DIM,
      typename PositionType, typename IndexOutputType,
      typename MainCacheType>
void launch(
  const torch::Tensor& q, const torch::Tensor& k,
  const torch::Tensor& positions, const torch::Tensor& cos_sin_cache,
  const torch::Tensor& q_weight, const torch::Tensor& k_weight,
  float index_epsilon, torch::Tensor& q_out, torch::Tensor& state_cache,
  const torch::Tensor& state_slots, const torch::Tensor& state_table,
  const torch::Tensor& query_starts,
  const torch::Tensor& logical_positions, torch::Tensor& compressed_cache,
  const torch::Tensor& compressed_slots,
  const torch::Tensor& compression_metadata, int compress_ratio,
  bool positions_2d, bool use_mrope_for_keys,
  bool cache_rope_positions, int mrope_height_section_size,
  int mrope_width_section_size, const torch::Tensor& main_qkv,
  const torch::Tensor& main_q_weight,
  const torch::Tensor& main_k_weight, float main_epsilon,
  torch::Tensor& main_cache, const torch::Tensor& main_slots,
  float main_k_scale, float main_v_scale, torch::Tensor& main_q_out,
  torch::Tensor& main_gate_out, int index_query_heads,
  int main_query_heads, int main_kv_heads, int total_tasks) {
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  const int num_tokens = static_cast<int>(q.size(0));
  const int64_t position_axis_stride =
    positions_2d ? positions.stride(0) : 0;
  const int64_t position_token_stride = positions.stride(-1);
  const PositionType* position_data = positions.data_ptr<PositionType>();
  FusedParams<PositionType, IndexOutputType, MainCacheType> params{
      (const bf16*)q.data_ptr(), q.stride(0),
      (const bf16*)k.data_ptr(), k.stride(0),
    (const bf16*)q_weight.data_ptr(), (const bf16*)k_weight.data_ptr(),
    (const bf16*)cos_sin_cache.data_ptr(), cos_sin_cache.stride(0),
    position_data,
      position_axis_stride, position_token_stride,
    (IndexOutputType*)q_out.data_ptr(), q_out.stride(0), q_out.stride(1),
    (bf16*)state_cache.data_ptr(), state_cache.stride(0),
    state_cache.stride(1), state_slots.data_ptr<int64_t>(),
    state_table.data_ptr<int32_t>(), state_table.stride(0),
    query_starts.data_ptr<int32_t>(), logical_positions.data_ptr<int64_t>(),
    (IndexOutputType*)compressed_cache.data_ptr(),
    compressed_cache.stride(0), compressed_cache.stride(1),
    compressed_slots.data_ptr<int64_t>(),
    compression_metadata.data_ptr<int32_t>(),
    (const bf16*)main_qkv.data_ptr(), (const bf16*)main_q_weight.data_ptr(),
    (const bf16*)main_k_weight.data_ptr(), (bf16*)main_q_out.data_ptr(),
    (bf16*)main_gate_out.data_ptr(), (MainCacheType*)main_cache.data_ptr(),
    main_cache.stride(0), main_cache.stride(1), main_cache.stride(2),
    main_slots.data_ptr<int64_t>(), num_tokens, index_query_heads,
    main_query_heads, main_kv_heads, (int)compression_metadata.size(0),
    (int)state_cache.size(0), (int)compressed_cache.size(0),
    (int)main_cache.size(0), (int)query_starts.size(0) - 1,
    compress_ratio, (int)state_cache.size(1),
    (int)compressed_cache.size(1), (int)main_cache.size(1), index_epsilon,
    main_epsilon, main_k_scale, main_v_scale, positions_2d,
    use_mrope_for_keys, cache_rope_positions, mrope_height_section_size,
    mrope_width_section_size};
    deepklox::nd_launch(
        queue,
        sycl::nd_range<1>(
            static_cast<size_t>(total_tasks /
                                SUBGROUPS_PER_WORK_GROUP) * WORK_GROUP_SIZE,
            WORK_GROUP_SIZE),
        FusedQsaPrepare<INDEX_HEAD_DIM, MAIN_HEAD_DIM, ROTARY_DIM,
            PositionType, IndexOutputType, MainCacheType>(
          params));
}
} // namespace qsa

namespace FLASH_NAMESPACE {
std::vector<torch::Tensor> qsa_prepare_xpu(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& positions,
    const torch::Tensor& cos_sin_cache, const torch::Tensor& q_weight,
    const torch::Tensor& k_weight, double index_epsilon, torch::Tensor q_out,
    torch::Tensor state_cache, const torch::Tensor& state_slots,
    const torch::Tensor& state_table, const torch::Tensor& query_starts,
    const torch::Tensor& logical_positions, torch::Tensor compressed_cache,
    const torch::Tensor& compressed_slots, const torch::Tensor& k_work_metadata,
    int64_t compress_ratio,
    std::optional<std::vector<int64_t>> mrope_section,
    std::optional<int64_t> rope_pos_offset, const torch::Tensor& main_qkv,
    const torch::Tensor& main_q_weight, const torch::Tensor& main_k_weight,
    double main_epsilon, torch::Tensor main_cache,
    const torch::Tensor& main_slots,
    double main_k_scale, double main_v_scale) {
  TORCH_CHECK(q.is_xpu(), "qsa_prepare_xpu: q must be on XPU");
  const at::DeviceGuard guard(q.device());
  qsa_check_device_arch("qsa_prepare_xpu");
  for (const torch::Tensor *t : std::initializer_list<const torch::Tensor *>{
           &k, &positions, &cos_sin_cache, &q_weight, &k_weight, &q_out,
           &state_cache, &state_slots, &state_table, &query_starts,
           &logical_positions, &compressed_cache, &compressed_slots,
           &k_work_metadata, &main_qkv, &main_q_weight, &main_k_weight,
           &main_cache, &main_slots})
    TORCH_CHECK(t->device() == q.device(),
                "qsa_prepare_xpu: all operands must be on q's device");
  TORCH_CHECK(k.dim() == 2 && k.size(1) > 0 && cos_sin_cache.dim() == 2 &&
                  main_cache.dim() == 4 && main_cache.size(3) >= 2 &&
                  main_cache.size(2) > 0,
              "qsa_prepare_xpu: invalid k / cos_sin_cache / main_cache rank "
              "or dimensions");
  const int64_t num_tokens = q.size(0);
  TORCH_CHECK(num_tokens <= std::numeric_limits<int32_t>::max(),
              "qsa_prepare: num_tokens exceeds int32 range");
  const int64_t index_head_dim = k.size(1);
  const int64_t main_head_dim = main_cache.size(3) / 2;
  const int64_t rotary_dim = cos_sin_cache.size(1);
  TORCH_CHECK(q.scalar_type() == torch::kBFloat16 && k.scalar_type() == torch::kBFloat16 &&
              main_qkv.scalar_type() == torch::kBFloat16, "inputs must be BF16");
  TORCH_CHECK(q.dim() == 2 && q.size(1) % index_head_dim == 0 && k.sizes() == torch::IntArrayRef({num_tokens, index_head_dim}), "indexer shapes mismatch");
  TORCH_CHECK(q.size(1) <= std::numeric_limits<int32_t>::max(),
              "qsa_prepare: q.size(1) exceeds int32 range");
  int index_query_heads = static_cast<int>(q.size(1) / index_head_dim);
  TORCH_CHECK(q_out.sizes() == torch::IntArrayRef({num_tokens, index_query_heads, index_head_dim}), "q_out shape mismatch");
  const auto index_dtype = q_out.scalar_type();
  TORCH_CHECK((index_dtype == torch::kBFloat16 ||
               index_dtype == torch::kFloat8_e4m3fn) &&
                  compressed_cache.scalar_type() == index_dtype,
              "q_out and compressed_cache must have the same BF16 or FP8-e4m3 dtype");
  TORCH_CHECK(cos_sin_cache.dim() == 2, "cos_sin_cache must be 2D");
  const auto main_cache_dtype = main_cache.scalar_type();
  TORCH_CHECK((main_cache_dtype == torch::kBFloat16 ||
               main_cache_dtype == torch::kFloat8_e4m3fn) &&
                  main_cache.dim() == 4 &&
                    main_cache.size(3) == 2 * main_head_dim,
                  "main cache must contain paired K/V heads");
  TORCH_CHECK(main_k_scale > 0.0 && main_v_scale > 0.0,
              "main cache scales must be positive");
  TORCH_CHECK(
      main_cache.size(2) <= std::numeric_limits<int32_t>::max() &&
          main_qkv.size(1) <= std::numeric_limits<int32_t>::max(),
      "qsa_prepare: main cache heads / main_qkv width exceed int32 range");
  int main_kv_heads = static_cast<int>(main_cache.size(2));
  int main_query_heads =
      static_cast<int>(main_qkv.size(1) / (2 * main_head_dim)) - main_kv_heads;
      TORCH_CHECK(main_query_heads > 0 && main_qkv.sizes() == torch::IntArrayRef({num_tokens, 2LL * (main_query_heads + main_kv_heads) * main_head_dim}), "main_qkv shape mismatch");
  TORCH_CHECK(compress_ratio == 4 && state_cache.dim() == 4 &&
                  state_cache.size(1) >= compress_ratio &&
                  compressed_cache.dim() == 4 &&
                  compressed_cache.size(1) > 0 &&
                  compressed_cache.size(2) == 1 &&
                  compressed_cache.size(3) == index_head_dim,
              "invalid Qwen3.8 side-cache layout");
  TORCH_CHECK(query_starts.scalar_type() == torch::kInt32 && state_table.scalar_type() == torch::kInt32 && k_work_metadata.scalar_type() == torch::kInt32, "int32 metadata required");
  TORCH_CHECK(logical_positions.scalar_type() == torch::kInt64 && state_slots.scalar_type() == torch::kInt64 && compressed_slots.scalar_type() == torch::kInt64 && main_slots.scalar_type() == torch::kInt64, "int64 slots/positions required");
  TORCH_CHECK(query_starts.dim() == 1 && query_starts.numel() >= 2,
              "query_starts must contain a terminal offset");
  TORCH_CHECK(state_table.dim() == 2 &&
                  state_table.size(0) == query_starts.numel() - 1 &&
                  state_table.size(1) >= 1,
              "state table shape mismatch");
  TORCH_CHECK(logical_positions.numel() >= num_tokens &&
                  state_slots.numel() >= num_tokens &&
                  compressed_slots.numel() >= num_tokens &&
                  main_slots.numel() >= num_tokens,
              "per-token metadata is too short");
  TORCH_CHECK(k_work_metadata.dim() == 2 && k_work_metadata.size(1) == 2,
              "k_work_metadata must be [work,2]");
  // Bound task routing and metadata indexing before narrowing or allocating.
  TORCH_CHECK(k_work_metadata.numel() <= std::numeric_limits<int32_t>::max(),
              "qsa_prepare: total task count exceeds int32 range");
  const int64_t total_tasks_i64 =
      k_work_metadata.size(0) + num_tokens * index_query_heads +
      num_tokens * (static_cast<int64_t>(main_query_heads) + main_kv_heads) +
      (qsa::SUBGROUPS_PER_WORK_GROUP - 1);
  TORCH_CHECK(total_tasks_i64 <= std::numeric_limits<int32_t>::max(),
              "qsa_prepare: total task count exceeds int32 range");
  const int total_tasks = static_cast<int>(total_tasks_i64);
  TORCH_CHECK(state_slots.is_contiguous() && compressed_slots.is_contiguous() &&
                  main_slots.is_contiguous() &&
                  logical_positions.is_contiguous() &&
                  query_starts.is_contiguous() && state_table.stride(1) == 1 &&
                  k_work_metadata.is_contiguous(),
              "qsa_prepare_xpu: slot / position / metadata tensors must be "
              "contiguous");
  TORCH_CHECK(q_weight.is_contiguous() && q_weight.numel() == index_head_dim &&
                  k_weight.is_contiguous() &&
                  k_weight.numel() == index_head_dim &&
                  main_q_weight.is_contiguous() &&
                  main_q_weight.numel() == main_head_dim &&
                  main_k_weight.is_contiguous() &&
                  main_k_weight.numel() == main_head_dim,
              "qsa_prepare_xpu: q/k weights must be contiguous with one "
              "element per head_dim");
  TORCH_CHECK(positions.scalar_type() == torch::kInt64 ||
                  positions.scalar_type() == torch::kInt32,
              "qsa_prepare_xpu: positions must be int32/int64");
  TORCH_CHECK(std::isfinite(index_epsilon) && std::isfinite(main_epsilon) &&
                  index_epsilon >= 0.0 && main_epsilon >= 0.0,
              "qsa_prepare_xpu: epsilon must be finite and non-negative");
  TORCH_CHECK(q.stride(-1) == 1 && k.stride(-1) == 1 &&
                  q_out.stride(-1) == 1 && cos_sin_cache.is_contiguous() &&
                  state_cache.stride(-1) == 1 &&
                  compressed_cache.stride(-1) == 1 &&
                  main_qkv.is_contiguous() && main_cache.stride(-1) == 1,
              "QSA innermost dimensions must be contiguous");
  TORCH_CHECK(q_weight.scalar_type() == torch::kBFloat16 &&
                  k_weight.scalar_type() == torch::kBFloat16 &&
                  main_q_weight.scalar_type() == torch::kBFloat16 &&
                  main_k_weight.scalar_type() == torch::kBFloat16 &&
                  cos_sin_cache.scalar_type() == torch::kBFloat16 &&
                  state_cache.scalar_type() == torch::kBFloat16,
              "weights, cos/sin, and raw state must be BF16");
  bool positions_2d = positions.dim() == 2;
  bool use_mrope_for_keys =
      mrope_section.has_value() && !mrope_section->empty();
  TORCH_CHECK((positions_2d && positions.size(0) == 3 &&
                 positions.size(1) >= num_tokens) ||
                  (!positions_2d && positions.dim() == 1 &&
                   positions.size(0) >= num_tokens),
              "positions must be [tokens] or [3,tokens]");
  TORCH_CHECK(!positions_2d || use_mrope_for_keys,
              "three-axis positions require MRoPE sections");
  TORCH_CHECK(!use_mrope_for_keys || mrope_section->size() == 3,
              "MRoPE section must have three entries");
  TORCH_CHECK(
      !use_mrope_for_keys ||
          ((*mrope_section)[1] >= 0 && (*mrope_section)[2] >= 0 &&
           (*mrope_section)[1] <= std::numeric_limits<int32_t>::max() / 3 &&
           (*mrope_section)[2] <= std::numeric_limits<int32_t>::max() / 3),
      "qsa_prepare_xpu: MRoPE sections out of range");
  TORCH_CHECK(!rope_pos_offset || *rope_pos_offset == index_head_dim,
              "rope_pos_offset must be None or index_head_dim");
  TORCH_CHECK(!rope_pos_offset || state_cache.size(3) >= index_head_dim + 12,
              "raw state cache lacks room for three int64 RoPE positions");
  auto main_q_out = torch::empty(
      {num_tokens, main_query_heads, main_head_dim}, main_qkv.options());
  auto main_gate_out = torch::empty_like(main_q_out);
  if (!num_tokens) return {main_q_out, main_gate_out};
    int mrope_height_section_size =
      use_mrope_for_keys ? static_cast<int>((*mrope_section)[1]) : 0;
    int mrope_width_section_size =
      use_mrope_for_keys ? static_cast<int>((*mrope_section)[2]) : 0;
#define LAUNCH_QSA(ID, MD, RD, POSITION_TYPE, INDEX_OUTPUT_TYPE, MAIN_CACHE_TYPE) \
  qsa::launch<ID, MD, RD, POSITION_TYPE, INDEX_OUTPUT_TYPE, MAIN_CACHE_TYPE>( \
      q, k, positions, cos_sin_cache, q_weight, k_weight, index_epsilon,    \
      q_out,                                                                \
      state_cache, state_slots, state_table, query_starts, logical_positions, \
      compressed_cache, compressed_slots, k_work_metadata, compress_ratio,   \
      positions_2d, use_mrope_for_keys, rope_pos_offset.has_value(),         \
      mrope_height_section_size, mrope_width_section_size, main_qkv,          \
      main_q_weight, main_k_weight, main_epsilon, main_cache, main_slots,     \
      main_k_scale, main_v_scale, main_q_out, main_gate_out,                 \
      index_query_heads, main_query_heads, main_kv_heads, total_tasks)
#define DISPATCH_OUTPUTS(ID, MD, RD, POSITION_TYPE)                          \
  do {                                                                       \
    if (index_dtype == torch::kBFloat16 &&                                   \
        main_cache_dtype == torch::kBFloat16)                                \
      LAUNCH_QSA(ID, MD, RD, POSITION_TYPE, qsa::bf16, qsa::bf16);           \
    else if (index_dtype == torch::kBFloat16)                                \
      LAUNCH_QSA(ID, MD, RD, POSITION_TYPE, qsa::bf16, qsa::fp8);            \
    else if (main_cache_dtype == torch::kBFloat16)                           \
      LAUNCH_QSA(ID, MD, RD, POSITION_TYPE, qsa::fp8, qsa::bf16);            \
    else                                                                     \
      LAUNCH_QSA(ID, MD, RD, POSITION_TYPE, qsa::fp8, qsa::fp8);             \
  } while (false)
#define DISPATCH_POSITION(ID, MD, RD)                                        \
  do {                                                                       \
    if (positions.scalar_type() == torch::kInt64)                            \
      DISPATCH_OUTPUTS(ID, MD, RD, int64_t);                                 \
    else {                                                                   \
      TORCH_CHECK(positions.scalar_type() == torch::kInt32,                  \
                  "positions must be int32/int64");                         \
      DISPATCH_OUTPUTS(ID, MD, RD, int32_t);                                 \
    }                                                                        \
  } while (false)
  // Keep the supported dimension set small so every hot path remains a fully
  // specialized compile-time kernel. The current profiles cover the common
  // QSA configurations without adding runtime dimension loops.
  // TODO: Add explicit template instantiations here for other frequently used
  // index/main head dimensions or rotary dimensions once they are required.
  if (index_head_dim == 128 && main_head_dim == 256 && rotary_dim == 64)
    DISPATCH_POSITION(128, 256, 64);
  else if (index_head_dim == 128 && main_head_dim == 128 && rotary_dim == 64)
    DISPATCH_POSITION(128, 128, 64);
  else if (index_head_dim == 128 && main_head_dim == 128 && rotary_dim == 32)
    DISPATCH_POSITION(128, 128, 32);
  else
    TORCH_CHECK(false, "unsupported QSA dimensions: index_head_dim=",
                index_head_dim, ", main_head_dim=", main_head_dim,
                ", rotary_dim=", rotary_dim);
#undef DISPATCH_POSITION
#undef DISPATCH_OUTPUTS
#undef LAUNCH_QSA
  return {main_q_out, main_gate_out};
}
} // namespace FLASH_NAMESPACE
