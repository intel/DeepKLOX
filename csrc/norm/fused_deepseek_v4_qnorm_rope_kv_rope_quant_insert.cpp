// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
// Fused DeepSeek-V4.1 Q preparation + GPT-J RoPE + packed KV cache insert.

#include <sycl/sycl.hpp>
#include <ATen/ops/_assert_async.h>
#include <cstdlib>
#include <string>
#include "utils.h"
#include "../register_policy.h"
#include "../sycl_launch.h"
#include <c10/xpu/XPUStream.h>
#include <cstdint>
#include "sycl/ext/oneapi/experimental/float_8bit/types.hpp"
#include <torch/all.h>

namespace vllm {

using bf16_t = sycl::ext::oneapi::bfloat16;

static constexpr float FP8_MAX = 448.0f;

// Register-only bf16x2 (un)packing; no address-taking, so the packed
// register arrays never spill to private memory.
inline float bf16x2_lo(uint32_t w) {
  return static_cast<float>(
      sycl::bit_cast<bf16_t>(static_cast<uint16_t>(w)));
}
inline float bf16x2_hi(uint32_t w) {
  return static_cast<float>(
      sycl::bit_cast<bf16_t>(static_cast<uint16_t>(w >> 16)));
}
inline uint32_t pack_bf16x2(float lo, float hi) {
  const uint16_t l = sycl::bit_cast<uint16_t>(static_cast<bf16_t>(lo));
  const uint16_t h = sycl::bit_cast<uint16_t>(static_cast<bf16_t>(hi));
  return static_cast<uint32_t>(l) | (static_cast<uint32_t>(h) << 16);
}

// Ceil to power-of-2 via IEEE754 bit hack; also returns biased exponent.
inline float fast_ceil_pow2(float x, uint32_t& out_scale_exp) {
  uint32_t bits = sycl::bit_cast<uint32_t>(x);
  if (bits & 0x7FFFFF) {
    bits = (bits + 0x800000) & 0xFF800000u;
  }
  out_scale_exp = bits >> 23;
  return sycl::bit_cast<float>(bits);
}

inline uint8_t scaled_quant_e4m3(float src, float inv_scale) {
  const float scaled = sycl::fmax(
      -FP8_MAX, sycl::fmin(src * inv_scale, FP8_MAX));
  const sycl::half half_value = static_cast<sycl::half>(scaled);
  using fp8_e4m3 = sycl::ext::oneapi::experimental::fp8_e4m3;
  return static_cast<uint8_t>(fp8_e4m3(half_value).vals[0]);
}

template <int HEAD_DIM, int ROPE_DIM>
class QnormRopeKvInsertMxfp8V41Kernel;

template <int HEAD_DIM, int ROPE_DIM>
class QropeKvInsertMxfp8V41Kernel;

template <int HEAD_DIM, int ROPE_DIM>
void qnorm_rope_kv_insert_mxfp8_v41_kernel(
    sycl::queue& queue,
    const bf16_t* __restrict__ q_in_,
    bf16_t* __restrict__ q_out_,
    const bf16_t* __restrict__ kv_,
    uint8_t* __restrict__ cache_,
    const int64_t* __restrict__ slot_mapping_,
    const int64_t* __restrict__ position_ids_,
    const float* __restrict__ cos_sin_cache_,
    float eps_,
    int64_t num_tokens_,
    int64_t num_tokens_insert_,
    int64_t num_heads_q_,
    int64_t num_heads_q_padded_,
    int64_t block_size_,
    int64_t q_in_stride_token_,
    int64_t q_in_stride_head_,
    int64_t q_out_stride_token_,
    int64_t q_out_stride_head_,
    int64_t kv_stride_token_,
    int64_t cache_block_stride_,
    int64_t cache_stride_pos_,
    bool kv_mxfp8_,
    bool apply_q_rope_) {
  enum : int {
    NOPE_DIM = HEAD_DIM - ROPE_DIM,
    HALF_ROPE = ROPE_DIM / 2,
    SG_SIZE = 16,
    WG_SIZE = 512,
    SUBGROUPS_PER_WG = WG_SIZE / SG_SIZE,
    QUANT_BLOCK = 32,
    NUM_QUANT_BLOCKS = HEAD_DIM / QUANT_BLOCK,
    NOPE_ITERS = NOPE_DIM / (2 * SG_SIZE),
    ROPE_ITERS = HALF_ROPE / SG_SIZE,
  };
    static_assert(NOPE_ITERS == 14);
    static_assert(ROPE_ITERS == 2);
    static_assert(NUM_QUANT_BLOCKS == NOPE_ITERS + ROPE_ITERS);

  const size_t slots_per_token = num_heads_q_padded_ + 1;
  const size_t total_subgroups =
      static_cast<size_t>(num_tokens_) * slots_per_token;
  const size_t num_workgroups =
      (total_subgroups + SUBGROUPS_PER_WG - 1) / SUBGROUPS_PER_WG;
    sycl::range<2> global(num_workgroups, WG_SIZE);
    sycl::range<2> local(1, WG_SIZE);

    struct Kernel {
      const bf16_t* __restrict__ q_in_;
      bf16_t* __restrict__ q_out_;
      const bf16_t* __restrict__ kv_;
      uint8_t* __restrict__ cache_;
      const int64_t* __restrict__ slot_mapping_;
      const int64_t* __restrict__ position_ids_;
      const float* __restrict__ cos_sin_cache_;
      float eps_;
      int64_t num_tokens_;
      int64_t num_tokens_insert_;
      int64_t num_heads_q_;
      int64_t num_heads_q_padded_;
      int64_t block_size_;
      int64_t q_in_stride_token_;
      int64_t q_in_stride_head_;
      int64_t q_out_stride_token_;
      int64_t q_out_stride_head_;
      int64_t kv_stride_token_;
      int64_t cache_block_stride_;
      int64_t cache_stride_pos_;
      bool kv_mxfp8_;
      bool apply_q_rope_;
      size_t slots_per_token;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>,
            DEEPKLOX_GRF_PROP(128)};
      }

      void operator()(sycl::nd_item<2> item) const {
#pragma clang fp contract(off)
        const uint32_t workgroup_id =
          static_cast<uint32_t>(item.get_group(0));
          const uint32_t subgroup_id =
          static_cast<uint32_t>(item.get_local_id(1)) / SG_SIZE;
        const sycl::sub_group sg = item.get_sub_group();
          const uint32_t lane =
          static_cast<uint32_t>(sg.get_local_linear_id());
          const uint32_t global_subgroup_id =
          workgroup_id * SUBGROUPS_PER_WG + subgroup_id;
          const uint32_t token_idx =
              global_subgroup_id / static_cast<uint32_t>(slots_per_token);
          const uint32_t slot_idx =
              global_subgroup_id % static_cast<uint32_t>(slots_per_token);
          if (token_idx >= num_tokens_) return;

          const bool is_kv = slot_idx == num_heads_q_padded_;
          const bool is_pad_q = !is_kv && slot_idx >= num_heads_q_;
          if (is_kv && token_idx >= num_tokens_insert_) return;

          if (is_pad_q) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                q_out_ + token_idx * q_out_stride_token_ +
                slot_idx * q_out_stride_head_);
#pragma unroll
            for (int i = 0; i < HEAD_DIM / (2 * SG_SIZE); ++i) {
              dst[lane + i * SG_SIZE] = 0;
            }
            return;
          }

          const int64_t pos = position_ids_[token_idx];
          const int64_t slot_id =
              is_kv ? slot_mapping_[token_idx] : int64_t{0};
          const bf16_t* src;
          uint8_t* token_data = nullptr;
          uint8_t* token_scales = nullptr;
          if (is_kv) {
            if (slot_id < 0) return;
            src = kv_ + token_idx * kv_stride_token_;
            const uint32_t uslot = static_cast<uint32_t>(slot_id);
            const uint32_t ublock = static_cast<uint32_t>(block_size_);
            const uint32_t block_idx = uslot / ublock;
            const uint32_t pos_in_block = uslot % ublock;
            uint8_t* block_base =
                cache_ + static_cast<int64_t>(block_idx) * cache_block_stride_;
            const int token_data_bytes =
                kv_mxfp8_ ? HEAD_DIM : NOPE_DIM + ROPE_DIM * 2;
            const int scale_bytes = kv_mxfp8_ ? NUM_QUANT_BLOCKS : 8;
            token_data = block_base +
                         static_cast<int64_t>(pos_in_block) *
                             (token_data_bytes + (kv_mxfp8_ ? scale_bytes : 0));
            token_scales =
                kv_mxfp8_
                    ? token_data + token_data_bytes
                    : block_base + block_size_ * token_data_bytes +
                          static_cast<int64_t>(pos_in_block) * scale_bytes;
          } else {
            src = q_in_ + token_idx * q_in_stride_token_ +
                slot_idx * q_in_stride_head_;
          }

          uint32_t nope_regs[NOPE_ITERS];
          const uint32_t* src_words = reinterpret_cast<const uint32_t*>(src);
          uint32_t rope_regs[ROPE_ITERS];
          const uint32_t* rope_src =
              reinterpret_cast<const uint32_t*>(src + NOPE_DIM);
          float sum_sq = 0.0f;
          float local_max[NOPE_ITERS];
#pragma unroll
          for (int i = 0; i < NOPE_ITERS; ++i) {
            nope_regs[i] = src_words[lane + i * SG_SIZE];
            const float v0 = bf16x2_lo(nope_regs[i]);
            const float v1 = bf16x2_hi(nope_regs[i]);
            if (!is_kv) {
              sum_sq += v0 * v0 + v1 * v1;
            } else {
              local_max[i] = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
            }
          }
#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            rope_regs[pp] = rope_src[lane + pp * SG_SIZE];
            if (!is_kv) {
              const float v0 = bf16x2_lo(rope_regs[pp]);
              const float v1 = bf16x2_hi(rope_regs[pp]);
              sum_sq += v0 * v0 + v1 * v1;
            }
          }

          const float* cos_ptr = cos_sin_cache_ + pos * cache_stride_pos_;
          const float* sin_ptr = cos_ptr + HALF_ROPE;
          float cos_regs[ROPE_ITERS];
          float sin_regs[ROPE_ITERS];
#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            const int pair = lane + pp * SG_SIZE;
            cos_regs[pp] = cos_ptr[pair];
            sin_regs[pp] = sin_ptr[pair];
          }

          float rrms = 1.0f;
          if (!is_kv) {
            sum_sq = sycl::reduce_over_group(sg, sum_sq, sycl::plus<float>());
            rrms = sycl::rsqrt(sum_sq / static_cast<float>(HEAD_DIM) + eps_);
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                q_out_ + token_idx * q_out_stride_token_ +
                slot_idx * q_out_stride_head_);
#pragma unroll
            for (int i = 0; i < NOPE_ITERS; ++i) {
              dst[lane + i * SG_SIZE] = pack_bf16x2(
                  bf16x2_lo(nope_regs[i]) * rrms,
                  bf16x2_hi(nope_regs[i]) * rrms);
            }
          } else if (kv_mxfp8_) {
#pragma unroll
            for (int i = 0; i < NOPE_ITERS; ++i) {
              float block_absmax = sycl::reduce_over_group(
                  sg, local_max[i], sycl::maximum<float>());
              block_absmax = sycl::fmax(block_absmax, 1e-4f);
              uint32_t scale_exp;
              fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
              const float inv_scale =
                  sycl::bit_cast<float>((254u - scale_exp) << 23);
                const uint32_t b0 =
                  scaled_quant_e4m3(bf16x2_lo(nope_regs[i]), inv_scale);
                const uint32_t b1 =
                  scaled_quant_e4m3(bf16x2_hi(nope_regs[i]), inv_scale);
              reinterpret_cast<uint16_t*>(token_data + i * QUANT_BLOCK)[lane] =
                  static_cast<uint16_t>(b0 | (b1 << 8));
              if (lane == 0) {
                token_scales[i] = static_cast<uint8_t>(scale_exp);
              }
            }
          } else {
#pragma unroll
            for (int b = 0; b < NOPE_ITERS / 2; ++b) {
              const float pair_max =
                  sycl::fmax(local_max[2 * b], local_max[2 * b + 1]);
              float block_absmax = sycl::reduce_over_group(
                  sg, pair_max, sycl::maximum<float>());
              block_absmax = sycl::fmax(block_absmax, 1e-4f);
              uint32_t scale_exp;
              fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
              const float inv_scale =
                  sycl::bit_cast<float>((254u - scale_exp) << 23);
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const int i = 2 * b + half;
                const uint32_t b0 =
                  scaled_quant_e4m3(bf16x2_lo(nope_regs[i]), inv_scale);
                const uint32_t b1 =
                  scaled_quant_e4m3(bf16x2_hi(nope_regs[i]), inv_scale);
                reinterpret_cast<uint16_t*>(token_data + i * QUANT_BLOCK)[lane] =
                    static_cast<uint16_t>(b0 | (b1 << 8));
              }
              if (lane == 0) {
                token_scales[b] = static_cast<uint8_t>(scale_exp);
              }
            }
          }

#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            float v0 = bf16x2_lo(rope_regs[pp]) * rrms;
            float v1 = bf16x2_hi(rope_regs[pp]) * rrms;
            if (is_kv || apply_q_rope_) {
              const float v0_cos = v0 * cos_regs[pp];
              const float v1_sin = v1 * sin_regs[pp];
              const float v0_sin = v0 * sin_regs[pp];
              const float v1_cos = v1 * cos_regs[pp];
              const float rotated0 = v0_cos - v1_sin;
              v1 = v0_sin + v1_cos;
              v0 = rotated0;
            }
            const uint32_t rotated = pack_bf16x2(v0, v1);
            if (!is_kv) {
              uint32_t* dst = reinterpret_cast<uint32_t*>(
                  q_out_ + token_idx * q_out_stride_token_ +
                  slot_idx * q_out_stride_head_ + NOPE_DIM);
              dst[lane + pp * SG_SIZE] = rotated;
            } else if (kv_mxfp8_) {
              const float rounded_v0 = bf16x2_lo(rotated);
              const float rounded_v1 = bf16x2_hi(rotated);
              float block_absmax = sycl::reduce_over_group(
                  sg,
                  sycl::fmax(
                      sycl::fabs(rounded_v0), sycl::fabs(rounded_v1)),
                  sycl::maximum<float>());
              block_absmax = sycl::fmax(block_absmax, 1e-4f);
              uint32_t scale_exp;
              fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
              const float inv_scale =
                  sycl::bit_cast<float>((254u - scale_exp) << 23);
              const uint32_t b0 = scaled_quant_e4m3(rounded_v0, inv_scale);
              const uint32_t b1 = scaled_quant_e4m3(rounded_v1, inv_scale);
              const int block = NOPE_ITERS + pp;
              reinterpret_cast<uint16_t*>(token_data + block * QUANT_BLOCK)[lane] =
                  static_cast<uint16_t>(b0 | (b1 << 8));
              if (lane == 0) {
                token_scales[block] = static_cast<uint8_t>(scale_exp);
              }
            } else {
              reinterpret_cast<uint32_t*>(token_data + NOPE_DIM)[
                  lane + pp * SG_SIZE] = rotated;
            }
          }
          if (is_kv && !kv_mxfp8_ && lane == 0) token_scales[7] = 0;
      }
    };
    deepklox::nd_launch<QnormRopeKvInsertMxfp8V41Kernel<HEAD_DIM, ROPE_DIM>>(
        queue, sycl::nd_range<2>(global, local),
        Kernel{q_in_, q_out_, kv_, cache_, slot_mapping_, position_ids_,
               cos_sin_cache_, eps_, num_tokens_, num_tokens_insert_,
               num_heads_q_, num_heads_q_padded_, block_size_,
               q_in_stride_token_, q_in_stride_head_, q_out_stride_token_,
               q_out_stride_head_, kv_stride_token_, cache_block_stride_,
               cache_stride_pos_, kv_mxfp8_, apply_q_rope_, slots_per_token});
}

template <int HEAD_DIM, int ROPE_DIM>
void qrope_kv_insert_mxfp8_v41_kernel(
    sycl::queue& queue,
    const bf16_t* __restrict__ q_in_,
    bf16_t* __restrict__ q_out_,
    const bf16_t* __restrict__ kv_,
    uint8_t* __restrict__ cache_,
    const int64_t* __restrict__ slot_mapping_,
    const int64_t* __restrict__ position_ids_,
    const float* __restrict__ cos_sin_cache_,
    int64_t num_tokens_,
    int64_t num_tokens_insert_,
    int64_t num_heads_q_,
    int64_t num_heads_q_padded_,
    int64_t block_size_,
    int64_t q_in_stride_token_,
    int64_t q_in_stride_head_,
    int64_t q_out_stride_token_,
    int64_t q_out_stride_head_,
    int64_t kv_stride_token_,
    int64_t cache_block_stride_,
    int64_t cache_stride_pos_,
    bool kv_mxfp8_,
    bool apply_q_rope_) {
  enum : int {
    NOPE_DIM = HEAD_DIM - ROPE_DIM,
    HALF_ROPE = ROPE_DIM / 2,
    SG_SIZE = 16,
    WG_SIZE = 256,
    SUBGROUPS_PER_WG = WG_SIZE / SG_SIZE,
    QUANT_BLOCK = 32,
    NUM_QUANT_BLOCKS = HEAD_DIM / QUANT_BLOCK,
    NOPE_ITERS = NOPE_DIM / (2 * SG_SIZE),
    ROPE_ITERS = HALF_ROPE / SG_SIZE,
  };
  static_assert(NOPE_DIM % (2 * SG_SIZE) == 0);
  static_assert(HALF_ROPE % SG_SIZE == 0);
  static_assert(NUM_QUANT_BLOCKS == NOPE_ITERS + ROPE_ITERS);

  // MXFP8: one sub-group per 32-dim quant block of the KV row.
  const size_t slots_per_token =
      num_heads_q_padded_ + (kv_mxfp8_ ? NUM_QUANT_BLOCKS : 1);
  const size_t total_subgroups =
      static_cast<size_t>(num_tokens_) * slots_per_token;
  const size_t num_workgroups =
      (total_subgroups + SUBGROUPS_PER_WG - 1) / SUBGROUPS_PER_WG;
    sycl::range<2> global(num_workgroups, WG_SIZE);
    sycl::range<2> local(1, WG_SIZE);

    struct Kernel {
      const bf16_t* __restrict__ q_in_;
      bf16_t* __restrict__ q_out_;
      const bf16_t* __restrict__ kv_;
      uint8_t* __restrict__ cache_;
      const int64_t* __restrict__ slot_mapping_;
      const int64_t* __restrict__ position_ids_;
      const float* __restrict__ cos_sin_cache_;
      int64_t num_tokens_;
      int64_t num_tokens_insert_;
      int64_t num_heads_q_;
      int64_t num_heads_q_padded_;
      int64_t block_size_;
      int64_t q_in_stride_token_;
      int64_t q_in_stride_head_;
      int64_t q_out_stride_token_;
      int64_t q_out_stride_head_;
      int64_t kv_stride_token_;
      int64_t cache_block_stride_;
      int64_t cache_stride_pos_;
      bool kv_mxfp8_;
      bool apply_q_rope_;
      size_t slots_per_token;

      auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<SG_SIZE>,
            DEEPKLOX_GRF_PROP(128)};
      }

      void operator()(sycl::nd_item<2> item) const {
#pragma clang fp contract(off)
        const uint32_t workgroup_id =
          static_cast<uint32_t>(item.get_group(0));
          const uint32_t subgroup_id =
          static_cast<uint32_t>(item.get_local_id(1)) / SG_SIZE;
        const sycl::sub_group sg = item.get_sub_group();
          const uint32_t lane =
          static_cast<uint32_t>(sg.get_local_linear_id());
          const uint32_t global_subgroup_id =
          workgroup_id * SUBGROUPS_PER_WG +
          subgroup_id;
          const uint32_t token_idx =
              global_subgroup_id / static_cast<uint32_t>(slots_per_token);
          const uint32_t slot_idx =
              global_subgroup_id % static_cast<uint32_t>(slots_per_token);
          if (token_idx >= num_tokens_) return;

          if (kv_mxfp8_ && slot_idx >= num_heads_q_padded_) {
            if (token_idx >= num_tokens_insert_) return;
            const int64_t slot_id = slot_mapping_[token_idx];
            if (slot_id < 0) return;
            const int block =
                static_cast<int>(slot_idx - num_heads_q_padded_);
            const uint32_t word = reinterpret_cast<const uint32_t*>(
                kv_ + token_idx * kv_stride_token_)[block * SG_SIZE + lane];
            float v0 = bf16x2_lo(word);
            float v1 = bf16x2_hi(word);
            if (block >= NOPE_ITERS) {
              const int64_t pos = position_ids_[token_idx];
              const float* cos_ptr = cos_sin_cache_ + pos * cache_stride_pos_;
              const int pair = lane + (block - NOPE_ITERS) * SG_SIZE;
              const float c = cos_ptr[pair];
              const float s = cos_ptr[HALF_ROPE + pair];
              const float rotated0 = v0 * c - v1 * s;
              v1 = v0 * s + v1 * c;
              v0 = rotated0;
              const uint32_t rotated = pack_bf16x2(v0, v1);
              v0 = bf16x2_lo(rotated);
              v1 = bf16x2_hi(rotated);
            }
            const uint32_t uslot = static_cast<uint32_t>(slot_id);
            const uint32_t ublock = static_cast<uint32_t>(block_size_);
            // V4.1 record per token: [512 B e4m3 data][16 B e8m0 scales].
            uint8_t* token_record = cache_ +
                static_cast<int64_t>(uslot / ublock) * cache_block_stride_ +
                static_cast<int64_t>(uslot % ublock) *
                    (HEAD_DIM + NUM_QUANT_BLOCKS);
            float block_absmax = sycl::reduce_over_group(
                sg, sycl::fmax(sycl::fabs(v0), sycl::fabs(v1)),
                sycl::maximum<float>());
            block_absmax = sycl::fmax(block_absmax, 1e-4f);
            uint32_t scale_exp;
            fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
            const float inv_scale =
                sycl::bit_cast<float>((254u - scale_exp) << 23);
            const uint32_t b0 = scaled_quant_e4m3(v0, inv_scale);
            const uint32_t b1 = scaled_quant_e4m3(v1, inv_scale);
            reinterpret_cast<uint16_t*>(token_record + block * QUANT_BLOCK)[
                lane] = static_cast<uint16_t>(b0 | (b1 << 8));
            if (lane == 0) {
              token_record[HEAD_DIM + block] = static_cast<uint8_t>(scale_exp);
            }
            return;
          }

          const bool is_kv = slot_idx == num_heads_q_padded_;
          const bool is_pad_q = !is_kv && slot_idx >= num_heads_q_;
          if (is_kv && token_idx >= num_tokens_insert_) return;

          if (is_pad_q) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                q_out_ + token_idx * q_out_stride_token_ +
                slot_idx * q_out_stride_head_);
#pragma unroll
            for (int i = 0; i < HEAD_DIM / (2 * SG_SIZE); ++i) {
              dst[lane + i * SG_SIZE] = 0;
            }
            return;
          }

          const int64_t pos = position_ids_[token_idx];
          const int64_t slot_id =
              is_kv ? slot_mapping_[token_idx] : int64_t{0};
          const bf16_t* src;
          uint8_t* token_data = nullptr;
          uint8_t* token_scales = nullptr;
          if (is_kv) {
            if (slot_id < 0) return;
            src = kv_ + token_idx * kv_stride_token_;
            const uint32_t uslot = static_cast<uint32_t>(slot_id);
            const uint32_t ublock = static_cast<uint32_t>(block_size_);
            const uint32_t block_idx = uslot / ublock;
            const uint32_t pos_in_block = uslot % ublock;
            uint8_t* block_base =
                cache_ + static_cast<int64_t>(block_idx) * cache_block_stride_;
            const int token_data_bytes =
              kv_mxfp8_ ? HEAD_DIM : NOPE_DIM + ROPE_DIM * 2;
            const int scale_bytes = kv_mxfp8_ ? NUM_QUANT_BLOCKS : 8;
            token_data = block_base +
                         static_cast<int64_t>(pos_in_block) *
                             (token_data_bytes + (kv_mxfp8_ ? scale_bytes : 0));
            token_scales =
                kv_mxfp8_
                    ? token_data + token_data_bytes
                    : block_base + block_size_ * token_data_bytes +
                          static_cast<int64_t>(pos_in_block) * scale_bytes;
          } else {
            src = q_in_ + token_idx * q_in_stride_token_ +
                slot_idx * q_in_stride_head_;
          }

          uint32_t nope_regs[NOPE_ITERS];
          const uint32_t* src_words = reinterpret_cast<const uint32_t*>(src);
          uint32_t rope_regs[ROPE_ITERS];
          const uint32_t* rope_src =
              reinterpret_cast<const uint32_t*>(src + NOPE_DIM);
          float local_max[NOPE_ITERS];
#pragma unroll
          for (int i = 0; i < NOPE_ITERS; ++i) {
            nope_regs[i] = src_words[lane + i * SG_SIZE];
            if (is_kv) {
              local_max[i] = sycl::fmax(
                  sycl::fabs(bf16x2_lo(nope_regs[i])),
                  sycl::fabs(bf16x2_hi(nope_regs[i])));
            }
          }
#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            rope_regs[pp] = rope_src[lane + pp * SG_SIZE];
          }

          const float* cos_ptr = cos_sin_cache_ + pos * cache_stride_pos_;
          const float* sin_ptr = cos_ptr + HALF_ROPE;
          float cos_regs[ROPE_ITERS];
          float sin_regs[ROPE_ITERS];
#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            const int pair = lane + pp * SG_SIZE;
            cos_regs[pp] = cos_ptr[pair];
            sin_regs[pp] = sin_ptr[pair];
          }

#pragma unroll
          for (int pp = 0; pp < ROPE_ITERS; ++pp) {
            float v0 = bf16x2_lo(rope_regs[pp]);
            float v1 = bf16x2_hi(rope_regs[pp]);
            if (is_kv || apply_q_rope_) {
              const float rotated0 =
                  v0 * cos_regs[pp] - v1 * sin_regs[pp];
              v1 = v0 * sin_regs[pp] + v1 * cos_regs[pp];
              v0 = rotated0;
            }
            const uint32_t rotated = pack_bf16x2(v0, v1);
            if (!is_kv) {
              uint32_t* rope_dst = reinterpret_cast<uint32_t*>(
                  q_out_ + token_idx * q_out_stride_token_ +
                  slot_idx * q_out_stride_head_ + NOPE_DIM);
              rope_dst[lane + pp * SG_SIZE] = rotated;
              continue;
            }
            if (!kv_mxfp8_) {
              reinterpret_cast<uint32_t*>(token_data + NOPE_DIM)[
                  lane + pp * SG_SIZE] = rotated;
              continue;
            }

            const float rounded_v0 = bf16x2_lo(rotated);
            const float rounded_v1 = bf16x2_hi(rotated);
            const float local_absmax =
                sycl::fmax(sycl::fabs(rounded_v0), sycl::fabs(rounded_v1));
            float block_absmax = sycl::reduce_over_group(
                sg, local_absmax, sycl::maximum<float>());
            block_absmax = sycl::fmax(block_absmax, 1e-4f);
            uint32_t scale_exp;
            fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
            const float inv_scale =
                sycl::bit_cast<float>((254u - scale_exp) << 23);
            const uint32_t b0 = scaled_quant_e4m3(rounded_v0, inv_scale);
            const uint32_t b1 = scaled_quant_e4m3(rounded_v1, inv_scale);
            const int block = NOPE_ITERS + pp;
            reinterpret_cast<uint16_t*>(
                token_data + block * QUANT_BLOCK)[lane] =
                static_cast<uint16_t>(b0 | (b1 << 8));
            if (lane == 0) {
              token_scales[block] = static_cast<uint8_t>(scale_exp);
            }
          }

          if (!is_kv) {
            uint32_t* dst = reinterpret_cast<uint32_t*>(
                q_out_ + token_idx * q_out_stride_token_ +
                slot_idx * q_out_stride_head_);
#pragma unroll
            for (int i = 0; i < NOPE_ITERS; ++i) {
              dst[lane + i * SG_SIZE] = nope_regs[i];
            }
          } else if (kv_mxfp8_) {
#pragma unroll
            for (int i = 0; i < NOPE_ITERS; ++i) {
              float block_absmax = sycl::reduce_over_group(
                  sg, local_max[i], sycl::maximum<float>());
              block_absmax = sycl::fmax(block_absmax, 1e-4f);
              uint32_t scale_exp;
              fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
              const float inv_scale =
                  sycl::bit_cast<float>((254u - scale_exp) << 23);
                const uint32_t b0 =
                  scaled_quant_e4m3(bf16x2_lo(nope_regs[i]), inv_scale);
                const uint32_t b1 =
                  scaled_quant_e4m3(bf16x2_hi(nope_regs[i]), inv_scale);
              reinterpret_cast<uint16_t*>(
                  token_data + i * QUANT_BLOCK)[lane] =
                  static_cast<uint16_t>(b0 | (b1 << 8));
              if (lane == 0) {
                token_scales[i] = static_cast<uint8_t>(scale_exp);
              }
            }
          } else {
#pragma unroll
            for (int b = 0; b < NOPE_ITERS / 2; ++b) {
              const float pair_max =
                  sycl::fmax(local_max[2 * b], local_max[2 * b + 1]);
              float block_absmax = sycl::reduce_over_group(
                  sg, pair_max, sycl::maximum<float>());
              block_absmax = sycl::fmax(block_absmax, 1e-4f);
              uint32_t scale_exp;
              fast_ceil_pow2(block_absmax * (1.0f / FP8_MAX), scale_exp);
              const float inv_scale =
                  sycl::bit_cast<float>((254u - scale_exp) << 23);
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const int i = 2 * b + half;
                const uint32_t b0 =
                  scaled_quant_e4m3(bf16x2_lo(nope_regs[i]), inv_scale);
                const uint32_t b1 =
                  scaled_quant_e4m3(bf16x2_hi(nope_regs[i]), inv_scale);
                reinterpret_cast<uint16_t*>(
                    token_data + i * QUANT_BLOCK)[lane] =
                    static_cast<uint16_t>(b0 | (b1 << 8));
              }
              if (lane == 0) {
                token_scales[b] = static_cast<uint8_t>(scale_exp);
              }
            }
            if (lane == 0) token_scales[7] = 0;
          }
      }
    };
    deepklox::nd_launch<QropeKvInsertMxfp8V41Kernel<HEAD_DIM, ROPE_DIM>>(
        queue, sycl::nd_range<2>(global, local),
        Kernel{q_in_, q_out_, kv_, cache_, slot_mapping_, position_ids_,
               cos_sin_cache_, num_tokens_, num_tokens_insert_, num_heads_q_,
               num_heads_q_padded_, block_size_, q_in_stride_token_,
               q_in_stride_head_, q_out_stride_token_, q_out_stride_head_,
               kv_stride_token_, cache_block_stride_, cache_stride_pos_,
               kv_mxfp8_, apply_q_rope_, slots_per_token});
}

}  // namespace vllm

using vllm::bf16_t;

torch::Tensor fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
    const torch::Tensor& q_in,
    const torch::Tensor& kv,
    torch::Tensor& k_cache,
    const torch::Tensor& slot_mapping,
    const torch::Tensor& position_ids,
    const torch::Tensor& cos_sin_cache,
    int64_t q_head_padded,
    double eps,
    int64_t cache_block_size,
    bool apply_q_norm,
    bool kv_mxfp8,
    bool apply_q_rope,
    bool is_q_interleaved) {
  TORCH_CHECK(q_in.device().is_xpu() && is_xe3p_arch(q_in.device().index()),
              "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert: requires an "
              "Xe3P (CRI) device");
  TORCH_CHECK(q_in.device().is_xpu() && q_in.is_contiguous());
  TORCH_CHECK(kv.device().is_xpu() && kv.is_contiguous());
  TORCH_CHECK(k_cache.device().is_xpu() && k_cache.scalar_type() == at::kByte);
  // V4.1 interleaves each token's 512 values and 16 scales; V4 separates
  // scales.
  TORCH_CHECK(cache_block_size > 0 && k_cache.dim() == 2 &&
                  k_cache.stride(1) == 1 &&
                  k_cache.size(1) / (kv_mxfp8 ? 528 : 584) >= cache_block_size,
              "k_cache must hold contiguous 528-byte V4.1 or 584-byte V4 "
              "records per block");
  TORCH_CHECK(q_in.scalar_type() == at::kBFloat16);
  TORCH_CHECK(kv.scalar_type() == at::kBFloat16);
  TORCH_CHECK(q_in.dim() == 3 && q_in.size(2) == 512);
  TORCH_CHECK(kv.dim() == 2 && kv.size(1) == 512);
  TORCH_CHECK(kv.device() == q_in.device() &&
                  k_cache.device() == q_in.device() &&
                  slot_mapping.device() == q_in.device() &&
                  position_ids.device() == q_in.device() &&
                  cos_sin_cache.device() == q_in.device(),
              "all tensors must be on the same XPU device");
  TORCH_CHECK(slot_mapping.dim() == 1 &&
                  slot_mapping.scalar_type() == at::kLong &&
                  slot_mapping.is_contiguous(),
              "slot_mapping must be contiguous int64 [insert_tokens]");
  TORCH_CHECK(
      position_ids.dim() == 1 && position_ids.scalar_type() == at::kLong &&
          position_ids.is_contiguous() && position_ids.numel() == q_in.size(0),
      "position_ids must be contiguous int64 [tokens]");
  TORCH_CHECK(slot_mapping.numel() <= kv.size(0),
              "kv must contain every inserted token");
  const int64_t bytes_per_token = kv_mxfp8 ? 528 : 584;
  TORCH_CHECK(cache_block_size <= UINT32_MAX / bytes_per_token,
              "packed page byte offsets must fit uint32");
  TORCH_CHECK(k_cache.size(0) == 0 ||
                  k_cache.stride(0) >= cache_block_size * bytes_per_token,
              "k_cache page is too small for the packed data and scales");
  TORCH_CHECK(k_cache.size(0) <= UINT32_MAX / cache_block_size,
              "cache slot capacity must fit uint32");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q_in.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(kv.data_ptr()) % 4 == 0 &&
                  reinterpret_cast<uintptr_t>(k_cache.data_ptr()) % 2 == 0,
              "Q/KV must be 4-byte aligned and cache must be 2-byte aligned");
  TORCH_CHECK(cos_sin_cache.is_contiguous(),
              "cos_sin_cache must be contiguous");
  TORCH_CHECK(cos_sin_cache.scalar_type() == at::kFloat);
  TORCH_CHECK(cos_sin_cache.dim() == 2 && cos_sin_cache.size(1) == 64);
  TORCH_CHECK(q_head_padded >= q_in.size(1));
  TORCH_CHECK(q_head_padded < UINT32_MAX &&
                  q_in.size(0) <= (UINT32_MAX - 31) / (q_head_padded + 1),
              "padded query launch must fit uint32");
  TORCH_CHECK(
      !is_q_interleaved,
      "V4.1 XPU kernel does not yet support interleaved Q layout");
  TORCH_CHECK(slot_mapping.size(0) <= q_in.size(0));

  auto q_out = torch::empty(
      {q_in.size(0), q_head_padded, q_in.size(2)}, q_in.options());
  at::DeviceGuard device_guard(q_in.device());
  if (q_in.size(0) == 0)
    return q_out;
  const char *validate = std::getenv("DEEPKLOX_VALIDATE_METADATA");
  if (validate != nullptr && std::string(validate) == "1") {
    at::_assert_async(
        ((position_ids >= 0) & (position_ids < cos_sin_cache.size(0))).all(),
        "position_ids must be in the RoPE cache range");
    if (slot_mapping.numel() > 0) {
      at::_assert_async(((slot_mapping >= -1) &
                         (slot_mapping < k_cache.size(0) * cache_block_size))
                            .all(),
                        "slot_mapping must contain -1 or a valid cache slot");
    }
  }
  auto& queue = c10::xpu::getCurrentXPUStream().queue();
  if (apply_q_norm) {
    vllm::qnorm_rope_kv_insert_mxfp8_v41_kernel<512, 64>(
        queue,
        reinterpret_cast<const bf16_t*>(q_in.data_ptr()),
        reinterpret_cast<bf16_t*>(q_out.data_ptr()),
        reinterpret_cast<const bf16_t*>(kv.data_ptr()),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        slot_mapping.data_ptr<int64_t>(),
        position_ids.data_ptr<int64_t>(),
        cos_sin_cache.data_ptr<float>(),
        static_cast<float>(eps),
        q_in.size(0),
        slot_mapping.size(0),
        q_in.size(1),
        q_head_padded,
        cache_block_size,
        q_in.stride(0),
        q_in.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        kv.stride(0),
        k_cache.stride(0),
        cos_sin_cache.stride(0),
        kv_mxfp8,
        apply_q_rope);
  } else {
    vllm::qrope_kv_insert_mxfp8_v41_kernel<512, 64>(
        queue,
        reinterpret_cast<const bf16_t*>(q_in.data_ptr()),
        reinterpret_cast<bf16_t*>(q_out.data_ptr()),
        reinterpret_cast<const bf16_t*>(kv.data_ptr()),
        reinterpret_cast<uint8_t*>(k_cache.data_ptr()),
        slot_mapping.data_ptr<int64_t>(),
        position_ids.data_ptr<int64_t>(),
        cos_sin_cache.data_ptr<float>(),
        q_in.size(0),
        slot_mapping.size(0),
        q_in.size(1),
        q_head_padded,
        cache_block_size,
        q_in.stride(0),
        q_in.stride(1),
        q_out.stride(0),
        q_out.stride(1),
        kv.stride(0),
        k_cache.stride(0),
        cos_sin_cache.stride(0),
        kv_mxfp8,
        apply_q_rope);
  }
  return q_out;
}
