// Copyright (C) 2026 Intel Corporation, All rights reserved.
// SPDX-License-Identifier: BSD-3-Clause
//
// Bandwidth-oriented HyperConnection kernels.
//
// Every kernel moves bf16 data in 16-byte chunks of eight values.  The row
// kernels (combine_norm and grouped RMSNorm) give each (token, HC stream) row
// to `Split` sub-groups and keep the whole row in registers between the
// sum-of-squares reduction and the normalization, so the combined row is
// never re-read from memory.  The launchers fall back to the scalar kernels
// when a tensor is not 16-byte aligned or a row does not fit the register
// tile.
#pragma once

#include "../register_policy.h"
#include "../sycl_launch.h"
#include <sycl/sycl.hpp>

#include <cstdint>

namespace hc_kernels {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

using bf16 = sycl::ext::oneapi::bfloat16;
using Chunk = sycl::vec<uint32_t, 4>;
constexpr int kChunkValues = 8;

// Carries a kernel type through a generic lambda.
template <typename T> struct Tag {
  using type = T;
};

inline bool aligned16(const void *pointer) {
  return reinterpret_cast<uintptr_t>(pointer) % sizeof(Chunk) == 0;
}

inline float sigmoid(float value) { return 1.0f / (1.0f + sycl::exp(-value)); }

inline void unpack(const Chunk &chunk, float (&values)[kChunkValues]) {
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    const uint32_t bits = chunk[word];
    values[2 * word] = sycl::bit_cast<float>(bits << 16);
    values[2 * word + 1] = sycl::bit_cast<float>(bits & 0xffff0000u);
  }
}

inline uint32_t bf16_bits(float value) {
  return sycl::bit_cast<uint16_t>(static_cast<bf16>(value));
}

inline Chunk pack(const float (&values)[kChunkValues]) {
  Chunk chunk;
#pragma unroll
  for (int word = 0; word < 4; ++word) {
    chunk[word] =
        bf16_bits(values[2 * word]) | (bf16_bits(values[2 * word + 1]) << 16);
  }
  return chunk;
}

// Combine one HC row with the block output and apply Gemma RMSNorm:
//   combined   = bf16(residual + block_output * injection_weight)
//   normalized = bf16(combined * rsqrt(mean(combined^2) + eps) * (1 + w))
// With `HasBlock == false` this is the plain grouped Gemma RMSNorm of
// `residual`, and `combined` is not written.
//
// Each work-group owns `RowsPerGroup` rows of `Split` sub-groups each.  Lane
// `l` of part `p` handles chunks `c * Split * SG + p * SG + l`, so every load
// and store is a contiguous 16 * SG byte stripe.  `combined` is stored before
// the reduction and the weight row is read after it; on Xe3p this order
// measured faster than prefetching the weights before the barrier.
template <int SG, int Chunks, int Split, int RowsPerGroup, int Grf,
          bool HasBlock>
class HcRowNormVecKernel {
public:
  static constexpr int kGroupSize = SG * Split * RowsPerGroup;

  HcRowNormVecKernel(const Chunk *residual, const Chunk *block_output,
                     const bf16 *injection, const Chunk *weight,
                     Chunk *combined, Chunk *normalized, int64_t rows,
                     int hc_count, int row_chunks, bool shared_weight,
                     float epsilon)
      : residual_(residual), block_output_(block_output), injection_(injection),
        weight_(weight), combined_(combined), normalized_(normalized),
        rows_(rows), hc_count_(hc_count), row_chunks_(row_chunks),
        shared_weight_(shared_weight), epsilon_(epsilon) {}

  auto get(syclex::properties_tag) const {
    return syclex::properties{
        syclex::sub_group_size<SG>, DEEPKLOX_GRF_PROP(Grf),
        syclex::work_group_scratch_size(Split * RowsPerGroup * sizeof(float))};
  }

  void operator()(const sycl::nd_item<1> &item) const {
    float *partials = deepklox::scratch_ptr<float>();
    const auto sub_group = item.get_sub_group();
    const int lane = sub_group.get_local_linear_id();
    const int sub_group_id = sub_group.get_group_linear_id();
    const int local_row = sub_group_id / Split;
    const int part = sub_group_id - local_row * Split;
    const int64_t row =
        static_cast<int64_t>(item.get_group(0)) * RowsPerGroup + local_row;
    const bool active = row < rows_;
    const int64_t safe_row = active ? row : 0;
    const int64_t token = safe_row / hc_count_;
    const int stream = static_cast<int>(safe_row - token * hc_count_);
    const int first = part * SG + lane;
    constexpr int kStride = SG * Split;

    const Chunk *residual_row = residual_ + safe_row * row_chunks_;
    Chunk values[Chunks];
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      const int index = chunk * kStride + first;
      if (active && index < row_chunks_) {
        values[chunk] = residual_row[index];
      }
    }

    float sum_sq = 0.0f;
    if constexpr (HasBlock) {
      const float injection_weight =
          injection_ == nullptr
              ? 1.0f
              : 2.0f * sigmoid(static_cast<float>(injection_[safe_row]) /
                               static_cast<float>(hc_count_));
      const Chunk *block_row = block_output_ + token * row_chunks_;
      Chunk blocks[Chunks];
#pragma unroll
      for (int chunk = 0; chunk < Chunks; ++chunk) {
        const int index = chunk * kStride + first;
        if (active && index < row_chunks_) {
          blocks[chunk] = block_row[index];
        }
      }
      Chunk *combined_row = combined_ + safe_row * row_chunks_;
#pragma unroll
      for (int chunk = 0; chunk < Chunks; ++chunk) {
        const int index = chunk * kStride + first;
        if (active && index < row_chunks_) {
          float residual_values[kChunkValues];
          float block_values[kChunkValues];
          unpack(values[chunk], residual_values);
          unpack(blocks[chunk], block_values);
          float combined_values[kChunkValues];
#pragma unroll
          for (int value = 0; value < kChunkValues; ++value) {
            combined_values[value] =
                residual_values[value] + block_values[value] * injection_weight;
          }
          values[chunk] = pack(combined_values);
          combined_row[index] = values[chunk];
        }
      }
    }
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      const int index = chunk * kStride + first;
      if (active && index < row_chunks_) {
        float materialized[kChunkValues];
        unpack(values[chunk], materialized);
#pragma unroll
        for (int value = 0; value < kChunkValues; ++value) {
          sum_sq += materialized[value] * materialized[value];
        }
      }
    }

    sum_sq = sycl::reduce_over_group(sub_group, sum_sq, sycl::plus<float>());
    if constexpr (Split > 1) {
      if (lane == 0) {
        partials[sub_group_id] = sum_sq;
      }
      sycl::group_barrier(item.get_group());
      sum_sq = 0.0f;
#pragma unroll
      for (int other = 0; other < Split; ++other) {
        sum_sq += partials[local_row * Split + other];
      }
    }
    if (!active) {
      return;
    }
    const float scale = sycl::rsqrt(
        sum_sq / static_cast<float>(row_chunks_ * kChunkValues) + epsilon_);

    const Chunk *weight_row =
        weight_ + (shared_weight_ ? 0 : stream * row_chunks_);
    Chunk *normalized_row = normalized_ + safe_row * row_chunks_;
#pragma unroll
    for (int chunk = 0; chunk < Chunks; ++chunk) {
      const int index = chunk * kStride + first;
      if (index < row_chunks_) {
        float row_values[kChunkValues];
        float weights[kChunkValues];
        unpack(values[chunk], row_values);
        unpack(weight_row[index], weights);
        float output[kChunkValues];
#pragma unroll
        for (int value = 0; value < kChunkValues; ++value) {
          output[value] = row_values[value] * scale * (1.0f + weights[value]);
        }
        normalized_row[index] = pack(output);
      }
    }
  }

private:
  const Chunk *residual_;
  const Chunk *block_output_;
  const bf16 *injection_;
  const Chunk *weight_;
  Chunk *combined_;
  Chunk *normalized_;
  int64_t rows_;
  int hc_count_;
  int row_chunks_;
  bool shared_weight_;
  float epsilon_;
};

// The elementwise HC kernels use a 2D range: dimension 0 is a token (or a
// residual row) and dimension 1 walks the hidden chunks, `Items` chunks per
// work-item spaced one global row apart so each sub-group access stays
// contiguous.

// block_input[t, d] = mean_s(sigmoid(gate[t, s, d]) * input[t, s, d]).
// The launcher picks Grf = 256: on Xe3p the lower thread count per EU
// measured ~10% faster (233 vs 261 us at T=4096) for this read-heavy kernel.
template <int HC, int Items, int Grf> class HcGateMixVecKernel {
public:
  static constexpr int kItems = Items;

  HcGateMixVecKernel(const Chunk *input, const Chunk *gate, Chunk *output,
                     int hidden_chunks)
      : input_(input), gate_(gate), output_(output),
        hidden_chunks_(hidden_chunks) {}

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              DEEPKLOX_GRF_PROP(Grf)};
  }

  void operator()(const sycl::nd_item<2> &item) const {
    const int64_t token = item.get_global_id(0);
    const int first = item.get_global_id(1);
    const int step = item.get_global_range(1);
    const int64_t base = token * HC * hidden_chunks_;
    Chunk inputs[Items][HC];
    Chunk gates[Items][HC];
#pragma unroll
    for (int part = 0; part < Items; ++part) {
      const int chunk = first + part * step;
      if (chunk < hidden_chunks_) {
#pragma unroll
        for (int stream = 0; stream < HC; ++stream) {
          inputs[part][stream] = input_[base + stream * hidden_chunks_ + chunk];
          gates[part][stream] = gate_[base + stream * hidden_chunks_ + chunk];
        }
      }
    }
#pragma unroll
    for (int part = 0; part < Items; ++part) {
      const int chunk = first + part * step;
      if (chunk < hidden_chunks_) {
        float result[kChunkValues] = {};
#pragma unroll
        for (int stream = 0; stream < HC; ++stream) {
          float input_values[kChunkValues];
          float gate_values[kChunkValues];
          unpack(inputs[part][stream], input_values);
          unpack(gates[part][stream], gate_values);
#pragma unroll
          for (int value = 0; value < kChunkValues; ++value) {
            result[value] += sigmoid(gate_values[value]) * input_values[value];
          }
        }
#pragma unroll
        for (int value = 0; value < kChunkValues; ++value) {
          result[value] /= static_cast<float>(HC);
        }
        output_[token * hidden_chunks_ + chunk] = pack(result);
      }
    }
  }

private:
  const Chunk *input_;
  const Chunk *gate_;
  Chunk *output_;
  int hidden_chunks_;
};

// combined[t, s, d] = residual[t, s, d] + block_output[t, d] * w[t, s].
// Dimension 0 walks the [tokens * HC] rows of `residual`, so each sub-group
// streams one contiguous row stripe; the block row is re-read per stream
// from cache.
template <int HC, int Items, int Grf> class HcCombineVecKernel {
public:
  static constexpr int kItems = Items;

  HcCombineVecKernel(const Chunk *residual, const Chunk *block_output,
                     const bf16 *injection, Chunk *output, int hidden_chunks)
      : residual_(residual), block_output_(block_output), injection_(injection),
        output_(output), hidden_chunks_(hidden_chunks) {}

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              DEEPKLOX_GRF_PROP(Grf)};
  }

  void operator()(const sycl::nd_item<2> &item) const {
    const int64_t row = item.get_global_id(0);
    const int64_t token = row / HC;
    const int first = item.get_global_id(1);
    const int step = item.get_global_range(1);
    Chunk residuals[Items];
    Chunk blocks[Items];
#pragma unroll
    for (int part = 0; part < Items; ++part) {
      const int chunk = first + part * step;
      if (chunk < hidden_chunks_) {
        residuals[part] = residual_[row * hidden_chunks_ + chunk];
        blocks[part] = block_output_[token * hidden_chunks_ + chunk];
      }
    }
    const float injection_weight =
        injection_ == nullptr
            ? 1.0f
            : 2.0f * sigmoid(static_cast<float>(injection_[row]) /
                             static_cast<float>(HC));
#pragma unroll
    for (int part = 0; part < Items; ++part) {
      const int chunk = first + part * step;
      if (chunk < hidden_chunks_) {
        float values[kChunkValues];
        float block_values[kChunkValues];
        unpack(residuals[part], values);
        unpack(blocks[part], block_values);
#pragma unroll
        for (int value = 0; value < kChunkValues; ++value) {
          values[value] += block_values[value] * injection_weight;
        }
        output_[row * hidden_chunks_ + chunk] = pack(values);
      }
    }
  }

private:
  const Chunk *residual_;
  const Chunk *block_output_;
  const bf16 *injection_;
  Chunk *output_;
  int hidden_chunks_;
};

// output = bf16(silu(input / divisor)) over 8-value chunks.
template <int Grf> class HcSiluVecKernel {
public:
  HcSiluVecKernel(const Chunk *input, Chunk *output, int64_t items,
                  float divisor)
      : input_(input), output_(output), items_(items), divisor_(divisor) {}

  auto get(syclex::properties_tag) const {
    return syclex::properties{syclex::sub_group_size<16>,
                              DEEPKLOX_GRF_PROP(Grf)};
  }

  void operator()(const sycl::nd_item<1> &item) const {
    const int64_t index = item.get_global_id(0);
    if (index >= items_) {
      return;
    }
    float values[kChunkValues];
    unpack(input_[index], values);
#pragma unroll
    for (int value = 0; value < kChunkValues; ++value) {
      const float scaled = values[value] / divisor_;
      values[value] = scaled * sigmoid(scaled);
    }
    output_[index] = pack(values);
  }

private:
  const Chunk *input_;
  Chunk *output_;
  int64_t items_;
  float divisor_;
};

} // namespace hc_kernels
