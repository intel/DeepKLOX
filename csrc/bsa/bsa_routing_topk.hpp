/***************************************************************************************************
 * Copyright (C) 2026 Intel Corporation, All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 **************************************************************************************************/
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include <ATen/ATen.h>
#include <sycl/sycl.hpp>

#include "../namespace_config.h"
#include "../register_policy.h"
#include "../sycl_launch.h"

#if XPU_ENABLED_XE3P == 1
namespace FLASH_NAMESPACE::bsa::routing {

inline constexpr int kRadixTopkMaxCols = 32768;

inline constexpr int radix_topk_work_group_size(int64_t cols) {
  // Keep at most 32 keys and one compaction ballot word per work-item.
  if (cols > 16384) return 1024;
  if (cols > 8192) return 512;
  return cols > 4096 ? 256 : 128;
}

inline bool radix_topk_supported(at::Tensor const& scores, int64_t selected) {
  return scores.defined() && scores.is_xpu() && scores.dim() == 2 &&
         (scores.scalar_type() == at::kFloat ||
       scores.scalar_type() == at::kBFloat16) &&
      scores.stride(1) == 1 && scores.stride(0) >= scores.size(1) &&
         !scores.requires_grad() && scores.size(1) > 0 &&
         scores.size(1) <= kRadixTopkMaxCols && selected > 0 &&
         selected <= scores.size(1);
}

// Numerical FP32/BF16 ordering without rounding/truncation. Signed zeros compare
// equal; all NaNs rank above +inf and compare equal. Boundary ties, including
// NaNs, are resolved by the lower column id, not by launch/atomic order.
inline uint32_t radix_topk_key(float value) {
  uint32_t const bits = sycl::bit_cast<uint32_t>(value);
  uint32_t const magnitude = bits & 0x7fffffffu;
  if (magnitude > 0x7f800000u) return 0xffffffffu;
  if (magnitude == 0) return 0x80000000u;
  return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

inline uint32_t radix_topk_key(at::BFloat16 value) {
  uint32_t const bits = sycl::bit_cast<uint16_t>(value);
  uint32_t const magnitude = bits & 0x7fffu;
  if (magnitude > 0x7f80u) return 0xffffu;
  if (magnitude == 0) return 0x8000u;
  return (bits & 0x8000u) != 0 ? (bits ^ 0xffffu) : (bits ^ 0x8000u);
}

template <int MaxCols, typename Score>
class BsaRoutingRadixTopkKernel;

// One work-group owns one complete score row. Keys are loaded once into
// bounded private arrays; subgroup-private local histograms select four bits
// at a time (at most four rounds for BF16, eight for FP32). No values output
// or global histogram/workspace is materialized.
template <int MaxCols, typename Score>
void launch_radix_topk(sycl::queue& queue, Score const* input, int32_t* output,
                       int64_t rows, int64_t row_stride, int cols, int selected) {
  static_assert(MaxCols == 512 || MaxCols == 1024 || MaxCols == 2048 ||
                MaxCols == 4096 || MaxCols == 8192 || MaxCols == 16384 ||
                MaxCols == 32768);
  static_assert(MaxCols - 1 <= std::numeric_limits<int32_t>::max());
  static constexpr int kWorkGroup = radix_topk_work_group_size(MaxCols);
  static constexpr int kSubGroup = 32;
  static constexpr int kSubGroups = kWorkGroup / kSubGroup;
  static constexpr int kItems = MaxCols / kWorkGroup;
  static constexpr int kWords = MaxCols / kSubGroup;
  static_assert(kWorkGroup <= 1024 && kWorkGroup % kSubGroup == 0);
  // Compaction assigns one complete ballot word to each work-item. Growing
  // MaxCols without enough work-items would silently drop the upper columns.
  static_assert(kWords <= kWorkGroup);
  static_assert(MaxCols % kWorkGroup == 0 && kItems <= 32);
  namespace syclex = sycl::ext::oneapi::experimental;
  struct Scratch {
    int histogram[16 * kSubGroups];
    int state[3];
    uint32_t masks[2 * kWords];
  };
  struct Kernel {
    Score const* input;
    int32_t* output;
    int64_t row_stride;
    int cols;
    int selected;

    auto get(syclex::properties_tag) const {
      return syclex::properties{
          syclex::sub_group_size<kSubGroup>, DEEPKLOX_GRF_PROP(128),
          syclex::work_group_scratch_size(sizeof(Scratch))};
    }

    void operator()(sycl::nd_item<1> item) const {
          auto* scratch = deepklox::scratch_ptr<Scratch>();
          int* histogram = scratch->histogram;
          int* state = scratch->state;
          uint32_t* masks = scratch->masks;
          auto const group = item.get_group();
          auto const subgroup = item.get_sub_group();
          int const tid = int(item.get_local_linear_id());
          int const lane = int(subgroup.get_local_linear_id());
          int const sg = int(subgroup.get_group_linear_id());
          // Ballot columns follow subgroup/lane order. Later word scans use
          // work-group linear IDs, without assuming the two mappings match.
          int const column_lane = sg * kSubGroup + lane;
          int64_t const row = int64_t(item.get_group(0));
          int64_t const output_base = row * selected;
          auto fail_row = [=] {
            // An impossible rank must never expose uninitialized IDs.
            for (int slot = tid; slot < selected; slot += kWorkGroup) {
              output[output_base + slot] = -1;
            }
          };
          if (selected == cols) {
            for (int col = tid; col < cols; col += kWorkGroup) {
              output[output_base + col] = col;
            }
            return;
          }

          uint32_t keys[kItems];
          uint32_t local_min = 0xffffffffu;
          uint32_t local_max = 0;
#pragma unroll
          for (int tile = 0; tile < kItems; ++tile) {
            int const col = tile * kWorkGroup + column_lane;
            uint32_t const key = col < cols
                ? radix_topk_key(input[row * row_stride + col]) : 0;
            keys[tile] = key;
            if (col < cols) {
              local_min = sycl::min(local_min, key);
              local_max = sycl::max(local_max, key);
            }
          }
          uint32_t const minimum = sycl::reduce_over_group(
              group, local_min, sycl::minimum<uint32_t>{});
          uint32_t const maximum = sycl::reduce_over_group(
              group, local_max, sycl::maximum<uint32_t>{});
          uint32_t threshold = selected == 1 ? maximum : minimum;
          uint32_t const difference = minimum ^ maximum;
          if (difference != 0 && selected != 1) {
            // Skip common leading nibbles; BF16 keys occupy only 16 bits.
            int shift = (31 - int(sycl::clz(difference))) & ~3;
            uint32_t prefix_mask = shift == 28
                ? 0u : (0xffffffffu << (shift + 4));
            uint32_t prefix = minimum & prefix_mask;
            int rank = selected;
            for (; shift >= 0; shift -= 4) {
              // rank is 1-based within this prefix. Exactly one nonempty
              // digit satisfies above < rank <= above + count; subtracting
              // above preserves that invariant for the next radix round.
              if (tid < 16 * kSubGroups) histogram[tid] = 0;
              if (tid == 0) {
                state[0] = -1;
                state[1] = state[2] = 0;
              }
              item.barrier(sycl::access::fence_space::local_space);
#pragma unroll
              for (int tile = 0; tile < kItems; ++tile) {
                int const col = tile * kWorkGroup + column_lane;
                uint32_t const key = keys[tile];
                if (col < cols && (key & prefix_mask) == prefix) {
                  int const digit = int((key >> shift) & 15u);
                  sycl::atomic_ref<
                      int, sycl::memory_order::relaxed,
                      sycl::memory_scope::work_group,
                      sycl::access::address_space::local_space> bin(
                      histogram[sg * 16 + digit]);
                  bin.fetch_add(1);
                }
              }
              item.barrier(sycl::access::fence_space::local_space);
              if (sg == 0) {
                int count = 0;
                if (lane < 16) {
#pragma unroll
                  for (int part = 0; part < kSubGroups; ++part) {
                    count += histogram[part * 16 + lane];
                  }
                }
                int const before = sycl::exclusive_scan_over_group(
                    subgroup, count, sycl::plus<int>{});
                int const total = sycl::reduce_over_group(
                    subgroup, count, sycl::plus<int>{});
                int const above = total - before - count;
                if (lane < 16 && above < rank && rank <= above + count) {
                  state[0] = lane;
                  state[1] = rank - above;
                  state[2] = count;
                }
              }
              item.barrier(sycl::access::fence_space::local_space);
              int const digit = state[0];
              if (digit < 0) {
                fail_row();
                return;
              }
              rank = state[1];
              prefix |= uint32_t(digit) << shift;
              prefix_mask |= 15u << shift;
              threshold = prefix;
              if (shift == 0) break;
              if (rank == 1 || rank == state[2]) {
                uint32_t bound = rank == 1 ? 0u : 0xffffffffu;
#pragma unroll
                for (int tile = 0; tile < kItems; ++tile) {
                  int const col = tile * kWorkGroup + column_lane;
                  uint32_t const key = keys[tile];
                  if (col < cols && (key & prefix_mask) == prefix) {
                    bound = rank == 1 ? sycl::max(bound, key)
                                      : sycl::min(bound, key);
                  }
                }
                if (rank == 1) {
                  threshold = sycl::reduce_over_group(
                      group, bound, sycl::maximum<uint32_t>{});
                } else {
                  threshold = sycl::reduce_over_group(
                      group, bound, sycl::minimum<uint32_t>{});
                }
                break;
              }
              // No histogram reader may overlap the next round's clear.
              item.barrier(sycl::access::fence_space::local_space);
            }
          }

          // Ballot words follow column order. A word-level tie prefix chooses
          // exactly the lowest IDs at the boundary, independently of atomics.
#pragma unroll
          for (int tile = 0; tile < kItems; ++tile) {
            int const col = tile * kWorkGroup + column_lane;
            uint32_t greater = 0, equal = 0;
            sycl::ext::oneapi::group_ballot(
                subgroup, col < cols && keys[tile] > threshold)
                .extract_bits(greater);
            sycl::ext::oneapi::group_ballot(
                subgroup, col < cols && keys[tile] == threshold)
                .extract_bits(equal);
            if (lane == 0) {
              int const word = tile * kSubGroups + sg;
              masks[word] = greater;
              masks[kWords + word] = equal;
            }
          }
          item.barrier(sycl::access::fence_space::local_space);
          uint32_t greater = tid < kWords ? masks[tid] : 0;
          uint32_t equal = tid < kWords ? masks[kWords + tid] : 0;
          int const above = sycl::reduce_over_group(
              group, int(sycl::popcount(greater)), sycl::plus<int>{});
          int const equal_count = int(sycl::popcount(equal));
          int const equal_before = sycl::exclusive_scan_over_group(
              group, equal_count, sycl::plus<int>{});
          // Strictly-greater columns are always kept. Only equal columns
          // compete for the remaining slots, in word/bit (column-ID) order.
          int const needed = selected - above - equal_before;
          if (needed <= 0) {
            equal = 0;
          } else if (needed < equal_count) {
            uint32_t first = 0;
            for (int i = 0; i < needed; ++i) {
              first |= uint32_t(1) << sycl::ctz(equal);
              equal &= equal - 1;
            }
            equal = first;
          }
          uint32_t kept = greater | equal;
          int const count = int(sycl::popcount(kept));
          int offset = sycl::exclusive_scan_over_group(
              group, count, sycl::plus<int>{});
          int const total = sycl::reduce_over_group(
              group, count, sycl::plus<int>{});
          if (total != selected) {
            fail_row();
            return;
          }
          while (kept != 0) {
            int const bit = int(sycl::ctz(kept));
            output[output_base + offset++] = int32_t(tid * kSubGroup + bit);
            kept &= kept - 1;
          }
    }
  };
  deepklox::nd_launch<BsaRoutingRadixTopkKernel<MaxCols, Score>>(
      queue, sycl::nd_range<1>(size_t(rows) * kWorkGroup, kWorkGroup),
      Kernel{input, output, row_stride, cols, selected});
}

template <typename Score>
inline void dispatch_radix_topk(sycl::queue& queue, Score const* input,
                                int32_t* output, int64_t rows,
                                int64_t row_stride, int cols, int selected) {
  int const work_group = radix_topk_work_group_size(cols);
  TORCH_CHECK(uint64_t(rows) <=
                  std::numeric_limits<size_t>::max() / size_t(work_group),
              "BSA radix TopK: launch range overflows size_t");
  if (rows == 0) return;
  if (cols <= 512) {
    launch_radix_topk<512>(queue, input, output, rows, row_stride, cols, selected);
  } else if (cols <= 1024) {
    launch_radix_topk<1024>(queue, input, output, rows, row_stride, cols, selected);
  } else if (cols <= 2048) {
    launch_radix_topk<2048>(queue, input, output, rows, row_stride, cols, selected);
  } else if (cols <= 4096) {
    launch_radix_topk<4096>(queue, input, output, rows, row_stride, cols, selected);
  } else if (cols <= 8192) {
    launch_radix_topk<8192>(queue, input, output, rows, row_stride, cols, selected);
  } else if (cols <= 16384) {
    launch_radix_topk<16384>(queue, input, output, rows, row_stride, cols, selected);
  } else {
    launch_radix_topk<32768>(queue, input, output, rows, row_stride, cols, selected);
  }
}

// Write into the caller's contiguous row slice, including its storage offset.
// Scores may have a padded row pitch; only logical columns participate.
// Score producers, this kernel and downstream consumers use the same
// in-order current stream without host waits. A ballot bit belongs to one
// valid column and the scan assigns disjoint slots; row offsets remain int64.
inline void select_topk_radix_out(sycl::queue& queue,
                                 at::Tensor const& scores, int64_t selected,
                                 at::Tensor const& output) {
  TORCH_CHECK(radix_topk_supported(scores, selected),
              "BSA radix TopK: expected unit-column-stride XPU FP32/BF16 "
              "[rows, cols] with non-overlapping rows, "
              "1 <= selected <= cols <= ", kRadixTopkMaxCols,
              ", and no autograd");
  TORCH_CHECK(queue.has_property<sycl::property::queue::in_order>(),
              "BSA radix TopK: requires an in-order XPU queue");
  TORCH_CHECK(output.defined() && output.device() == scores.device() &&
                  output.scalar_type() == at::kInt && output.dim() == 2 &&
                  output.size(0) == scores.size(0) &&
                  output.size(1) == selected && output.is_contiguous() &&
                  !output.requires_grad(),
              "BSA radix TopK: output must be same-device contiguous "
              "int32 [rows, selected] with no autograd");
  TORCH_CHECK(!output.is_alias_of(scores),
              "BSA radix TopK: output must not alias scores");
  int const cols = int(scores.size(1));
  if (scores.size(0) == 0) return;
  auto* ids = output.data_ptr<int32_t>();
  if (scores.scalar_type() == at::kBFloat16) {
    dispatch_radix_topk(
        queue, scores.data_ptr<at::BFloat16>(), ids, scores.size(0),
        scores.stride(0), cols, int(selected));
  } else {
    dispatch_radix_topk(
        queue, scores.data_ptr<float>(), ids, scores.size(0), scores.stride(0),
        cols, int(selected));
  }
}

}  // namespace FLASH_NAMESPACE::bsa::routing
#endif  // XPU_ENABLED_XE3P == 1
